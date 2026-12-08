#!/usr/bin/env python
"""
K-neighbour ablation: sweep the number of nearest neighbours K of the spatial KNN graph
while keeping the 5-fold spatial-block CV split fixed (8x8 grid, SEED=42, offset=(0,0)).

Because the fold assignment is identical for every K (only K_NEIGHBOR changes), the fold-level
metrics are paired across K values and can be compared directly. Two datasets are covered:
Skin and Breast_Rep1.

Usage (all commands are run from the repository root):
    python samnet/ablations/run_k_ablation.py --dry-run
    python samnet/ablations/run_k_ablation.py
    python samnet/ablations/run_k_ablation.py --datasets Breast_Rep1 --ks 24
    python samnet/ablations/run_k_ablation.py --force

Runtime checkpoints and split files go to the git-ignored samnet/results/ directory; only the
small per-fold metric CSVs are archived under results/k_ablation/<Dataset>/K<K>/.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_PY = REPO_ROOT / "samnet" / "main.py"
RUNTIME_SAVE = "./samnet/results/k_ablation"
ARCHIVE_ROOT = REPO_ROOT / "results" / "k_ablation"

DATASETS = {
    "Skin": {
        "data_dir": "./data/Xenium_Prime_Human_Skin_FFPE_outs",
        "anno": "./data/annotations/skin_cell_type_annotation_high_confidence.csv.gz",
    },
    "Breast_Rep1": {
        "data_dir": "./data/Xenium_FFPE_Human_Breast_Cancer_Rep1/outs",
        "anno": "./data/annotations/breast_cell_type_annotation_high_confidence.csv.gz",
    },
}
KS = [4, 8, 12, 16, 24]
SEED = 42
OFFSET = "0,0"
# sgmp_G is the alias of the full SAMNet model; using it keeps the metric filenames consistent
# with the grid-offset robustness results in results/robustness/.
EXP_MODE = "sgmp_G"
METRICS_NAME = f"fold_metrics_{EXP_MODE}.csv"


def runtime_csv(ds, k):
    return (REPO_ROOT / "samnet" / "results" / "k_ablation" / "robustness"
            / ds / f"K{k}" / METRICS_NAME)


def archive_csv(ds, k):
    return ARCHIVE_ROOT / ds / f"K{k}" / METRICS_NAME


def preflight(datasets):
    missing = []
    for ds in datasets:
        cfg = DATASETS[ds]
        for name in ("cells.csv.gz", "cell_feature_matrix.h5"):
            p = REPO_ROOT / cfg["data_dir"] / name
            if not p.is_file():
                missing.append(str(p.relative_to(REPO_ROOT).as_posix()))
        p = REPO_ROOT / cfg["anno"]
        if not p.is_file():
            missing.append(str(p.relative_to(REPO_ROOT).as_posix()))
    if not MAIN_PY.is_file():
        missing.append(str(MAIN_PY.relative_to(REPO_ROOT).as_posix()))
    if missing:
        print("[PREFLIGHT FAILED] Missing files; download the raw data as described in data/README.md:")
        for m in missing:
            print("   -", m)
        sys.exit(1)
    print("[PREFLIGHT OK] input data, annotation files and main.py are in place")


def run_one(ds, k):
    tag = f"K{k}"
    env = os.environ.copy()
    env.update({
        "SCST_DATA_DIR": DATASETS[ds]["data_dir"],
        "SCST_ANNO": DATASETS[ds]["anno"],
        "SCST_TAG": ds,
        "SCST_EXP_MODE": EXP_MODE,
        "SCST_K": str(k),
        "SCST_SAVE_PATH": RUNTIME_SAVE,
    })
    cmd = [sys.executable, str(MAIN_PY), str(SEED), OFFSET, tag]
    print("\n" + "=" * 74)
    print(f">>> {ds} | K={k} | tag={tag} | seed={SEED} | offset=({OFFSET})")
    print(f">>> cwd={REPO_ROOT}")
    print(f">>> {' '.join(cmd)}")
    print("=" * 74, flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)

    src = runtime_csv(ds, k)
    if not src.is_file():
        raise FileNotFoundError(f"Expected metrics file was not produced: {src}")
    dst = archive_csv(ds, k)
    dst.parent.mkdir(parents=True, exist_ok=True)
    # normalise CRLF to LF so the archived CSV matches .gitattributes
    dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
    print(f"[OK] archived -> {dst.relative_to(REPO_ROOT).as_posix()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS),
                    help="datasets to run (default: all)")
    ap.add_argument("--ks", nargs="+", type=int, default=KS,
                    help="K values to run (default: 4 8 12 16 24)")
    ap.add_argument("--dry-run", action="store_true",
                    help="list the pending jobs without running anything")
    ap.add_argument("--force", action="store_true",
                    help="re-run jobs even if the archived CSV already exists")
    ap.add_argument("--skip-preflight", action="store_true",
                    help="skip input file checks (useful when only generating a job list)")
    args = ap.parse_args()

    for d in args.datasets:
        if d not in DATASETS:
            ap.error(f"unknown dataset {d!r}; choose from {list(DATASETS)}")

    jobs = [(d, k) for d in args.datasets for k in args.ks]
    todo = []
    for d, k in jobs:
        out = archive_csv(d, k)
        if out.is_file() and out.stat().st_size > 0 and not args.force:
            print(f"[SKIP] already archived: {d} K{k} -> {out.relative_to(REPO_ROOT).as_posix()}")
            continue
        todo.append((d, k))

    print(f"\nTotal jobs: {len(jobs)}, pending: {len(todo)}")
    if args.dry_run:
        for d, k in todo:
            print(f"   DRY-RUN: {d} K{k} -> results/k_ablation/{d}/K{k}/")
        return
    if not todo:
        print("Nothing to do. Use --force to re-run.")
        return

    if not args.skip_preflight:
        preflight(sorted({d for d, _ in todo}))

    for i, (d, k) in enumerate(todo, 1):
        print(f"\n### [{i}/{len(todo)}] {d} K={k}")
        run_one(d, k)

    print(f"\nAll K-neighbour runs finished. Archived results: {ARCHIVE_ROOT.relative_to(REPO_ROOT).as_posix()}/")
    print("Rebuild the summary table with: python samnet/ablations/summarize_k_ablation.py")


if __name__ == "__main__":
    main()
