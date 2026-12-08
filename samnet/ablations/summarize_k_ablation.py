#!/usr/bin/env python
"""
Summarise the K-neighbour ablation results archived under results/k_ablation/.

Reads every <Dataset>/K<K>/fold_metrics_*.csv, computes mean +- std over the 5 folds for
ACC / Macro-F1 / Weighted-F1, and writes results/k_ablation/summary_k_ablation.csv, the table
used for the K-sensitivity panel of the paper.

Usage (from the repository root):  python samnet/ablations/summarize_k_ablation.py
"""
import csv
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_ROOT = REPO_ROOT / "results" / "k_ablation"
OUT_CSV = ARCHIVE_ROOT / "summary_k_ablation.csv"
METRICS = ["acc", "macro_f1", "weighted_f1"]
FIELDS = ["dataset", "k", "n_folds"] + [
    f"{m}_{s}" for m in METRICS for s in ("mean", "std")
]


def main():
    paths = sorted(ARCHIVE_ROOT.glob("*/K*/fold_metrics_*.csv"))
    if not paths:
        print(f"No K-ablation CSVs found under {ARCHIVE_ROOT.relative_to(REPO_ROOT).as_posix()}/")
        return

    rows = []
    for p in paths:
        ds = p.parents[1].name
        try:
            k = int(p.parent.name[1:])
        except ValueError:
            print(f"[skip] unexpected folder name: {p.relative_to(REPO_ROOT).as_posix()}")
            continue
        with p.open(newline="") as f:
            records = list(csv.DictReader(f))
        if not records:
            print(f"[skip] empty file: {p.relative_to(REPO_ROOT).as_posix()}")
            continue
        row = {"dataset": ds, "k": k, "n_folds": len(records)}
        for m in METRICS:
            vals = [float(r[m]) for r in records]
            row[f"{m}_mean"] = round(statistics.fmean(vals), 4)
            row[f"{m}_std"] = round(statistics.pstdev(vals), 4)
        rows.append(row)

    rows.sort(key=lambda r: (r["dataset"], r["k"]))

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nK-neighbour ablation: 5-fold mean +- std ({len(rows)} rows)\n")
    header = f"{'dataset':<14}{'K':>4}  " + "  ".join(f"{m:>18}" for m in METRICS)
    print(header)
    print("-" * len(header))
    for r in rows:
        cells = []
        for m in METRICS:
            mean = r[f"{m}_mean"]
            std = r[f"{m}_std"]
            cells.append(f"{mean:.4f}+-{std:.4f}")
        print(f"{r['dataset']:<14}{r['k']:>4}  " + "  ".join(f"{c:>18}" for c in cells))
    print(f"\nSaved -> {OUT_CSV.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
