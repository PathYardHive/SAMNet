"""
Batch runner for the multi-seed / multi-offset robustness experiments
Usage (from the repository root):  python samnet/robustness/run_robustness.py [--extra-seeds]

Each configuration runs a full 5-fold spatial-block CV (calls main.py).
Before running, make sure config.py has:
  - EXP_MODE set to the model to run (run baseline first, then switch to sgmp_G)
  - DATASET_TAG matching the current dataset (change it once per dataset)
  - dataset paths (DATA_DIR / TAR_PATH, etc.) switched
Results are written to ./samnet/results/robustness/<DATASET_TAG>/<tag>/fold_metrics_<EXP_MODE>.csv
"""
import subprocess
import sys
from pathlib import Path

# main.py must be launched from the repository root so relative paths such as ./data resolve
SCST_ROOT = Path(__file__).resolve().parents[2]
MAIN_PY = SCST_ROOT / "samnet" / "main.py"

# (tag, seed, "offset_x,offset_y")
CONFIGS = [
    ("main",  42, "0,0"),        # identical to the main experiment (checks determinism, may be skipped)
    ("off25", 42, "0.25,0.25"),  # grid origin shifted by 1/4 block width
    ("off50", 42, "0.5,0.5"),    # grid origin shifted by 1/2 block width
]

# with --extra-seeds two more seeds are run (grid unchanged, covering the seed dimension -> 25 paired folds)
if "--extra-seeds" in sys.argv:
    CONFIGS += [
        ("seed43", 43, "0,0"),
        ("seed44", 44, "0,0"),
    ]

if __name__ == "__main__":
    for tag, seed, off in CONFIGS:
        print(f"\n===== {tag} (seed={seed}, offset=({off})) =====", flush=True)
        subprocess.run(
            [sys.executable, str(MAIN_PY), str(seed), off, tag],
            cwd=str(SCST_ROOT),
            check=True,
        )
    print("\nAll robustness runs finished.")
