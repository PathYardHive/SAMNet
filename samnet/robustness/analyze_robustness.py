"""
Robustness summary analysis:
1. read the per-fold metrics of baseline / sgmp_G for every tag
2. report mean ± std for each configuration
3. pool all paired folds and run an exact Wilcoxon signed-rank test (3 offsets x 5 folds = n=15;
   n=25 when --extra-seeds was run)

Usage (from the repository root):  python samnet/robustness/analyze_robustness.py
Analyses Breast_Rep1 by default (edit the ds variable to switch dataset). Requires both baseline and sgmp_G runs to be finished.
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

SCST_ROOT = Path(__file__).resolve().parents[2]
ROOT = SCST_ROOT / "samnet" / "results" / "robustness"

TAGS = ["main", "off25", "off50"]
EXTRA_TAGS = ["seed43", "seed44"]  # included automatically when present

if __name__ == "__main__":
    ds = "Breast_Rep1"
    tags = [t for t in TAGS + EXTRA_TAGS
            if (ROOT / ds / t / "fold_metrics_sgmp_G.csv").exists()]
    if len(tags) < len(TAGS):
        print(f"[warning] only found {tags}, expected at least {TAGS}")

    frames = []
    for tag in tags:
        fb = ROOT / ds / tag / "fold_metrics_baseline.csv"
        fs = ROOT / ds / tag / "fold_metrics_sgmp_G.csv"
        if not (fb.exists() and fs.exists()):
            print(f"[skip] {tag}: baseline/sgmp_G metric files are incomplete")
            continue
        b = pd.read_csv(fb).add_suffix("_base")
        s = pd.read_csv(fs).add_suffix("_sgmp")
        m = pd.concat([b, s], axis=1)
        m = m.loc[:, ~m.columns.duplicated()]  # drop duplicated fold columns
        m["tag"] = tag
        frames.append(m)

    pool = pd.concat(frames, ignore_index=True)
    print(f"\n===== {ds}: 5-fold mean per configuration =====")
    print(pool.groupby("tag")[["macro_f1_base", "macro_f1_sgmp",
                               "acc_base", "acc_sgmp"]].agg(["mean", "std"]).round(4))

    print(f"\n===== pooled paired test (n = {len(pool)} paired folds) =====")
    for metric in ["acc", "macro_f1", "weighted_f1"]:
        d = (pool[f"{metric}_sgmp"] - pool[f"{metric}_base"]).values
        stat, p = wilcoxon(d, alternative="two-sided", mode="exact")
        print(f"{metric:12s}: mean Δ = {d.mean():+.4f} | "
              f"SAMNet wins {int((d > 0).sum())}/{len(d)} folds | "
              f"exact Wilcoxon p = {p:.2e}")

    # save the pooled results for direct use in the supplementary table
    out_csv = ROOT / ds / f"pooled_robustness_{ds}.csv"
    pool.to_csv(out_csv, index=False)
    print(f"\npooled results saved -> {out_csv}")
