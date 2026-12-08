"""
plot_5fold_correction_main.py
Main paper figure: boundary error-correction counts (5-fold mean ± std error bars)
Reads correction_all_fold.csv produced by run_5fold_boundary_analysis.py
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========CONFIG==========
DATASET_NAME = "Brain_Alzheimers"  # "Breast_Rep1" / "Brain_Alzheimers" / "Brain_Glioblastoma" / "Lung_MERFISH" / "Pancreas_Xenium" / "Kidney_Xenium"
ROOT_OUT = Path("./boundary/results_5fold") / DATASET_NAME
SAVE_DIR = ROOT_OUT / "figures"
SAVE_DIR.mkdir(exist_ok=True, parents=True)
CORRECTION_ALL_CSV = ROOT_OUT / "analysis_summary" / "correction_all_fold.csv"
DPI = 600
# ==========================

if __name__ == "__main__":
    df = pd.read_csv(CORRECTION_ALL_CSV)
    cols = ["baseline_error","sam_corrected","remaining_error"]
    mean_vals = df[cols].mean().values
    std_vals = df[cols].std(ddof=1).values
    corr_rate_mean = df["correction_rate_pct"].mean()
    corr_rate_std = df["correction_rate_pct"].std(ddof=1)

    labels = ["Baseline\nErrors","Corrected\nby SAMNet","Remaining\nErrors"]
    colors = ["#994455","#66aadd","#dd7777"]

    fig, ax = plt.subplots(figsize=(7,5))
    x = np.arange(len(labels))
    bars = ax.bar(x, mean_vals, yerr=std_vals, capsize=6, color=colors, width=0.45)

    for idx, bar in enumerate(bars):
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+std_vals[idx]+10,
                f"{int(round(mean_vals[idx]))}", ha="center", fontsize=10)

    ax.set_ylabel("Number of boundary cells")
    ax.set_title(f"Boundary Error Correction\nCorrection rate = {corr_rate_mean:.2f}±{corr_rate_std:.2f} %")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    plt.tight_layout()

    out_png = SAVE_DIR / "5fold_correction_main.png"
    out_pdf = SAVE_DIR / "5fold_correction_main.pdf"
    plt.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.show()
    print(f"Saved main figure: {out_pdf}")
    print(f"Mean correction rate {corr_rate_mean:.2f} ± {corr_rate_std:.2f} %")
