"""
plot_5fold_boundary_main.py
Read the 5-fold summary CSV and draw the main paper figure with error bars
Panel a: Baseline / SGMP macro-F1 at four boundary strengths, error bars = 5-fold std
Panel b: SGMP - Baseline gain bars, error bars = std of the gain
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ================ config ================
DATASET_NAME = "Breast_Rep1"  # "Breast_Rep1" / "Brain_Alzheimers" / "Brain_Glioblastoma" / "Lung_MERFISH" / "Pancreas_Xenium" / "Kidney_Xenium"
ROOT_OUT = Path("./boundary/results_5fold") / DATASET_NAME
SAVE_FIG_DIR = ROOT_OUT / "figures"
SAVE_FIG_DIR.mkdir(exist_ok=True, parents=True)

# raw data of all folds
STRENGTH_ALL_CSV = ROOT_OUT / "analysis_summary" / "strength_all_fold.csv"
LEVEL_ORDER = ["Internal", "Weak Boundary", "Moderate Boundary", "Strong Boundary"]
X_TICK_LABELS = ["Internal", "Weak", "Moderate", "Strong"]
COLORS = {"Baseline": "#888800", "SGMP": "#f4781f"}
DPI = 600
Y_LIM_F1 = (0.65, 1.02)
# =======================================

if __name__ == "__main__":
    df_raw = pd.read_csv(STRENGTH_ALL_CSV)

    # pivot: index=fold, columns=(model, level), values=Macro_F1
    pivot_df = df_raw.pivot_table(index=["fold"], columns=["Model", "Level"], values="Macro_F1")

    x = np.arange(len(LEVEL_ORDER))
    width = 0.22

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # ========= panel (a): macro-F1 across boundary strengths, with error bars =========
    base_mean = []
    base_std = []
    sgmp_mean = []
    sgmp_std = []
    gain_mean = []
    gain_std = []

    for lv in LEVEL_ORDER:
        b_vals = pivot_df[("Baseline", lv)].dropna().values
        s_vals = pivot_df[("SGMP", lv)].dropna().values
        gain_vals = s_vals - b_vals

        base_mean.append(np.mean(b_vals))
        base_std.append(np.std(b_vals, ddof=1))
        sgmp_mean.append(np.mean(s_vals))
        sgmp_std.append(np.std(s_vals, ddof=1))

        gain_mean.append(np.mean(gain_vals))
        gain_std.append(np.std(gain_vals, ddof=1))

    base_mean = np.array(base_mean)
    base_std = np.array(base_std)
    sgmp_mean = np.array(sgmp_mean)
    sgmp_std = np.array(sgmp_std)
    gain_mean = np.array(gain_mean)
    gain_std = np.array(gain_std)

    ax1.errorbar(x - width / 2, base_mean, yerr=base_std, fmt="-o", capsize=5,
                 color=COLORS["Baseline"], label="Baseline", markersize=6)
    ax1.errorbar(x + width / 2, sgmp_mean, yerr=sgmp_std, fmt="-o", capsize=5,
                 color=COLORS["SGMP"], label="SGMP", markersize=6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(X_TICK_LABELS)
    ax1.set_ylabel("Macro F1")
    ax1.set_xlabel("Boundary Strength")
    ax1.set_ylim(Y_LIM_F1)
    ax1.set_title("(a) Performance across Boundary Strength")
    ax1.legend(frameon=False)
    ax1.grid(axis="y", alpha=0.3)

    # ========= panel (b): SGMP gain bars, error bars = std of the gain =========
    bars = ax2.bar(x, gain_mean, yerr=gain_std, capsize=5, width=0.45, color="#f4781f", alpha=0.85)
    ax2.axhline(y=0, color="black", lw=1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(X_TICK_LABELS)
    ax2.set_ylabel("Macro‑F1 Improvement (SGMP‑Baseline)")
    ax2.set_title("(b) F1 gain of SGMP")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(SAVE_FIG_DIR / "5fold_boundary_strength.pdf", dpi=DPI, bbox_inches="tight")
    fig.savefig(SAVE_FIG_DIR / "5fold_boundary_strength.png", dpi=DPI, bbox_inches="tight")
    plt.show()
    print(f"Figure saved: {SAVE_FIG_DIR}")
