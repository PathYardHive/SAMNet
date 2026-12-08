# -*- coding: utf-8 -*-
"""
R3: per-class F1 comparison + Spearman correlation plots (journal palette, SVG/PDF/PNG vector output)
palette: Okabe-Ito, colour-blind friendly
  SAMNet     -> #0072B2 (blue)
  scDeepSort -> #D55E00 (orange)
usage: place this script next to the nine *_r3_*.csv files and run `python r3_plot.py`
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import spearmanr

# ---------------- journal-style settings ----------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#1a1a1a",
    "axes.labelpad": 3,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
    "figure.dpi": 300,
})

C_SAM = "#0072B2"
C_SCD = "#D55E00"
C_GRAY = "#BBBBBB"

DATASETS = ["Breast_Sample2", "MERFISH_Lung", "Skin"]
DATASET_LABEL = {
    "Breast_Sample2": "Breast Sample2",
    "MERFISH_Lung": "MERFISH Lung",
    "Skin": "Skin",
}


def load(ds):
    per = pd.read_csv(f"./Per_F1_analysis/{ds}_r3_per_class_f1.csv")
    spear = pd.read_csv(f"./Per_F1_analysis/{ds}_r3_spearman_result.csv")
    return per, spear


# ====================================================================
# Figure 1: per-class F1 comparison (grouped bars, mean test cells below each class)
# ====================================================================
def fig_per_class(ds):
    per, spear = load(ds)
    g = per.groupby("class_idx").agg(
        mean_count=("test_cell_count", "mean"),
        F1_SAM=("F1_SAMNet", "mean"),
        F1_scD=("F1_scDeepSort", "mean"),
    ).reset_index().sort_values("mean_count", ascending=True)

    cls = g["class_idx"].values
    n = len(cls)
    x = np.arange(n)
    w = 0.38

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    b1 = ax.bar(x - w / 2, g["F1_SAM"].values, w, color=C_SAM,
                label="SAMNet", edgecolor="black", linewidth=0.4)
    b2 = ax.bar(x + w / 2, g["F1_scD"].values, w, color=C_SCD,
                label="scDeepSort", edgecolor="black", linewidth=0.4)

    # value labels
    for rect, v in zip(b1, g["F1_SAM"].values):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.012,
                f"{v:.2f}", ha="center", va="bottom", fontsize=6.3, color="#1a1a1a")
    for rect, v in zip(b2, g["F1_scD"].values):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.012,
                f"{v:.2f}", ha="center", va="bottom", fontsize=6.3, color="#1a1a1a")

    ax.set_xticks(x)
    ax.set_xticklabels([f"C{int(c)}" for c in cls], fontsize=8)
    ax.set_xlabel("Cell type (ordered by mean test-cell count)")
    ax.set_ylabel("Macro-averaged F1 (5-fold mean)")
    ax.set_ylim(0, 1.12)
    ax.set_title(f"{DATASET_LABEL[ds]} — per-cell-type F1 (SAMNet vs scDeepSort)",
                 fontsize=11, pad=10)
    ax.legend(loc="upper left", ncol=1, fontsize=8.5)

    # small axis below showing the mean sample size
    ax2 = ax.twinx()
    ax2.bar(x, np.log10(g["mean_count"].values + 1), width=1.0,
            color=C_GRAY, alpha=0.28, zorder=0)
    ax2.set_ylim(0, np.log10(g["mean_count"].max() * 1.6 + 1))
    ax2.set_yticks([0, 1, 2, 3, 4])
    ax2.set_yticklabels(["$10^0$", "$10^1$", "$10^2$", "$10^3$", "$10^4$"], fontsize=7)
    ax2.set_ylabel("mean test-cell count (log)", fontsize=8)
    ax2.spines["right"].set_color(C_GRAY)

    fig.tight_layout()
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(f"{ds}_per_class_f1.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {ds}_per_class_f1.{ext}")


# ====================================================================
# Figure 2: Spearman correlation (mean class abundance vs mean ΔF1 = F1_scDeepSort - F1_SAMNet)
# ====================================================================
def fig_spearman(ds):
    per, spear = load(ds)
    g = per.groupby("class_idx").agg(
        mean_count=("test_cell_count", "mean"),
        mean_delta=("delta_F1", "mean"),
    ).dropna()

    rho = spear["spearman_rho"].iloc[0]
    pval = spear["p_value"].iloc[0]

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.scatter(g["mean_count"], g["mean_delta"], s=42, c=C_SAM,
               edgecolors="black", linewidths=0.5, zorder=3)
    for _, row in g.iterrows():
        ax.annotate(f"C{int(row.name)}", (row["mean_count"], row["mean_delta"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=7,
                    color="#333333")
    ax.axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.7)

    # simple least-squares fit line (indicates the trend only)
    if len(g) >= 3:
        z = np.polyfit(np.log10(g["mean_count"]), g["mean_delta"], 1)
        xs = np.linspace(np.log10(g["mean_count"].min() * 0.8),
                         np.log10(g["mean_count"].max() * 1.2), 50)
        ax.plot(10 ** xs, np.polyval(z, xs), color=C_SCD, linewidth=1.0, alpha=0.8)

    ax.set_xscale("log")
    ax.set_xlabel("Mean test-cell count (per class, log)")
    ax.set_ylabel("ΔF1  (scDeepSort − SAMNet)")
    ax.set_title(f"{DATASET_LABEL[ds]} — abundance vs ΔF1",
                 fontsize=11, pad=10)
    sig = "p < 0.05" if pval < 0.05 else f"p = {pval:.3f}"
    ax.text(0.03, 0.04, f"Spearman ρ = {rho:.3f}, {sig}",
            transform=ax.transAxes, fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999999", lw=0.6))
    ax.axhline(0, color="black", lw=0.6, ls="--", alpha=0.5)
    fig.tight_layout()
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(f"{ds}_spearman.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {ds}_spearman.{ext}")


# ====================================================================
# Figure 3: pooled Spearman over the three datasets (for the main figure / response letter)
# ====================================================================
def fig_spearman_combined():
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        per, spear = load(ds)
        g = per.groupby("class_idx").agg(
            mean_count=("test_cell_count", "mean"),
            mean_delta=("delta_F1", "mean")).dropna()
        rho = spear["spearman_rho"].iloc[0]
        pval = spear["p_value"].iloc[0]
        ax.scatter(g["mean_count"], g["mean_delta"], s=36, c=C_SAM,
                   edgecolors="black", linewidths=0.5, zorder=3)
        ax.axhline(0, color="black", lw=0.6, ls="--", alpha=0.6)
        if len(g) >= 3:
            z = np.polyfit(np.log10(g["mean_count"]), g["mean_delta"], 1)
            xs = np.linspace(np.log10(g["mean_count"].min() * 0.8),
                             np.log10(g["mean_count"].max() * 1.2), 50)
            ax.plot(10 ** xs, np.polyval(z, xs), color=C_SCD, lw=1.0, alpha=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("Mean test-cell count (log)")
        ax.set_title(DATASET_LABEL[ds], fontsize=11)
        sig = "p < 0.05" if pval < 0.05 else f"p = {pval:.3f}"
        ax.text(0.03, 0.05, f"ρ = {rho:.3f}\n{sig}", transform=ax.transAxes,
                fontsize=8, va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999999", lw=0.5))
    axes[0].set_ylabel("ΔF1 (scDeepSort − SAMNet)")
    fig.tight_layout()
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(f"R3_spearman_combined.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved R3_spearman_combined.{ext}")


if __name__ == "__main__":
    print("[R3 plot] generating per-class F1 comparison + Spearman correlation figures ...")
    for ds in DATASETS:
        print(f"- {ds}")
        fig_per_class(ds)
        fig_spearman(ds)
    print("- Combined")
    fig_spearman_combined()
    print("done.")
