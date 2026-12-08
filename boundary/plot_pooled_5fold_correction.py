"""
plot_pooled_5fold_correction.py
Pools the boundary cells of all five test folds and reproduces the three-panel correction figure
(a) total counts: summed over all folds
(b) error-transition confusion heatmap (all folds pooled)
(c) spatial scatter of all test-block cells on one canvas (raw section coordinates, no offset)
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ====================== config ======================
DATASET_NAME = "Lung"  # "Breast_Rep1" / "Brain_Alzheimers" / "Brain_Glioblastoma" / "Lung_MERFISH" / "Pancreas_Xenium" / "Kidney_Xenium"
ROOT_OUT = Path("./boundary/results_5fold") / DATASET_NAME
BOUNDARY_ROOT = ROOT_OUT / "boundary"
PRED_ROOT = ROOT_OUT
LABEL_MAP_PATH = Path("./boundary/results") / DATASET_NAME / "label_mapping.txt"
SAVE_DIR = ROOT_OUT / "figures"
SAVE_DIR.mkdir(exist_ok=True, parents=True)
FOLD_LIST = [0,1,2,3,4]
DPI = 600
# =================================================

def load_label_mapping(path):
    mapping = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("Label") or line.startswith("="):
                continue
            idx, name = line.strip().split("\t")
            mapping[int(idx)] = name
    return mapping


def load_and_pool_all_folds():
    """
    Loop over all folds: boundary file, baseline predictions, sgmp predictions
    Merge the boundary cells of every test fold and return one dataframe
    """
    pool_list = []
    for fold in FOLD_LIST:
        bnd_csv = BOUNDARY_ROOT / f"boundary_info_fold{fold}.csv"
        base_csv = PRED_ROOT / f"baseline_test_prediction_fold{fold}.csv"
        sgmp_csv = PRED_ROOT / f"sgmp_test_prediction_fold{fold}.csv"

        df_bnd = pd.read_csv(bnd_csv)
        df_base = pd.read_csv(base_csv)
        df_sgmp = pd.read_csv(sgmp_csv)

        df = df_bnd.merge(df_base[["cell_id", "true_label", "pred_label"]], on="cell_id")
        df = df.rename(columns={"pred_label": "baseline_pred"})
        df = df.merge(df_sgmp[["cell_id", "pred_label"]], on="cell_id")
        df = df.rename(columns={"pred_label": "samnet_pred"})
        df["fold"] = fold
        pool_list.append(df)

    df_all = pd.concat(pool_list, ignore_index=True)
    # keep boundary cells only (boundary == 1)
    df_boundary_all = df_all[df_all["boundary"] == 1].copy()
    print(f"Pooled total boundary cells across all 5‑fold: {len(df_boundary_all)}")
    return df_boundary_all


if __name__ == "__main__":
    label_map = load_label_mapping(LABEL_MAP_PATH)
    df_boundary = load_and_pool_all_folds()

    # ========= correction flags =========
    for col in ["true_label", "baseline_pred", "samnet_pred"]:
        df_boundary[f"{col}_name"] = df_boundary[col].map(label_map)

    df_boundary["baseline_error"] = (df_boundary["true_label"] != df_boundary["baseline_pred"])
    df_boundary["samnet_correct"] = (df_boundary["true_label"] == df_boundary["samnet_pred"])
    df_boundary["corrected"] = df_boundary["baseline_error"] & df_boundary["samnet_correct"]
    df_boundary["remaining_error"] = df_boundary["baseline_error"] & (~df_boundary["samnet_correct"])

    total_boundary = len(df_boundary)
    total_baseline_err = int(df_boundary["baseline_error"].sum())
    total_corrected = int(df_boundary["corrected"].sum())
    total_remaining_err = int(df_boundary["remaining_error"].sum())
    correction_rate = total_corrected / total_baseline_err * 100 if total_baseline_err > 0 else np.nan

    # ========= three panels (a)(b)(c) =========
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))

    # -------- (a) correction counts, summed over folds --------
    ax = axs[0]
    values = [total_baseline_err, total_corrected, total_remaining_err]
    bar_labels = ["Baseline\nErrors", "Corrected\nby SAMNet", "Remaining\nErrors"]
    bars = ax.bar(bar_labels, values, width=0.3, color=["#994455", "#66aadd", "#dd7777"])
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 20, f"{int(height)}", ha="center", fontsize=10)
    ax.set_title(f"(a) Boundary Error Correction Rate={correction_rate:.2f}%")
    ax.set_ylabel("Number of Cells (Pooled all 5‑fold test blocks)")
    ax.set_ylim(0, max(values) * 1.15)

    # -------- (b) pooled error-transition confusion heatmap --------
    ax = axs[1]
    df_corrected_all = df_boundary[df_boundary["corrected"]].copy()
    if len(df_corrected_all) > 0:
        ct = pd.crosstab(df_corrected_all["baseline_pred"], df_corrected_all["samnet_pred"])
        ct.index = [label_map[int(i)] for i in ct.index]
        ct.columns = [label_map[int(i)] for i in ct.columns]
        ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
        im = ax.imshow(ct.values)
        ax.set_xticks(np.arange(len(ct.columns)))
        ax.set_xticklabels(ct.columns, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(np.arange(len(ct.index)))
        ax.set_yticklabels(ct.index, fontsize=7)
        max_val = ct.values.max()
        for i in range(ct.shape[0]):
            for j in range(ct.shape[1]):
                v = ct.iloc[i, j]
                text_color = "white" if v > max_val * 0.5 else "black"
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8, color=text_color)
        ax.set_xlabel("SAMNet Correct Prediction", fontsize=9)
        ax.set_ylabel("Baseline Wrong Prediction", fontsize=9)
        ax.set_title("(b) Corrected Error Transition (Pooled all 5‑fold)", fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    else:
        ax.text(0.5, 0.5, "No corrected cases", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(b) Corrected Error Transition (Pooled all 5‑fold)")

    # -------- (c) spatial scatter: all test blocks pooled, raw section coordinates --------
    ax = axs[2]
    # all boundary test cells as a grey background
    ax.scatter(df_boundary["x_centroid"], df_boundary["y_centroid"], s=0.8, c="#d9d9d9", alpha=0.35, rasterized=True, label="Boundary cells")
    sub_corrected = df_boundary[df_boundary["corrected"]]
    sub_remaining = df_boundary[df_boundary["remaining_error"]]
    ax.scatter(sub_corrected["x_centroid"], sub_corrected["y_centroid"], s=3, c="#ab1022", alpha=0.85, rasterized=True, label="Corrected")
    ax.scatter(sub_remaining["x_centroid"], sub_remaining["y_centroid"], s=3, c="#1f77b4", alpha=0.85, rasterized=True, label="Remaining")
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("(c) Spatial Distribution (Pooled 5‑fold test blocks)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    plt.tight_layout()
    png_out = SAVE_DIR / "pooled_5fold_boundary_correction.png"
    pdf_out = SAVE_DIR / "pooled_5fold_boundary_correction.pdf"
    plt.savefig(png_out, dpi=DPI, bbox_inches="tight")
    plt.savefig(pdf_out, dpi=DPI, bbox_inches="tight")
    plt.show()

    print("\n==== Pooled 5‑fold correction summary ====")
    print(f"Total boundary test cells : {total_boundary}")
    print(f"Baseline total errors     : {total_baseline_err}")
    print(f"SAMNet corrected          : {total_corrected}")
    print(f"Remaining errors          : {total_remaining_err}")
    print(f"Correction rate           : {correction_rate:.2f} %")
    print(f"\nFigure saved: {pdf_out}")
