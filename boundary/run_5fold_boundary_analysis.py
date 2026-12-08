"""
run_5fold_boundary_analysis.py
Loop over folds 0-4: boundary evaluation, boundary correction and boundary-strength stratified evaluation
Output: raw CSV per fold + 5-fold aggregated mean±std summary CSV
ACC is added only to the strength module; the boundary module keeps its original logic
"""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
# ====================== config ======================
DATASET_NAME = "Lung"  # dataset name, determines the paths
ROOT_OUT = Path("./boundary/results_5fold") / DATASET_NAME
PRED_ROOT = ROOT_OUT
BOUNDARY_ROOT = ROOT_OUT / "boundary"
LABEL_MAP = Path("./boundary/results") / DATASET_NAME / "label_mapping.txt"
FOLD_LIST = [0, 1, 2, 3, 4]
# ====================================================================
def run_evaluate_boundary(boundary_csv: str, baseline_pred_csv: str, sgmp_pred_csv: str):
    boundary_df = pd.read_csv(boundary_csv)
    result_list = []
    for model_name, pred_path in zip(["Baseline", "SGMP"], [baseline_pred_csv, sgmp_pred_csv]):
        pred = pd.read_csv(pred_path)
        df = pred.merge(boundary_df[["cell_id", "boundary"]], on="cell_id", how="inner")
        subsets = {
            "Overall": np.ones(len(df), dtype=bool),
            "Boundary": df["boundary"] == 1,
            "Internal": df["boundary"] == 0
        }
        for name, mask in subsets.items():
            y_true = df.loc[mask, "true_label"]
            y_pred = df.loc[mask, "pred_label"]
            mf1 = f1_score(y_true, y_pred, average="macro")
            result_list.append({
                "fold": None,
                "Model": model_name,
                "Subset": name,
                "Macro_F1": mf1,
                "N_cells": int(mask.sum())
            })
    return pd.DataFrame(result_list)


def run_boundary_correction(boundary_csv: str, baseline_pred_csv: str, sgmp_pred_csv: str, label_mapping_path: str):
    boundary = pd.read_csv(boundary_csv)
    base = pd.read_csv(baseline_pred_csv)
    sam = pd.read_csv(sgmp_pred_csv)
    mapping = {}
    with open(label_mapping_path, "r", encoding="utf‑8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("Label") or line.startswith("="):
                continue
            idx, name = line.split("\t")
            mapping[int(idx)] = name
    df = boundary[["cell_id", "x_centroid", "y_centroid", "boundary", "heterogeneity"]]
    df = df.merge(base[["cell_id", "true_label", "pred_label"]], on="cell_id")
    df = df.rename(columns={"pred_label": "baseline_pred"})
    df = df.merge(sam[["cell_id", "pred_label"]], on="cell_id")
    df = df.rename(columns={"pred_label": "samnet_pred"})
    for col in ["true_label", "baseline_pred", "samnet_pred"]:
        df[f"{col}_name"] = df[col].map(mapping)
    boundary_df = df[df["boundary"] == 1].copy()
    boundary_df["baseline_error"] = (boundary_df["true_label"] != boundary_df["baseline_pred"])
    boundary_df["samnet_correct"] = (boundary_df["true_label"] == boundary_df["samnet_pred"])
    boundary_df["corrected"] = boundary_df["baseline_error"] & boundary_df["samnet_correct"]
    boundary_df["remaining_error"] = boundary_df["baseline_error"] & (~boundary_df["samnet_correct"])
    total_boundary = len(boundary_df)
    total_baseline_error = int(boundary_df["baseline_error"].sum())
    corrected = int(boundary_df["corrected"].sum())
    remaining = int(boundary_df["remaining_error"].sum())
    corr_rate = corrected / total_baseline_error * 100 if total_baseline_error > 0 else np.nan
    stat_dict = {
        "total_boundary_cells": total_boundary,
        "baseline_error": total_baseline_error,
        "sam_corrected": corrected,
        "remaining_error": remaining,
        "correction_rate_pct": corr_rate
    }
    return stat_dict, boundary_df


def assign_strength(h):
    if h == 0:
        return "Internal"
    elif h <= 0.375:
        return "Weak Boundary"
    elif h <= 0.625:
        return "Moderate Boundary"
    else:
        return "Strong Boundary"


def run_evaluate_strength(boundary_csv: str, baseline_pred_csv: str, sgmp_pred_csv: str):
    boundary_df = pd.read_csv(boundary_csv)
    res_all = []
    for m_name, pred_path in zip(["Baseline", "SGMP"], [baseline_pred_csv, sgmp_pred_csv]):
        pred_df = pd.read_csv(pred_path)
        df = pred_df.merge(boundary_df[["cell_id", "heterogeneity"]], on="cell_id", how="inner")
        df["boundary_strength"] = df["heterogeneity"].apply(assign_strength)
        level_order = ["Internal", "Weak Boundary", "Moderate Boundary", "Strong Boundary"]
        for lv in level_order:
            sub = df[df["boundary_strength"] == lv]
            if len(sub) == 0:
                continue
            mf1 = f1_score(sub["true_label"], sub["pred_label"], average="macro")
            acc = accuracy_score(sub["true_label"], sub["pred_label"])
            res_all.append({
                "Model": m_name,
                "Level": lv,
                "Macro_F1": mf1,
                "ACC": acc,
                "N_cells": len(sub)
            })
    return pd.DataFrame(res_all)


if __name__ == "__main__":
    all_boundary_eval = []
    all_correction_stat = []
    all_strength_eval = []
    for fold in FOLD_LIST:
        print("-" * 50)
        print(f"Processing fold {fold}")
        bnd_csv = str(BOUNDARY_ROOT / f"boundary_info_fold{fold}.csv")
        base_pred = str(PRED_ROOT / f"baseline_test_prediction_fold{fold}.csv")
        sgmp_pred = str(PRED_ROOT / f"sgmp_test_prediction_fold{fold}.csv")
        df_be = run_evaluate_boundary(bnd_csv, base_pred, sgmp_pred)
        df_be["fold"] = fold
        all_boundary_eval.append(df_be)
        corr_stat, _ = run_boundary_correction(bnd_csv, base_pred, sgmp_pred, str(LABEL_MAP))
        corr_stat["fold"] = fold
        all_correction_stat.append(corr_stat)
        df_st = run_evaluate_strength(bnd_csv, base_pred, sgmp_pred)
        df_st["fold"] = fold
        all_strength_eval.append(df_st)

    df_boundary_all = pd.concat(all_boundary_eval, ignore_index=True)
    df_corr_all = pd.DataFrame(all_correction_stat)
    df_strength_all = pd.concat(all_strength_eval, ignore_index=True)

    out_dir = ROOT_OUT / "analysis_summary"
    out_dir.mkdir(exist_ok=True, parents=True)

    # boundary: original logic, only Macro_F1 is aggregated
    agg_boundary = df_boundary_all.groupby(["Model", "Subset"])["Macro_F1"].agg(["mean", "std"]).reset_index()
    # strength: both Macro_F1 and ACC are aggregated
    agg_strength = df_strength_all.groupby(["Model", "Level"])[["Macro_F1", "ACC"]].agg(["mean", "std"]).reset_index()

    agg_corr = df_corr_all[["total_boundary_cells", "baseline_error", "sam_corrected", "remaining_error", "correction_rate_pct"]].agg(["mean", "std"]).T.reset_index()

    df_boundary_all.to_csv(out_dir / "boundary_performance_all_fold.csv", index=False)
    agg_boundary.to_csv(out_dir / "boundary_performance_mean_std.csv", index=False)
    df_corr_all.to_csv(out_dir / "correction_all_fold.csv", index=False)
    agg_corr.to_csv(out_dir / "correction_mean_std.csv", index=False)
    df_strength_all.to_csv(out_dir / "strength_all_fold.csv", index=False)
    agg_strength.to_csv(out_dir / "strength_mean_std.csv", index=False)

    print("\n=====5‑fold boundary analysis finished =====")
    print("agg_boundary:\n", agg_boundary.to_string())
    print("\nagg_correction:\n", agg_corr.to_string())
    print("\nagg_strength:\n", agg_strength.to_string())
