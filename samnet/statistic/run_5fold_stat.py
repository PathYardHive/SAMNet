import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
from statistical_test import (
    bootstrap_confidence_interval,
    mcnemar_pairwise_test,
    multiple_comparison_correction,
    get_significance_mark,
    calculate_metrics
)

# ====================== paths ======================
N_FOLDS = 5
# per-fold SAMNet predictions (produced by samnet/main.py)
SAMNET_PRED_ROOT = Path("./kfold_samnet_preds/MERFISH_Lung")
# per-fold scDeepSort results (produced by its run_5fold.py)
SCDEEP_RESULT_ROOT = Path("./external/scDeepSort/kfold_run/MERFISH_Lung")
# statistical result output
STAT_OUT = Path("./stat_5fold_out/MERFISH_Lung")
STAT_OUT.mkdir(exist_ok=True, parents=True)

model_list = ["Baseline", "GAT", "GraphSAGE", "SAMNet", "scDeepSort"]

# stores the 5-fold metrics of each model
fold_metrics = {m:[] for m in model_list}
# per-fold McNemar results
perfold_mcnemar_rows = []
# per-fold bootstrap CI
perfold_ci_rows = []

for fold_i in range(N_FOLDS):
    print(f"\n============= Process Fold {fold_i} ===============")
    # 1. read this fold's SAMNet predictions
    samnet_csv = SAMNET_PRED_ROOT / f"fold{fold_i}_samnet_pred.csv"
    df_sam = pd.read_csv(samnet_csv)
    # 2. read this fold's scDeepSort predictions
    scdeep_csv = SCDEEP_RESULT_ROOT / f"result_fold{fold_i}" / "scdeepsort_best.csv"
    df_scd = pd.read_csv(scdeep_csv)
    df_scd = df_scd.rename(columns={"y_pred":"scDeepSort"})[["cell_id","scDeepSort"]]

    # merge all model predictions, aligned on cell_id
    df_fold = pd.merge(df_sam, df_scd, on="cell_id", how="inner")
    # check ground-truth consistency
    assert np.array_equal(df_fold["y_true"].values, df_scd.merge(df_sam,on="cell_id")["y_true"].values), f"fold{fold_i}: labels do not match!"

    y_true_fold = df_fold["y_true"].values
    # collect y_pred of every model in this fold
    pred_dict = {}
    for m in model_list:
        pred_dict[m] = df_fold[m].values
        met = calculate_metrics(y_true_fold, pred_dict[m])
        fold_metrics[m].append(met)

    # ---------- within-fold: bootstrap CI ----------
    for m in model_list:
        ci = bootstrap_confidence_interval(y_true_fold, pred_dict[m])
        for metric in ["acc","macro_f1","weighted_f1"]:
            item = ci[metric]
            perfold_ci_rows.append({
                "fold": fold_i,
                "model": m,
                "metric": metric,
                "point": item["point"],
                "ci_low": item["ci_low"],
                "ci_high": item["ci_high"]
            })

    # ---------- within-fold: pairwise McNemar (valid only for the same cells of the same fold) ----------
    ours = "SAMNet"
    others = [x for x in model_list if x != ours]
    p_raw_list = []
    comp_names = []
    for other in others:
        p = mcnemar_pairwise_test(y_true_fold, pred_dict[ours], pred_dict[other])
        p_raw_list.append(p)
        comp_names.append(f"{ours}_vs_{other}")
    p_corrected = multiple_comparison_correction(p_raw_list)
    for comp_n, pr, pc in zip(comp_names, p_raw_list, p_corrected):
        perfold_mcnemar_rows.append({
            "fold": fold_i,
            "comparison": comp_n,
            "raw_p": pr,
            "corrected_p": pc,
            "sig_mark": get_significance_mark(pc)
        })

# ================== all folds loaded =====================
# 1. flatten the 5-fold metrics and compute mean ± std
agg_rows = []
for m in model_list:
    acc_arr = np.array([fm["acc"] for fm in fold_metrics[m]])
    mf1_arr = np.array([fm["macro_f1"] for fm in fold_metrics[m]])
    wf1_arr = np.array([fm["weighted_f1"] for fm in fold_metrics[m]])
    agg_rows.append({
        "model":m,
        "acc_mean":np.mean(acc_arr),
        "acc_std":np.std(acc_arr, ddof=1),
        "macro_f1_mean":np.mean(mf1_arr),
        "macro_f1_std":np.std(mf1_arr, ddof=1),
        "weighted_f1_mean":np.mean(wf1_arr),
        "weighted_f1_std":np.std(wf1_arr, ddof=1),
        "acc_folds": list(acc_arr),
        "macro_f1_folds": list(mf1_arr)
    })

df_agg = pd.DataFrame(agg_rows)
df_agg.to_csv(STAT_OUT/"5fold_summary_mean_std.csv", index=False, encoding="utf-8-sig")

# 2. fold-level significance: Wilcoxon signed-rank test (paired, the 5 folds are the samples, non-parametric)
# compares SAMNet against every other model on macro-F1
ours_model = "SAMNet"
compare_models = [x for x in model_list if x != ours_model]
wilcoxon_rows = []
ours_mf1 = np.array([fm["macro_f1"] for fm in fold_metrics[ours_model]])
for cmp_m in compare_models:
    cmp_mf1 = np.array([fm["macro_f1"] for fm in fold_metrics[cmp_m]])
    # zero_method='wilcox': all-zero differences give p=1
    res = wilcoxon(ours_mf1, cmp_mf1, zero_method="wilcox")
    wilcoxon_rows.append({
        "comparison":f"{ours_model}_vs_{cmp_m}",
        "statistic":res.statistic,
        "p_value":res.pvalue,
        "sig_mark": get_significance_mark(res.pvalue)
    })
df_wilcox = pd.DataFrame(wilcoxon_rows)
df_wilcox.to_csv(STAT_OUT/"fold_level_wilcoxon_test.csv",index=False,encoding="utf-8-sig")

# 3. save the within-fold statistics
df_ci = pd.DataFrame(perfold_ci_rows)
df_ci.to_csv(STAT_OUT/"per_fold_bootstrap_ci.csv",index=False,encoding="utf-8-sig")
df_mcnemar = pd.DataFrame(perfold_mcnemar_rows)
df_mcnemar.to_csv(STAT_OUT/"per_fold_mcnemar.csv",index=False,encoding="utf-8-sig")

# ========= print the summary ========
print("\n======== 5-Fold Summary (mean ± std) ========")
for _,row in df_agg.iterrows():
    print(f"{row['model']:12s} | Acc {row['acc_mean']:.4f}±{row['acc_std']:.4f} | Macro-F1 {row['macro_f1_mean']:.4f}±{row['macro_f1_std']:.4f}")

print("\n===== Fold-level Wilcoxon signed-rank test (macro-F1) =====")
for _,r in df_wilcox.iterrows():
    print(f"{r['comparison']:25s} | p={r['p_value']:.4f} {r['sig_mark']}")

print(f"\nAll statistics written to:{STAT_OUT.resolve()}")
