import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import json
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import spearmanr
from samnet.graph import SpatialGraphBuilder
from samnet.preprocess import XeniumPreprocessor
from samnet.preprocess import MERFISHPreprocessor
from samnet.config import HIDDEN_DIM, NUM_HEADS, DROPOUT,TAR_PATH, SAMPLE_PATH, ANNO_FILE
from samnet.ablations.SGMPNet_Gate import SGMPNet_G

# ===================== [edit the paths here] =====================
TISSUE = "MERFISH_Lung"
N_FOLDS = 5
SPLIT_NPZ_ROOT = Path("./kfold_npz/MERFISH_Lung/")
CKPT_ROOT = Path("./samnet/results/MERFISH_Lung/")
# root of the per-fold scDeepSort outputs (where its run_5fold.py writes)
SCDEEP_ROOT = Path("./kfold_run/MERFISH_Lung/")

OUT_SUMMARY = Path(f"./Per_F1_analysis/{TISSUE}_foldwise_summary.csv")
OUT_PERCLASS = Path(f"./Per_F1_analysis/{TISSUE}_per_class_f1.csv")
OUT_SPEARMAN = Path(f"./Per_F1_analysis/{TISSUE}_spearman_result.csv")
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
# =========================================================

# load the raw dataset exactly as in training to obtain all_labels over the global local_cell_id index
# dataset = XeniumPreprocessor().load_data()
dataset = MERFISHPreprocessor(TAR_PATH, SAMPLE_PATH, ANNO_FILE).load_data()
id2label = dataset.label_names
label_mapping = {str(i): name for i,name in enumerate(id2label)}
with open(f"./Per_F1_analysis/{TISSUE}_id2label.json","w",encoding="utf‑8") as f:
    json.dump(label_mapping,f,ensure_ascii=False,indent=2)
print(f"Wrote Per_F1_analysis/{TISSUE}_id2label.json (key: class_idx as string, value: cell type name)")
all_labels = dataset.labels
cell_ids_np = np.array(dataset.cell_ids)

df_fold_summary = pd.DataFrame()
df_perclass = pd.DataFrame()

for fold_i in range(N_FOLDS):
    print(f"\n==== Processing Fold {fold_i} ====")
    # 1. read this fold's split npz
    npz_path = SPLIT_NPZ_ROOT / f"fixed_3way_split_fold{fold_i}.npz"
    arr = np.load(npz_path, allow_pickle=True)
    test_idx_raw = arr["test_ids"]
    test_node_idx = np.asarray(test_idx_raw.tolist(), dtype=int)
    print(f"Fold {fold_i} test local cell count: {len(test_node_idx)}")

    # 2. read this fold's scDeepSort predictions (one CSV per fold!)
    scdeep_csv = SCDEEP_ROOT / f"result_fold{fold_i}" / "scdeepsort_best.csv"
    df_scd_fold = pd.read_csv(scdeep_csv)
    # sanity check: the CSV cell_id values must match the npz test_ids exactly
    assert set(df_scd_fold["cell_id"].tolist()) == set(test_node_idx.tolist()), \
        f"Fold {fold_i}: scDeepSort csv cell_id does not match the split npz test_ids!"
    # reorder the dataframe by test_node_idx so it aligns with SAMNet's arrays
    df_scd_fold = df_scd_fold.set_index("cell_id").loc[test_node_idx].reset_index()
    y_true_scd = df_scd_fold["y_true"].values
    pred_scd = df_scd_fold["y_pred"].values

    # 3. SAMNet inference
    graph = SpatialGraphBuilder(dataset).build()
    gene_dim = dataset.expr_norm.shape[1]
    n_classes = graph.n_classes
    model = SGMPNet_G(gene_dim, HIDDEN_DIM, n_classes, NUM_HEADS, DROPOUT).to(DEVICE)

    ckpt_path = CKPT_ROOT / f"sgmp_5fold_best_fold{fold_i}.pth"
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt)
    model.eval()

    with torch.no_grad():
        out = model(graph)
        logits = out["logits"].cpu()

    y_true_sam = all_labels[test_node_idx]
    pred_sam = logits[test_node_idx].argmax(dim=1).numpy()

    # strict ground-truth check: label encoding must be identical
    if not np.array_equal(y_true_sam, y_true_scd):
        raise RuntimeError(f"Fold {fold_i}: y_true mismatch, label encoding differs!")

    # overall metrics
    acc_sam = accuracy_score(y_true_sam, pred_sam)
    macf1_sam = f1_score(y_true_sam, pred_sam, average="macro", zero_division=0.0)
    wgtf1_sam = f1_score(y_true_sam, pred_sam, average="weighted", zero_division=0.0)

    acc_scd = accuracy_score(y_true_scd, pred_scd)
    macf1_scd = f1_score(y_true_scd, pred_scd, average="macro", zero_division=0.0)
    wgtf1_scd = f1_score(y_true_scd, pred_scd, average="weighted", zero_division=0.0)

    row_sam = {
        "dataset": TISSUE, "fold": fold_i, "model": "SAMNet",
        "ACC": acc_sam, "MacroF1": macf1_sam, "WeightedF1": wgtf1_sam
    }
    row_scd = {
        "dataset": TISSUE, "fold": fold_i, "model": "scDeepSort",
        "ACC": acc_scd, "MacroF1": macf1_scd, "WeightedF1": wgtf1_scd
    }
    df_fold_summary = pd.concat([df_fold_summary, pd.DataFrame([row_sam, row_scd])], ignore_index=True)

    # per-class F1
    perclass_f1_sam = f1_score(y_true_sam, pred_sam, average=None, zero_division=0.0)
    perclass_f1_scd = f1_score(y_true_scd, pred_scd, average=None, zero_division=0.0)
    cls_counts = np.bincount(y_true_sam, minlength=n_classes)

    for cls_idx in range(n_classes):
        cnt = int(cls_counts[cls_idx])
        f1_s = float(perclass_f1_sam[cls_idx]) if cls_idx < len(perclass_f1_sam) else 0.0
        f1_d = float(perclass_f1_scd[cls_idx]) if cls_idx < len(perclass_f1_scd) else 0.0
        delta = f1_d - f1_s
        df_perclass = pd.concat([df_perclass, pd.DataFrame([{
            "dataset": TISSUE, "fold": fold_i, "class_idx": cls_idx,
            "test_cell_count": cnt, "F1_SAMNet": f1_s, "F1_scDeepSort": f1_d, "delta_F1": delta
        }])], ignore_index=True)

    df_fold_summary.to_csv(OUT_SUMMARY, index=False)
    df_perclass.to_csv(OUT_PERCLASS, index=False)

# ========= all 5 folds done; Spearman correlation: cell count vs delta_F1 (scDeepSort - SAMNet) =========
cls_mean = df_perclass.groupby(["dataset", "class_idx"]).agg(
    mean_count=("test_cell_count", "mean"),
    mean_deltaF1=("delta_F1", "mean")
).reset_index()

rho, pval = spearmanr(cls_mean["mean_count"], cls_mean["mean_deltaF1"])
spear_df = pd.DataFrame([{"dataset": TISSUE, "spearman_rho": rho, "p_value": pval}])
spear_df.to_csv(OUT_SPEARMAN, index=False)

print(f"\n{TISSUE} per-class F1 analysis finished.")
print(f"Spearman correlation: rho = {rho:.4f}, p‑value = {pval:.4e}")
