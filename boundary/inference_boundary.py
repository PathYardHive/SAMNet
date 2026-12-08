import sys
from pathlib import Path
cur_file = Path(__file__).resolve()
scst_root = cur_file.parent.parent
net_root = scst_root / "samnet"
if str(scst_root) not in sys.path:
    sys.path.insert(0, str(scst_root))
if str(net_root) not in sys.path:
    sys.path.insert(0, str(net_root))

import torch
import random
import pandas as pd
import numpy as np
from samnet.preprocess import XeniumPreprocessor
from samnet.graph import SpatialGraphBuilder
from samnet.ablations.Baseline import BaselineNet
from samnet.ablations.SGMPNet_Gate import SGMPNet_G
from samnet.config import *

# ===================== config =====================
DATASET_NAME = "Brain_Alzheimers"
# checkpoint directory
ROOT_CKPT = Path(SAVE_PATH) / DATASET_NAME
print(f"[INFO] Checkpoint root dir: {ROOT_CKPT}")
assert (ROOT_CKPT / "sgmp_5fold_best_fold0.pth").exists(), "checkpoint file not found, please check ROOT_CKPT!"

OUTPUT_ROOT = Path("./boundary/results_5fold") / DATASET_NAME
FOLD_LIST = [0, 1, 2, 3, 4]
MODEL_NAME = "sgmp"  # "baseline" / "sgmp"
DEVICE = DEVICE
SEED_GLOBAL = SEED

CKPT_TPL = "{model}_5fold_best_fold{fold}.pth"
OUT_CSV_TPL = "{model}_test_prediction_fold{fold}.csv"

# split npz path: stores train_ids, val_ids, test_ids
MASK_ROOT = Path("./kfold_npz/Brain_Alzheimers")
NPZ_TPL = "fixed_3way_split_fold{fold}.npz"
# ====================================================================

def set_seed(seed=SEED_GLOBAL):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_model(model_type: str, gene_dim: int, n_classes: int):
    if model_type == "sgmp":
        return SGMPNet_G(gene_dim, HIDDEN_DIM, n_classes, NUM_HEADS, DROPOUT)
    elif model_type == "baseline":
        return BaselineNet(gene_dim, HIDDEN_DIM, n_classes, DROPOUT)
    else:
        raise ValueError(f"not support model_type:{model_type}")

def load_fold_checkpoint(model, fold:int, model_type:str):
    ckpt_name = CKPT_TPL.format(model=model_type, fold=fold)
    ckpt_path = ROOT_CKPT / ckpt_name
    print(f"\n>> Fold {fold}, load checkpoint: {ckpt_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {str(ckpt_path)}")
    state_dict = torch.load(str(ckpt_path), map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model

def load_fold_masks(fold:int, n_cells:int):
    """
    Read the npz (keys: train_ids, val_ids, test_ids) holding cell indices
    n_cells: total number of cells, used to build the boolean masks
    return: train_mask, val_mask, test_mask (np.ndarray bool)
    """
    npz_path = MASK_ROOT / NPZ_TPL.format(fold=fold)
    print(f"[DEBUG fold{fold}] npz path: {str(npz_path)} | exists={npz_path.exists()}")
    if not npz_path.exists():
        raise FileNotFoundError(f"fold {fold} npz file not found: {npz_path}")

    data = np.load(npz_path)
    print(f"[DEBUG] npz contains keys: {data.files}")
    train_ids = data["train_ids"]
    val_ids   = data["val_ids"]
    test_ids  = data["test_ids"]

    # convert the id lists into boolean masks, initially all False
    train_mask = np.zeros(n_cells, dtype=bool)
    val_mask   = np.zeros(n_cells, dtype=bool)
    test_mask  = np.zeros(n_cells, dtype=bool)

    train_mask[train_ids] = True
    val_mask[val_ids]     = True
    test_mask[test_ids]   = True

    print(f"[DEBUG fold{fold}] train:{np.sum(train_mask)}, val:{np.sum(val_mask)}, test:{np.sum(test_mask)}")
    return train_mask, val_mask, test_mask

def build_graph_with_custom_mask(dataset, train_mask, val_mask, test_mask):
    graph = SpatialGraphBuilder(dataset).build()
    # overwrite the masks to disable the automatic split inside build()
    graph.train_mask = torch.from_numpy(train_mask).bool()
    graph.val_mask   = torch.from_numpy(val_mask).bool()
    graph.test_mask  = torch.from_numpy(test_mask).bool()
    return graph

@torch.no_grad()
def run_inference(model, graph):
    graph.node_feature = graph.node_feature.to(DEVICE)
    output = model(graph)
    logits = output["logits"]
    pred = torch.argmax(logits, dim=1).cpu().numpy()
    true = graph.labels.cpu().numpy()
    test_mask_np = graph.test_mask.cpu().numpy()

    pred_test = pred[test_mask_np]
    true_test = true[test_mask_np]
    return pred_test, true_test, test_mask_np

def save_fold_result(df_full, test_mask_np, pred_test, true_test, out_csv):
    df_out = df_full.loc[test_mask_np].copy()
    df_out["true_label"] = true_test
    df_out["pred_label"] = pred_test
    df_out.to_csv(out_csv, index=False)
    print(f"Save fold prediction -> {out_csv}, test cells: {len(df_out)}")
    return df_out

def main():
    set_seed()
    OUTPUT_ROOT.mkdir(exist_ok=True, parents=True)
    dataset = XeniumPreprocessor().load_data()
    df_cells_full = dataset.cells_filtered.copy()
    n_cells = len(df_cells_full)
    print(f"[INFO] total cells: {n_cells}")

    all_fold_records = []
    for fold in FOLD_LIST:
        print("="*60)
        print(f"====== Process fold {fold} ======")
        # pass the total cell count so the id index becomes a boolean mask
        train_mask, val_mask, test_mask = load_fold_masks(fold, n_cells)
        graph = build_graph_with_custom_mask(dataset, train_mask, val_mask, test_mask)
        gene_dim = dataset.expr_norm.shape[1]
        n_classes = graph.n_classes
        model = get_model(MODEL_NAME, gene_dim, n_classes)
        model = load_fold_checkpoint(model, fold, MODEL_NAME)
        pred_test, true_test, test_mask_np = run_inference(model, graph)
        out_csv_path = OUTPUT_ROOT / OUT_CSV_TPL.format(model=MODEL_NAME, fold=fold)
        df_fold = save_fold_result(df_cells_full, test_mask_np, pred_test, true_test, out_csv_path)

        record = {
            "fold": fold,
            "n_test_cells": len(df_fold),
            "csv_path": str(out_csv_path)
        }
        all_fold_records.append(record)

    summary_df = pd.DataFrame(all_fold_records)
    summary_out = OUTPUT_ROOT / f"{MODEL_NAME}_5fold_pred_summary.csv"
    summary_df.to_csv(summary_out, index=False)
    print("\n" + "="*60)
    print(f"5-fold inference finished. summary saved: {summary_out}")
    print(summary_df)

if __name__=="__main__":
    main()
