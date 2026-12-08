import random
import sys
import numpy as np
import pandas as pd
import torch
import dgl
from pathlib import Path

# This script lives in samnet/statistic/, so samnet/ must be added to sys.path to import config / graph / ablations
SAMNET_ROOT = Path(__file__).resolve().parent.parent
if str(SAMNET_ROOT) not in sys.path:
    sys.path.insert(0, str(SAMNET_ROOT))

from config import *
from preprocess import MERFISHPreprocessor
from preprocess import XeniumPreprocessor
from types import SimpleNamespace
from graph import SpatialGraphBuilder, spatial_block_kfold_masks
from ablations.Baseline import BaselineNet
from ablations.SGMPNet_Gate import SGMPNet_G
from ablations.GraphSAGE import GraphSAGE_Expr
from ablations.GAT import GAT_Expr

def set_seed(seed=SEED):
    random.seed(seed)
    dgl.seed(42)
    dgl.random.seed(42)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_model_infer(model_cls, weight_path, graph, model_kwargs, device):
    """Load the checkpoint of one fold and return local_cell_id, y_true, y_pred for its test set."""
    model = model_cls(**model_kwargs).to(device)
    ckpt = torch.load(weight_path, map_location=device)
    # Compatible with both plain state_dict checkpoints and dicts holding the weights under the "model" key
    if "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt
    state_dict = {k.replace("module.",""):v for k,v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()

    # ---- SimpleNamespace allows attribute access (.g1, .node_feature) and fits every model's forward signature ----
    g_inf = SimpleNamespace(
        g1 = graph.g1.to(device),
        node_feature = graph.node_feature.to(device)
    )

    with torch.no_grad():
        out = model(g_inf)
        logits = out["logits"]

    test_mask = graph.test_mask.to(device)
    local_idx = torch.where(test_mask)[0].cpu().numpy()
    y_true = graph.labels[test_mask].cpu().numpy()
    y_pred = logits[test_mask].argmax(dim=1).cpu().numpy()
    return local_idx, y_true, y_pred


def main():
    set_seed(SEED)
    device = DEVICE
    # ========= 1. build the global graph =========
    print("Loading dataset & build global spatial graph ...")
    dataset = MERFISHPreprocessor(TAR_PATH, SAMPLE_PATH, ANNO_FILE).load_data()
    # dataset = XeniumPreprocessor().load_data()
    graph = SpatialGraphBuilder(dataset).build()
    gene_dim = dataset.expr_norm.shape[1]

    # ========= 2. reproduce exactly the same 5-fold split =========
    N_FOLDS =5
    fold_splits = spatial_block_kfold_masks(
        coords=graph.coords.cpu().numpy(),
        n_folds=N_FOLDS,
        grid_n=SPLIT_GRID_N,
        seed=SEED
    )
    # output directory for the per-fold prediction CSVs read by run_5fold_stat.py
    pred_out_root = Path("./kfold_samnet_preds/MERFISH_Lung")
    pred_out_root.mkdir(exist_ok=True,parents=True)

    # {model name: (model class, kwargs, checkpoint filename template; {fold_i} is filled with 0..4)}
    model_info = [
        ("Baseline", BaselineNet,
         dict(in_dim=gene_dim, hidden_dim=HIDDEN_DIM, n_classes=graph.n_classes, dropout=DROPOUT),
         "./samnet/results/MERFISH_Lung/baseline_5fold_best_fold{fold_i}.pth"),

        ("GAT", GAT_Expr,
         dict(in_dim=gene_dim, hidden_dim=HIDDEN_DIM, n_classes=graph.n_classes, num_heads=NUM_HEADS, dropout=DROPOUT),
         "./samnet/results/MERFISH_Lung/GAT_best_fold{fold_i}.pth"),

        ("GraphSAGE", GraphSAGE_Expr,
         dict(in_dim=gene_dim, hidden_dim=HIDDEN_DIM, n_classes=graph.n_classes, dropout=DROPOUT),
         "./samnet/results/MERFISH_Lung/graphsage_5fold_best_fold{fold_i}.pth"),

        ("SAMNet", SGMPNet_G,
         dict(in_dim=gene_dim, hidden_dim=HIDDEN_DIM, n_classes=graph.n_classes, num_heads=NUM_HEADS, dropout=DROPOUT),
         "./samnet/results/MERFISH_Lung/sgmp_5fold_best_fold{fold_i}.pth"),
    ]

    # ========= inference over folds =========
    for fold_i, split_info in enumerate(fold_splits):
        print(f"\n==== Inference Fold {fold_i} ====")
        # overwrite the masks with this fold's masks (exactly as during training)
        graph.train_mask = split_info["train_mask"]
        graph.val_mask = split_info["val_mask"]
        graph.test_mask = split_info["test_mask"]
        graph.train_idx = split_info["train_idx"]
        graph.val_idx = split_info["val_idx"]
        graph.test_idx = split_info["test_idx"]

        pred_dict = {}
        y_true_fold = None
        local_ids_fold = None

        for m_name, m_cls, m_kwargs, pth_template in model_info:
            pth_path = Path(pth_template.format(fold_i=fold_i))
            assert pth_path.exists(), f"fold {fold_i} checkpoint not found: {pth_path.resolve()}"
            print(f"  load {m_name} : {pth_path.name}")
            local_idx, yt, yp = load_model_infer(m_cls, pth_path, graph, m_kwargs, device)
            pred_dict[m_name] = yp
            if y_true_fold is None:
                y_true_fold = yt
                local_ids_fold = local_idx
            else:
                # sanity check: every model must see identical y_true and cell indices in this fold
                assert np.array_equal(yt, y_true_fold), f"fold{fold_i} {m_name}: ground-truth labels are misaligned!"

        # assemble the CSV; cell_id is the local cell index
        df_out = pd.DataFrame({"cell_id": local_ids_fold, "y_true": y_true_fold})
        for m_name in pred_dict.keys():
            df_out[m_name] = pred_dict[m_name]
        csv_save = pred_out_root / f"fold{fold_i}_samnet_pred.csv"
        df_out.to_csv(csv_save, index=False)
        print(f"  save fold{fold_i} pred csv → {csv_save.resolve()}")

    print("\nAll folds done - prediction CSVs written; you can now run run_5fold_stat.py")

if __name__ == "__main__":
    main()
