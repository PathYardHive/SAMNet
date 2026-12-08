import random
import numpy as np
import pandas as pd
from pathlib import Path
import torch
import dgl
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from config import *
from preprocess import XeniumPreprocessor
from preprocess import MERFISHPreprocessor
from graph import SpatialGraphBuilder
from engine.trainer import Trainer
from graph import spatial_block_kfold_masks
from ablations.Baseline import BaselineNet
from ablations.SGMPNet_Gate import SGMPNet_G
from graph import export_fold_3way_split
from ablations.GraphSAGE import GraphSAGE_Expr
from ablations.GAT import GAT_Expr
from ablations.GeometricBaselines import MoNet_Expr, GATv2_Expr
from models.SAMNet import SAMNet as SAMNetFullModel

def set_seed(seed=SEED):
    """
    Reproducibility
    """
    random.seed(seed)
    dgl.seed(seed)
    dgl.random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main(seed=SEED, grid_offset=(0.0, 0.0), tag="main"):
    print("SAMNet")
    print(f"Device : {DEVICE}")
    # Seed
    set_seed(seed)
    # Dataset
    print("\nLoading Dataset ...")
    dataset = XeniumPreprocessor().load_data()
    # dataset = MERFISHPreprocessor(TAR_PATH, SAMPLE_PATH, ANNO_FILE).load_data()

    # Graph
    print("\nBuilding Graph ...")
    graph = SpatialGraphBuilder(dataset).build()

    # ========== K-fold parameters (may also be moved into config) ==========
    N_FOLDS = 5
    fold_splits = spatial_block_kfold_masks(
        coords = graph.coords.cpu().numpy(),
        n_folds=N_FOLDS,
        grid_n=SPLIT_GRID_N,
        seed=seed,
        grid_offset=grid_offset
    )
    all_fold_metrics = []

    run_dir = Path(SAVE_PATH) / "robustness" / DATASET_TAG / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    for fold_i, split_info in enumerate(fold_splits):
        print(f"\n========== Fold {fold_i+1}/{N_FOLDS} ==========")
        # overwrite the masks (other graph fields stay untouched)
        graph.train_mask = split_info["train_mask"]
        graph.val_mask = split_info["val_mask"]
        graph.test_mask = split_info["test_mask"]
        graph.train_idx = split_info["train_idx"]
        graph.val_idx = split_info["val_idx"]
        graph.test_idx = split_info["test_idx"]
        print(f"Fold{fold_i+1}: train={len(graph.train_idx)}, val={len(graph.val_idx)}, test={len(graph.test_idx)}")

        gene_dim = dataset.expr_norm.shape[1]
        # re-initialise the model for every fold
        if EXP_MODE == "samnet":
            model = SAMNetFullModel(gene_dim, HIDDEN_DIM, graph.n_classes, NUM_HEADS, DROPOUT)
        elif EXP_MODE == "baseline":
            model = BaselineNet(gene_dim, HIDDEN_DIM, graph.n_classes, DROPOUT)
        elif EXP_MODE == "sgmp_G":
            model = SGMPNet_G(gene_dim, HIDDEN_DIM, graph.n_classes, NUM_HEADS, DROPOUT)
        elif EXP_MODE == "graphsage":
            model = GraphSAGE_Expr(gene_dim, HIDDEN_DIM, graph.n_classes, dropout=DROPOUT)
        elif EXP_MODE == "gat":
            model = GAT_Expr(gene_dim, HIDDEN_DIM, graph.n_classes, num_heads=NUM_HEADS, dropout=DROPOUT)
        elif EXP_MODE == "monet":
            model = MoNet_Expr(gene_dim, HIDDEN_DIM, graph.n_classes, NUM_HEADS, DROPOUT)
        elif EXP_MODE == "gatv2":
            model = GATv2_Expr(gene_dim, HIDDEN_DIM, graph.n_classes, NUM_HEADS, DROPOUT)
        else:
            raise ValueError(
                f"Unknown EXP_MODE: {EXP_MODE!r}, expected one of: samnet / baseline / sgmp_G / graphsage / gat / monet / gatv2"
            )
        print(f"Running EXP_MODE = {EXP_MODE}")
        print(f"Fold {fold_i+1} model built.")
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total Params:{total_params:,}, Trainable:{trainable_params:,}")

        npz_path = KFOLD_NPZ_OUT / f"fixed_3way_split_fold{fold_i}.npz"
        if tag == "main":
            export_fold_3way_split(
                train_idx=split_info["train_idx"],
                val_idx=split_info["val_idx"],
                test_idx=split_info["test_idx"],
                save_path=npz_path
            )
            print(f"save fold{fold_i} split npz → {npz_path}")

        optimizer = optim.AdamW(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
        scheduler = CosineAnnealingLR(optimizer,T_max=EPOCHS,eta_min=ETA_MIN)
        # save the best checkpoint of each fold under its own path so folds do not overwrite each other
        fold_save_path = str(run_dir / f"checkpoint_{EXP_MODE}_fold{fold_i}.pth")
        trainer = Trainer(
            model=model,
            graph=graph,
            optimizer=optimizer,
            scheduler=scheduler,
            class_weights=graph.class_weights,
            device=DEVICE,
            save_path=fold_save_path
        )
        trainer.fit()
        # collect this fold's test metrics
        tm = trainer.final_test_metrics
        all_fold_metrics.append(tm)
        print(f"Fold {fold_i+1} Test Metrics: Acc {tm['acc']:.4f}, mF1 {tm['macro_f1']:.4f}, wF1 {tm['weighted_f1']:.4f}")

    # ========= aggregate all K folds =========
    print("\n============= K-Fold Spatial-Block CV Final Summary =============")
    import numpy as np
    acc_list = [m["acc"] for m in all_fold_metrics]
    mf1_list = [m["macro_f1"] for m in all_fold_metrics]
    wf1_list = [m["weighted_f1"] for m in all_fold_metrics]
    print(f"Accuracy:      {np.mean(acc_list):.4f} ± {np.std(acc_list):.4f}")
    print(f"Macro-F1:      {np.mean(mf1_list):.4f} ± {np.std(mf1_list):.4f}")
    print(f"Weighted-F1:   {np.mean(wf1_list):.4f} ± {np.std(wf1_list):.4f}")
    print(f"Per-fold Acc: {[round(v,4) for v in acc_list]}")
    print(f"Per-fold Macro-F1: {[round(v,4) for v in mf1_list]}")

    # ===== save per-fold metric CSV, consumed by the robustness summary scripts =====
    import csv
    metrics_csv = run_dir / f"fold_metrics_{EXP_MODE}.csv"
    with open(metrics_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fold", "acc", "macro_f1", "weighted_f1"])
        for i, m in enumerate(all_fold_metrics):
            writer.writerow([i, m["acc"], m["macro_f1"], m["weighted_f1"]])
    print(f"Per-fold metrics saved → {metrics_csv}")


if __name__ == "__main__":
    import sys
    # usage: python main.py [seed] [offset_x,offset_y] [tag]
    # e.g.:  python samnet/main.py 42 0.25,0.25 off25
    _seed = int(sys.argv[1]) if len(sys.argv) > 1 else SEED
    _off = tuple(float(v) for v in sys.argv[2].split(",")) if len(sys.argv) > 2 else (0.0, 0.0)
    _tag = sys.argv[3] if len(sys.argv) > 3 else "main"
    main(seed=_seed, grid_offset=_off, tag=_tag)
