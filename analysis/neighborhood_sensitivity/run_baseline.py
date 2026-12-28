"""Fit each dataset's expression-only Baseline once on the Table S11 folds."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import sys
from time import perf_counter
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATASETS = {
    "Skin": ("Xenium_Prime_Human_Skin_FFPE_outs", "skin", (4, 8, 12, 16, 24)),
    "Breast_Rep1": ("Xenium_FFPE_Human_Breast_Cancer_Rep1/outs", "breast", (4, 8, 12, 16)),
}
AUDIT = ROOT / "results/predictions"


def digest(path):
    sha256 = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def checked_folds(dataset, folds, anchor_root, name):
    checked = []
    cell_ids = np.asarray(dataset.cell_ids)
    labels = dataset.labels.numpy()
    for fold, masks in enumerate(folds):
        anchor = anchor_root / name / f"fixed_3way_split_fold{fold}.npz"
        record = {"fold": fold, "anchor_sha256": digest(anchor)}
        with np.load(anchor) as saved:
            for part in ("train", "val", "test"):
                indices = masks[f"{part}_idx"].numpy()
                np.testing.assert_array_equal(indices, np.sort(saved[f"{part}_ids"]), err_msg=f"{name}/{fold}/{part}")
                record[f"n_{part}"] = len(indices)
        pred = pd.read_csv(AUDIT / name / f"fold{fold}.csv.gz", dtype={"cell_id": str})
        test = masks["test_idx"].numpy()
        np.testing.assert_array_equal(test, pred.row_id.to_numpy())
        np.testing.assert_array_equal(cell_ids[test], pred.cell_id.to_numpy())
        np.testing.assert_array_equal(labels[test], pred.y_true.to_numpy())
        checked.append(record)
    return checked


def train(args):
    dataset_dir, annotation, ks = DATASETS[args.dataset]
    raw = (args.archive / "data" / dataset_dir).resolve()
    root_splits = (ROOT / "results/splits").resolve()
    labels = ROOT / "data" / "annotations" / f"{annotation}_cell_type_annotation_high_confidence.csv.gz"
    output = args.output.resolve() / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    # Keep config's default scratch directories within the job output.
    os.chdir(output)
    os.environ.update({
        "SCST_DATA_DIR": str(raw), "SCST_ANNO": str(labels), "SCST_TAG": args.dataset,
        "SCST_EXP_MODE": "baseline", "CUDA_VISIBLE_DEVICES": "",
    })
    sys.path.insert(0, str(ROOT / "samnet"))
    import config
    from ablations.Baseline import BaselineNet
    from engine.trainer import Trainer
    from graph import spatial_block_kfold_masks
    from preprocess import XeniumPreprocessor

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if config.DEVICE.type != "cpu":
        raise ValueError("CPU execution was requested")
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    print(f"{args.dataset}: CPU, {torch.get_num_threads()} threads", flush=True)
    data = XeniumPreprocessor().load_data(compute_pca=False)
    expression = torch.as_tensor(data.expr_norm, dtype=torch.float32)
    with h5py.File(config.EXPR_PATH, "r") as matrix:
        matrix_ids = pd.Index(matrix["matrix/barcodes"].asstr()[:])
    np.testing.assert_array_equal(matrix_ids[matrix_ids.isin(data.cell_ids)], data.cell_ids)
    folds = spatial_block_kfold_masks(data.coords_norm.astype(np.float32), n_folds=5,
                                     grid_n=config.SPLIT_GRID_N, seed=config.SEED, grid_offset=(0., 0.))
    records = checked_folds(data, folds, root_splits, args.dataset)
    print(f"Verified all training/validation/test masks and cell IDs for {args.dataset}, shape {tuple(expression.shape)}", flush=True)
    if args.pilot:
        folds = folds[:1]
    finished = []
    for i, masks in enumerate(folds):
        graph = SimpleNamespace(
            g1=torch.empty(0), node_feature=expression, labels=data.labels, n_classes=data.n_classes,
            train_mask=masks["train_mask"], val_mask=masks["val_mask"], test_mask=masks["test_mask"],
        )
        model = BaselineNet(expression.shape[1], config.HIDDEN_DIM, data.n_classes, config.DROPOUT)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
        checkpoint = output / f"checkpoint_baseline_fold{i}.pth"
        trainer = Trainer(model, graph, optimizer, torch.device("cpu"), str(checkpoint))
        print(f"{args.dataset} fold {i}: train {records[i]['n_train']:,}, validation {records[i]['n_val']:,}, "
              f"test {records[i]['n_test']:,}", flush=True)
        if args.pilot:
            times = []
            for _ in range(3):
                start = perf_counter()
                loss, _ = trainer.train_epoch()
                validated = trainer.validate_val()
                if not np.isfinite(loss) or not np.isfinite(validated["macro_f1"]):
                    raise ValueError("Non-finite CPU pilot outputs")
                times.append(perf_counter() - start)
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
            print(f"CPU pilot passed, seconds per epoch {times}, peak RSS {peak:.2f} GiB", flush=True)
            return
        trainer.fit()
        result = {"fold": i, **trainer.final_test_metrics}
        finished.append(result)
        pd.DataFrame(finished).to_csv(output / "fold_metrics_baseline.csv", index=False)
        with torch.no_grad():
            test_idx = masks["test_idx"]
            truth = data.labels[test_idx]
            pred = model(graph)["logits"][test_idx].argmax(dim=1)
        pd.DataFrame({
            "row_id": test_idx.numpy(), "cell_id": np.asarray(data.cell_ids)[test_idx.numpy()],
            "y_true": truth.numpy(), "y_pred": pred.numpy(),
        }).to_csv(output / f"fold{i}_heldout_predictions.csv.gz", index=False)
        records[i].update({"best_epoch_0_indexed": trainer.best_epoch, "checkpoint_sha256": digest(checkpoint)})
    audit = {
        "dataset": args.dataset, "device": str(config.DEVICE), "torch": str(torch.__version__),
        "seed": config.SEED, "spatial_grid_size": config.SPLIT_GRID_N, "grid_offset": [0., 0.],
        "threads": args.threads, "cells": len(data.cell_ids), "genes": expression.shape[1],
        "epochs_requested": config.EPOCHS, "patience": config.PATIENCE, "eligible_k": ks,
        "annot_sha256": digest(labels), "counts_sha256": digest(Path(config.EXPR_PATH)),
        "cells_sha256": digest(Path(config.CELLS_PATH)), "folds": records,
    }
    (output / "run_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"Completed all five CPU folds for {args.dataset}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--archive", type=Path, default=ROOT, help="Directory containing the data/ folder")
    parser.add_argument("--output", type=Path, default=ROOT/"output/k_baseline")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

