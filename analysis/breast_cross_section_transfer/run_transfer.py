"""Train on Breast Rep1, freeze predictions on Sample2, then evaluate them."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import dgl
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neighbors import NearestNeighbors
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "samnet"))
import config
from ablations.Baseline import BaselineNet
from models.SAMNet import SAMNet

SOURCE = "Xenium_FFPE_Human_Breast_Cancer_Rep1/outs"
TARGET = "Xenium_V1_FFPE_Preview_Human_Breast_Cancer_Sample_2_outs"
SOURCE_ANNOTATION = ROOT / "data/annotations/breast_cell_type_annotation_high_confidence.csv.gz"
TARGET_ANNOTATION = ROOT / "data/annotations/breast2_cell_type_annotation_high_confidence.csv.gz"
SOURCE_CLASSES = (
    "B_Cell", "Basal_Secretory", "Basal_Tumor", "CAF", "CD4_T", "CD8_NK",
    "Endothelial", "Luminal_Proliferating", "Luminal_Tumor", "Macrophage",
    "Mast_Cell", "Pericyte", "Plasma_Cell", "Treg",
)
SHARED_FINE = (
    "B_Cell", "Basal_Tumor", "CAF", "CD4_T", "CD8_NK", "Endothelial",
    "Luminal_Tumor", "Macrophage", "Mast_Cell", "Plasma_Cell",
)
SHARED_LINEAGES = (
    "B_lineage", "Endothelial", "Epithelial", "Fibroblast", "Mast", "Myeloid", "T_NK",
)
SOURCE_LINEAGE = {
    **dict.fromkeys(["Basal_Secretory", "Basal_Tumor", "Luminal_Proliferating", "Luminal_Tumor"], "Epithelial"),
    **dict.fromkeys(["B_Cell", "Plasma_Cell"], "B_lineage"),
    **dict.fromkeys(["CD4_T", "CD8_NK", "Treg"], "T_NK"),
    "CAF": "Fibroblast", "Endothelial": "Endothelial", "Macrophage": "Myeloid",
    "Mast_Cell": "Mast", "Pericyte": "Perivascular",
}
TARGET_LINEAGE = {
    **{label: SOURCE_LINEAGE[label] for label in SHARED_FINE},
    "Dendritic_Cell": "Myeloid", "Adipocyte": "Adipocyte",
}
TARGET_COMPARTMENT = {
    **dict.fromkeys(["Luminal_Tumor", "Basal_Tumor"], "Tumor"),
    **dict.fromkeys(["CAF", "Endothelial"], "Stroma"),
    **dict.fromkeys(["Macrophage", "CD4_T", "CD8_NK", "B_Cell", "Plasma_Cell",
                     "Mast_Cell", "Dendritic_Cell"], "Immune"),
    "Adipocyte": "Adipose",
}
MODELS = ("Baseline", "SAMNet")


def write_json(path, payload):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def read_slice(folder):
    matrix_path = folder / "cell_feature_matrix.h5"
    coordinate_path = folder / "cells.csv.gz"
    with h5py.File(matrix_path, "r") as handle:
        matrix = handle["matrix"]
        ids = pd.Index(matrix["barcodes"].asstr()[:], name="cell_id")
        feature_table = pd.DataFrame({
            "gene_id": matrix["features/id"].asstr()[:],
            "symbol": matrix["features/name"].asstr()[:],
            "feature_type": matrix["features/feature_type"].asstr()[:],
        })
        counts = csr_matrix(
            (matrix["data"][:], matrix["indices"][:], matrix["indptr"][:]),
            shape=tuple(matrix["shape"][:][::-1]),
        )
    coords = pd.read_csv(coordinate_path, usecols=["cell_id", "x_centroid", "y_centroid"],
                         dtype={"cell_id": str}).set_index("cell_id")
    if not ids.is_unique or not coords.index.is_unique or set(ids) != set(coords.index):
        raise ValueError(f"Count and coordinate cell IDs disagree in {folder}")
    if not np.isfinite(coords.to_numpy()).all() or (counts.data < 0).any():
        raise ValueError(f"Invalid input values in {folder}")
    files = {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
             for file in (matrix_path, coordinate_path)}
    genes = feature_table.loc[feature_table.feature_type.eq("Gene Expression")]
    genes = genes.reset_index(names="feature_index").set_index("gene_id", verify_integrity=True)
    if not genes.index.str.fullmatch(r"ENSG\d+(\.\d+)?").all():
        raise ValueError(f"Unexpected gene IDs in {folder}")
    return SimpleNamespace(ids=ids, coords=coords.loc[ids].to_numpy(), counts=counts, genes=genes, files=files)


def read_labels(path, ids, expected):
    labels = pd.read_csv(path, usecols=["cell_id", "cell_type"], dtype=str)
    labels = labels.set_index("cell_id", verify_integrity=True)["cell_type"]
    if set(labels.unique()) != set(expected) or (ids.get_indexer(labels.index) < 0).any():
        raise ValueError(f"Labels or cell IDs disagree with the predefined protocol: {path}")
    positions = np.flatnonzero(ids.isin(labels.index))
    return positions, labels.loc[ids[positions]].to_numpy()


def align_genes(source, target, output):
    panel = source.genes[["symbol"]].rename(columns={"symbol": "rep1_symbol"}).join(
        target.genes[["symbol"]].rename(columns={"symbol": "sample2_symbol"}), how="outer",
    ).sort_index()
    panel["present_in_both"] = panel.notna().all(axis=1)
    common = panel.index[panel.present_in_both]
    if not len(common):
        raise ValueError("No shared gene IDs")
    nonzero_source = source.counts[:, source.genes.loc[common, "feature_index"]].getnnz(axis=0)
    nonzero_target = target.counts[:, target.genes.loc[common, "feature_index"]].getnnz(axis=0)
    panel["rep1_detected_cells"] = pd.Series(nonzero_source, index=common, dtype="Int64")
    panel["sample2_detected_cells"] = pd.Series(nonzero_target, index=common, dtype="Int64")
    panel.to_csv(output / "gene_alignment.csv")
    counts = {
        "rep1_genes": len(source.genes), "sample2_genes": len(target.genes), "shared_gene_ids": len(common),
        "shared_gene_ids_with_equal_symbol": int((panel.rep1_symbol == panel.sample2_symbol).sum()),
        "shared_gene_ids_detected_in_both": int(((nonzero_source > 0) & (nonzero_target > 0)).sum()),
    }
    return common, counts


def spatial_blocks(coords):
    relative = (coords - coords.min(axis=0)) / np.ptp(coords, axis=0)
    blocks = np.minimum((relative * config.SPLIT_GRID_N).astype(int), config.SPLIT_GRID_N - 1)
    return blocks[:, 0] * config.SPLIT_GRID_N + blocks[:, 1]


def expression(data, gene_ids, rows=slice(None)):
    features = data.genes.loc[gene_ids, "feature_index"].to_numpy()
    values = data.counts[rows][:, features].toarray().astype(np.float32)
    return np.log1p(values, out=values)


def build_graph(coords):
    normalized = (coords - coords.mean(axis=0)) / (coords.std(axis=0) + 1e-8)
    # Keep the release implementation's orientation and explicit self-loop.
    near = NearestNeighbors(n_neighbors=config.K_NEIGHBOR).fit(normalized).kneighbors(
        normalized, return_distance=False,
    )
    src = np.repeat(np.arange(len(coords)), config.K_NEIGHBOR)
    graph = dgl.add_self_loop(dgl.graph((src, near.ravel()), num_nodes=len(coords)))
    src, dst = graph.edges()
    xy = torch.as_tensor(normalized, dtype=torch.float32)
    displacement = xy[dst] - xy[src]
    graph.edata["geo"] = torch.cat([displacement, displacement.norm(dim=1, keepdim=True)], dim=1)
    return graph


def make_batches(indices, features, graph, batch_size):
    batches = []
    for ids in torch.as_tensor(indices).split(batch_size):
        if graph is None:
            batch = SimpleNamespace(node_feature=features[ids])
            select = slice(None)
        else:
            local = dgl.in_subgraph(graph, ids, relabel_nodes=True)
            nodes = local.ndata[dgl.NID]
            select = torch.full((graph.num_nodes(),), -1, dtype=torch.long)
            select[nodes] = torch.arange(len(nodes))
            select = select[ids]
            if (select < 0).any():
                raise ValueError("A requested receiver is missing from the subgraph")
            batch = SimpleNamespace(g1=local, node_feature=features[nodes])
        batches.append((batch, select, ids))
    return batches


def check_batched_forward(model, features, graph, batch_size):
    # An induced subgraph is a small exact oracle for raw DGL model logits.
    reference = dgl.node_subgraph(graph, torch.arange(1200))
    nodes = reference.ndata[dgl.NID]
    selected = np.arange(1200, dtype=np.int64)
    model.eval()
    with torch.no_grad():
        expected = model(SimpleNamespace(g1=reference, node_feature=features[nodes]))["logits"]
        batches = make_batches(selected, features[nodes], reference, min(batch_size, 347))
        result = torch.cat([model(batch)["logits"][select] for batch, select, _ in batches])
    torch.testing.assert_close(expected, result, atol=3e-6, rtol=1e-5)
    print(f"Verified batched SAMNet logits, max abs error {(result - expected).abs().max().item():.3g}", flush=True)


def train_model(name, features, graph, labels, train_idx, val_idx, args, output, *,
                classes=SOURCE_CLASSES, source_name="rep1"):
    model_type = BaselineNet if name == "Baseline" else SAMNet
    torch.manual_seed(config.SEED)
    model = model_type(features.shape[1], config.HIDDEN_DIM, len(classes), dropout=config.DROPOUT)
    if name == "SAMNet":
        check_batched_forward(model, features, graph, args.batch_size)
    batches = make_batches(train_idx, features, graph, args.batch_size)
    val_batches = make_batches(val_idx, features, graph, args.batch_size)
    label_counts = torch.bincount(labels[train_idx], minlength=len(classes))
    weights = len(train_idx) / (len(classes) * label_counts.float())
    denominator = weights[labels[train_idx]].sum()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=config.ETA_MIN)
    labels_val = labels[val_idx].numpy()
    history = []
    best_score = -1.0
    best_epoch = 0
    checkpoint = output / f"{name}_{source_name}.pt"
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for batch, select, ids in batches:
            logits = model(batch)["logits"][select]
            loss = F.cross_entropy(logits, labels[ids], weight=weights, reduction="sum") / denominator
            loss.backward()
            loss_value += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            predicted = torch.cat([model(batch)["logits"][select].argmax(1)
                                   for batch, select, _ in val_batches]).numpy()
        score = f1_score(labels_val, predicted, labels=np.unique(labels_val), average="macro", zero_division=0)
        if score > best_score:
            best_epoch, best_score = epoch, score
            torch.save(model.state_dict(), checkpoint)
        history.append({
            "epoch": epoch, "train_loss": loss_value, f"{source_name}_val_macro_f1": score,
            f"{source_name}_val_acc": np.mean(labels_val == predicted), "best_epoch_so_far": best_epoch,
            "seconds": perf_counter() - started,
        })
        pd.DataFrame(history).to_csv(output / f"{name}_training.csv", index=False)
        print(f"{name} {epoch:03d}/{args.epochs} loss={loss_value:.5f} "
              f"{source_name.capitalize()} val mF1={score:.5f} best={best_epoch} time={history[-1]['seconds']:.2f}s", flush=True)
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    return model, {"best_epoch": best_epoch, "last_epoch": epoch, f"{source_name}_validation_macro_f1": best_score}


def freeze_predictions(source, target, common, args, output):
    rows, source_labels = read_labels(SOURCE_ANNOTATION, source.ids, SOURCE_CLASSES)
    source_xy = source.coords[rows]
    blocks = spatial_blocks(source_xy)
    occupied = np.random.default_rng(config.SEED).permutation(np.unique(blocks))
    is_validation = np.isin(blocks, occupied[:max(1, round(len(occupied) * 0.15))])
    train_idx, val_idx = np.flatnonzero(~is_validation), np.flatnonzero(is_validation)
    labels = torch.as_tensor(pd.Categorical(source_labels, categories=SOURCE_CLASSES).codes.copy()).long()
    if torch.unique(labels[train_idx]).numel() != len(SOURCE_CLASSES) or not len(val_idx):
        raise ValueError("The fixed source split does not cover the training label space")
    pd.DataFrame({"cell_id": source.ids[rows], "split": np.where(is_validation, "validation", "training"),
                  "block": blocks}).to_csv(output / "rep1_spatial_split.csv.gz", index=False)
    raw_train = expression(source, common, rows)
    mean = raw_train[train_idx].mean(axis=0)
    scale = raw_train[train_idx].std(axis=0) + 1e-8
    # A gene constant in Rep1 training cannot be scaled using target information.
    scale[scale <= 1e-8] = 1.0
    train_features = torch.from_numpy((raw_train - mean) / scale)
    np.savez(output / "rep1_scaler.npz", gene_id=common.to_numpy(dtype=str), mean=mean, scale=scale)
    models = {}
    training = {}
    for name in MODELS:
        graph = build_graph(source_xy) if name == "SAMNet" else None
        models[name], training[name] = train_model(
            name, train_features, graph, labels, train_idx, val_idx, args, output,
        )
    target_features = torch.from_numpy((expression(target, common) - mean) / scale)
    predictions = pd.DataFrame({"cell_id": target.ids})
    lineage_names = sorted(set(SOURCE_LINEAGE.values()))
    lineage_membership = torch.as_tensor([
        [SOURCE_LINEAGE[label] == lineage for lineage in lineage_names] for label in SOURCE_CLASSES
    ], dtype=torch.float32)
    all_rows = np.arange(len(target.ids))
    for name, model in models.items():
        graph = build_graph(target.coords) if name == "SAMNet" else None
        batches = make_batches(all_rows, target_features, graph, args.batch_size)
        with torch.no_grad():
            logits = torch.cat([model(batch)["logits"][select] for batch, select, _ in batches])
        if not torch.isfinite(logits).all():
            raise ValueError(f"Nonfinite target logits for {name}")
        predictions[name + "_fine"] = np.asarray(SOURCE_CLASSES)[logits.argmax(1).numpy()]
        lineage_probability = logits.softmax(1) @ lineage_membership
        predictions[name + "_lineage"] = np.asarray(lineage_names)[lineage_probability.argmax(1).numpy()]
    predictions.to_csv(output / "sample2_frozen_predictions.csv.gz", index=False)
    write_json(output / "training_summary.json", {
        "seed": config.SEED, "device": "CPU", "torch": torch.__version__, "dgl": dgl.__version__,
        "train_cells_rep1": len(train_idx), "validation_cells_rep1": len(val_idx),
        "rep1_validation_blocks": sorted(map(int, np.unique(blocks[val_idx]))),
        "target_inferred_cells": len(target.ids), "epochs_requested": args.epochs, "patience": args.patience,
        "receiver_batch_size": args.batch_size, "source_classes": SOURCE_CLASSES, "models": training,
    })
    return predictions


def metric_values(cm, label_count):
    true_count = cm.sum(axis=-1)[..., :label_count]
    predicted_count = cm.sum(axis=-2)[..., :label_count]
    correct = np.diagonal(cm, axis1=-2, axis2=-1)[..., :label_count]
    den = true_count + predicted_count
    f1 = np.divide(2 * correct, den, out=np.zeros_like(den, dtype=float), where=den != 0)
    total = true_count.sum(axis=-1)
    return np.stack([correct.sum(axis=-1) / total, f1.mean(axis=-1),
                     (f1 * true_count).sum(axis=-1) / total], axis=-1)


def pair_metrics(truth, b, s, blocks, classes):
    # Extra source-only predictions count as errors (pooled in one extra column).
    label_names = [*classes, "Outside_evaluation_vocabulary"]
    b = np.where(np.isin(b, classes), b, label_names[-1])
    s = np.where(np.isin(s, classes), s, label_names[-1])
    by_block = np.asarray([
        [confusion_matrix(truth[blocks == block], model[blocks == block], labels=label_names)
         for model in (b, s)] for block in np.unique(blocks)
    ])
    metrics = metric_values(by_block.sum(axis=0), len(classes))
    rng = np.random.default_rng(config.SEED)
    n_blocks = len(by_block)
    counts = rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=2000)
    boot = metric_values(np.einsum("sb,bmij->smij", counts, by_block), len(classes))
    limits = np.percentile(boot[:, 1] - boot[:, 0], [2.5, 97.5], axis=0)
    baseline_error = b != truth
    samnet_error = s != truth
    corrected = int(np.sum(baseline_error & ~samnet_error))
    introduced = int(np.sum(samnet_error & ~baseline_error))
    row = {
        "n": len(truth), "blocks": n_blocks, "baseline_errors": int(baseline_error.sum()),
        "corrected": corrected, "introduced_errors": introduced,
        "net_correction_pct": (100 * (corrected - introduced) / baseline_error.sum()
                               if baseline_error.any() else None),
    }
    for index, metric in enumerate(("acc", "macro_f1", "weighted_f1")):
        row.update({
            f"{metric}_baseline_pct": 100 * metrics[0, index], f"{metric}_samnet_pct": 100 * metrics[1, index],
            f"{metric}_delta_pp": 100 * (metrics[1, index] - metrics[0, index]),
            f"{metric}_delta_ci_low_pp": 100 * limits[0, index],
            f"{metric}_delta_ci_high_pp": 100 * limits[1, index],
        })
    return row


def evaluate(target, predictions, output):
    # The archived boundary definition uses eight raw-coordinate neighbours
    # among all annotation-retained Sample2 cells, including adipocytes.
    rows, fine = read_labels(TARGET_ANNOTATION, target.ids, TARGET_LINEAGE)
    coords = target.coords[rows].astype(np.float32)
    neighbors = NearestNeighbors(n_neighbors=9, algorithm="kd_tree").fit(coords)
    neighbors = neighbors.kneighbors(coords, return_distance=False)
    indices = np.arange(len(rows))[:, None]
    select = (neighbors != indices).cumsum(axis=1) <= 8
    neighbors = neighbors[select & (neighbors != indices)].reshape(-1, 8)
    compartment = pd.Series(fine).map(TARGET_COMPARTMENT).to_numpy()
    different = (compartment[neighbors] != compartment[:, None]).sum(axis=1)
    if (different >= 5).sum() != 23101:
        raise ValueError(f"Sample2 boundary failed to reproduce the archived 23,101 cells: {(different >= 5).sum()}")
    scored = predictions.set_index("cell_id").loc[target.ids[rows]].reset_index()
    scored["reference_fine"] = fine
    scored["reference_lineage"] = pd.Series(fine).map(TARGET_LINEAGE)
    scored["x_centroid"], scored["y_centroid"] = coords.T
    scored["n_different_compartment_neighbors"] = different
    scored["boundary_tau_0_625"] = different >= 5
    scored["target_block"] = spatial_blocks(coords)
    scored.to_csv(output / "sample2_scoring_cells.csv.gz", index=False)

    rows_metrics, rows_classes = [], []
    strata = {
        "overall": np.ones(len(scored), dtype=bool), "non_boundary": different < 5, "boundary": different >= 5,
        "internal_h0": different == 0, "weak_h1_to_h3": (different >= 1) & (different <= 3),
        "moderate_h4_to_h5": (different >= 4) & (different <= 5), "strong_h6_to_h8": different >= 6,
    }
    for layer, classes in (("lineage", SHARED_LINEAGES), ("fine", SHARED_FINE)):
        can_score = scored[f"reference_{layer}"].isin(classes).to_numpy()
        for name, mask in strata.items():
            selected = scored.loc[mask & can_score]
            truth = selected[f"reference_{layer}"].to_numpy()
            baseline, samnet = (selected[f"{model}_{layer}"].to_numpy() for model in MODELS)
            rows_metrics.append({
                "label_space": layer, "stratum": name, "annotated_n": int(mask.sum()),
                **pair_metrics(truth, baseline, samnet, selected.target_block.to_numpy(), classes),
            })
            for label, b, s in zip(
                classes, f1_score(truth, baseline, labels=classes, average=None, zero_division=0),
                f1_score(truth, samnet, labels=classes, average=None, zero_division=0),
            ):
                rows_classes.append({"label_space": layer, "stratum": name, "label": label,
                                     "reference_n": int(np.sum(truth == label)), "baseline_f1_pct": 100 * b,
                                     "samnet_f1_pct": 100 * s, "f1_delta_pp": 100 * (s - b)})
    pd.DataFrame(rows_metrics).to_csv(output / "paired_metrics.csv", index=False)
    pd.DataFrame(rows_classes).to_csv(output / "per_class_metrics.csv", index=False)
    scored.groupby(["reference_fine", "reference_lineage"]).size().rename("cells").to_csv(output / "sample2_label_counts.csv")
    print(pd.DataFrame(rows_metrics)[["label_space", "stratum", "n", "acc_delta_pp",
                                      "macro_f1_delta_pp", "weighted_f1_delta_pp"]].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--stage", choices=("audit", "train", "score", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    dgl.seed(config.SEED)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "score":
        evaluate(read_slice(args.data / TARGET),
                 pd.read_csv(output / "sample2_frozen_predictions.csv.gz", dtype={"cell_id": str}), output)
        return
    source, target = read_slice(args.data / SOURCE), read_slice(args.data / TARGET)
    common, gene_counts = align_genes(source, target, output)
    positions, labels = read_labels(SOURCE_ANNOTATION, source.ids, SOURCE_CLASSES)
    audit = {
        **gene_counts, "rep1_raw_cells": len(source.ids), "sample2_raw_cells": len(target.ids),
        "rep1_annotated_cells": len(positions), "rep1_label_counts": pd.Series(labels).value_counts().to_dict(),
        "declared_shared_fine_classes": SHARED_FINE, "declared_shared_lineages": SHARED_LINEAGES,
        "rep1_input_sha256": source.files, "sample2_input_sha256": target.files,
    }
    if args.stage == "audit":
        positions, labels = read_labels(TARGET_ANNOTATION, target.ids, TARGET_LINEAGE)
        audit.update({
            "sample2_annotated_cells": len(positions),
            "sample2_label_counts": pd.Series(labels).value_counts().to_dict(),
            "sample2_shared_fine_cells": int(np.isin(labels, SHARED_FINE).sum()),
            "sample2_shared_lineage_cells": int(pd.Series(labels).map(TARGET_LINEAGE).isin(SHARED_LINEAGES).sum()),
        })
        write_json(output / "input_audit.json", audit)
        print(json.dumps(audit, indent=2), flush=True)
        return
    write_json(output / "training_inputs.json", audit)
    print(json.dumps(audit, indent=2), flush=True)
    predictions = freeze_predictions(source, target, common, args, output)
    if args.stage == "all":
        evaluate(target, predictions, output)


if __name__ == "__main__":
    main()
