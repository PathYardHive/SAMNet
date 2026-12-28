"""Transfer the cross-section transfer models from B1 section 2 to the independent B4 section."""

import argparse
import json
from pathlib import Path
import sys

import dgl
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import torch

from prepare_inputs import ANALYSIS, LINEAGES, digest, read_slice


sys.path.insert(0, str(ANALYSIS / "breast_cross_section_transfer"))
import run_transfer as cross_section


MODELS = ("Baseline", "SAMNet")
FIVE_LINEAGES = tuple(label for label in LINEAGES if label != "B_lineage")
BOOTSTRAPS = 2_000


def read_frozen_labels(output, name, slice_data):
    labels = pd.read_csv(output / f"{name}_reference_audit.csv.gz",
                         dtype={"cell_id": str}).set_index("cell_id", verify_integrity=True)
    if not labels.index.equals(slice_data.ids):
        raise ValueError(f"Reference cell IDs or order differ for {name}")
    if not labels.reference_lineage.isin(LINEAGES).all():
        raise ValueError(f"Unknown reference lineage in {name}")
    return labels


def input_dataset(raw, name, output):
    specimen = read_slice(raw, name)
    audit = json.loads((output / "input_audit.json").read_text(encoding="utf-8"))
    expected = audit["inputs"][name]
    for key in ("counts_sha256", "coordinates_sha256"):
        if specimen.audit[key] != expected[key]:
            raise ValueError(f"Input hash differs for {name}: {key}")
    return specimen


def prepare_fit(args):
    source = input_dataset(args.raw, "B1_2", args.output)
    labels = read_frozen_labels(args.output, "B1_2", source)
    included = np.flatnonzero(labels.reference_valid.to_numpy())
    xy = source.coords[included]
    blocks = cross_section.spatial_blocks(xy)
    occupied = np.random.default_rng(cross_section.config.SEED).permutation(np.unique(blocks))
    validation_blocks = occupied[:max(1, round(len(occupied) * 0.15))]
    validation = np.isin(blocks, validation_blocks)
    train_idx, val_idx = np.flatnonzero(~validation), np.flatnonzero(validation)
    y = pd.Categorical(labels.reference_lineage.iloc[included], categories=LINEAGES).codes.copy()
    if any(len(np.unique(y[idx])) != len(LINEAGES) for idx in (train_idx, val_idx)):
        raise ValueError("The fixed B1 split does not contain all six lineages in both partitions")
    panel = pd.read_csv(args.output / "gene_alignment.csv", index_col="gene_id")
    common = panel.index[panel.detected_in_both]
    if len(common) != 280:
        raise ValueError("The verified panel should contain 280 common expressed genes")
    features = cross_section.expression(source, common, included)
    centre = features[train_idx].mean(axis=0)
    scale = features[train_idx].std(axis=0) + 1e-8
    scale[scale <= 1e-8] = 1.0
    features -= centre
    features /= scale
    np.savez(args.output / "B1_2_scaler.npz", gene_id=common.to_numpy(dtype=str), mean=centre, scale=scale)
    pd.DataFrame({
        "cell_id": source.ids[included], "block": blocks,
        "split": np.where(validation, "validation", "training"),
    }).to_csv(args.output / "B1_2_spatial_split.csv.gz", index=False,
              compression={"method": "gzip", "mtime": 0})
    return xy, torch.from_numpy(features), torch.from_numpy(y).long(), train_idx, val_idx, validation_blocks


def fit(args):
    xy, features, labels, train_idx, val_idx, validation_blocks = prepare_fit(args)
    names = MODELS if args.model == "both" else (args.model,)
    for name in names:
        graph = cross_section.build_graph(xy) if name == "SAMNet" else None
        print(f"{name}: {len(train_idx):,} source training and {len(val_idx):,} source validation cells", flush=True)
        _, summary = cross_section.train_model(name, features, graph, labels, train_idx, val_idx,
                                     args, args.output, classes=LINEAGES, source_name="b1_2")
        summary.update({
            "seed": cross_section.config.SEED, "torch": str(torch.__version__), "dgl": dgl.__version__,
            "training_cells": len(train_idx), "validation_cells": len(val_idx),
            "validation_blocks": sorted(validation_blocks.tolist()),
            "input_genes": features.shape[1], "classes": LINEAGES,
            "max_epochs": args.epochs, "patience": args.patience, "receiver_batch_size": args.batch_size,
            "source_reference_sha256": digest(args.output / "B1_2_reference_audit.csv.gz"),
            "source_scaler_sha256": digest(args.output / "B1_2_scaler.npz"),
            "checkpoint_sha256": digest(args.output / f"{name}_b1_2.pt"),
        })
        cross_section.write_json(args.output / f"{name}_fit_summary.json", summary)


def freeze(args):
    target = input_dataset(args.raw, "B4", args.output)
    scaler_path = args.output / "B1_2_scaler.npz"
    with np.load(scaler_path) as scaler:
        expression = cross_section.expression(target, pd.Index(scaler["gene_id"]))
        expression -= scaler["mean"]
        expression /= scaler["scale"]
    features = torch.from_numpy(expression)
    predictions = pd.DataFrame({"cell_id": target.ids})
    for name, model_type in zip(MODELS, (cross_section.BaselineNet, cross_section.SAMNet)):
        summary = json.loads((args.output / f"{name}_fit_summary.json").read_text(encoding="utf-8"))
        checkpoint = args.output / f"{name}_b1_2.pt"
        if summary["source_scaler_sha256"] != digest(scaler_path) or summary["checkpoint_sha256"] != digest(checkpoint):
            raise ValueError(f"Scaler or checkpoint differs from the completed {name} fit")
        model = model_type(features.shape[1], cross_section.config.HIDDEN_DIM, len(LINEAGES), dropout=cross_section.config.DROPOUT)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.eval()
        graph = cross_section.build_graph(target.coords) if name == "SAMNet" else None
        batches = cross_section.make_batches(np.arange(len(target.ids)), features, graph, args.batch_size)
        with torch.no_grad():
            logits = torch.cat([model(batch)["logits"][select] for batch, select, _ in batches])
        if logits.shape != (len(target.ids), len(LINEAGES)) or not torch.isfinite(logits).all():
            raise ValueError(f"Invalid target logits for {name}")
        predictions[name] = np.asarray(LINEAGES)[logits.argmax(dim=1).numpy()]
    path = args.output / "B4_frozen_predictions.csv.gz"
    predictions.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    cross_section.write_json(args.output / "prediction_manifest.json", {
        "target_accession": "GSM9509165", "target_cells": len(predictions),
        "target_count_matrix_sha256": target.audit["counts_sha256"],
        "source_scaler_sha256": digest(scaler_path),
        "frozen_predictions_sha256": digest(path),
        "target_labels_used_in_fit_or_inference": False,
    })
    print(f"Frozen paired predictions for {len(predictions):,} B4 cells", flush=True)


def pair_rows(frame, mask, vocabulary, analysis, stratum):
    cell = frame.loc[mask & frame.reference_lineage.isin(vocabulary)]
    if cell.empty:
        raise ValueError(f"No eligible cells in {analysis}/{stratum}")
    row = cross_section.pair_metrics(cell.reference_lineage.to_numpy(), cell.Baseline.to_numpy(),
                           cell.SAMNet.to_numpy(), cell.block.to_numpy(), vocabulary)
    per_class = []
    for name in MODELS:
        precision, recall, f1, support = precision_recall_fscore_support(
            cell.reference_lineage, cell[name], labels=list(vocabulary), zero_division=0)
        for i, label in enumerate(vocabulary):
            per_class.append({
                "analysis": analysis, "stratum": stratum, "model": name, "lineage": label,
                "n": support[i], "precision": precision[i], "recall": recall[i], "f1": f1[i],
            })
    return {"analysis": analysis, "stratum": stratum, **row}, per_class


def paired_stratum_contrast(frame, vocabulary, name):
    accepted = frame.loc[frame.reference_valid & frame.reference_lineage.isin(vocabulary)].copy()
    blocks = np.sort(accepted.block.unique())
    labels = [*vocabulary, "Outside"]
    grouped = []
    for mask in (accepted.boundary_5of8, ~accepted.boundary_5of8):
        cells = accepted.loc[mask]
        per_block = []
        for index in blocks:
            block = cells.loc[cells.block.eq(index)]
            per_block.append([
                confusion_matrix(block.reference_lineage, block[model].where(block[model].isin(vocabulary), "Outside"),
                                 labels=labels) for model in MODELS
            ])
        grouped.append(np.asarray(per_block))
    grouped = np.stack(grouped, axis=1)
    n = len(blocks)
    rng = np.random.default_rng(cross_section.config.SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS)
    sampled = np.einsum("sb,bhmij->shmij", weights, grouped)

    def contrast(matrix):
        values = cross_section.metric_values(matrix, len(vocabulary))
        effect = values[..., :, 1, :] - values[..., :, 0, :]
        return 100 * (effect[..., 0, :] - effect[..., 1, :])

    point = contrast(grouped.sum(axis=0))
    draws = contrast(sampled)
    result = []
    for i, name_metric in enumerate(("acc", "macro_f1", "weighted_f1")):
        finite = draws[:, i][np.isfinite(draws[:, i])]
        ci = np.percentile(finite, (2.5, 97.5))
        result.append({"analysis": name, "metric": name_metric, "delta_boundary_minus_nonboundary_pp": point[i],
                       "ci_low_pp": ci[0], "ci_high_pp": ci[1], "occupied_blocks": n,
                       "finite_resamples": len(finite)})
    return result


def score(args):
    target = input_dataset(args.raw, "B4", args.output)
    scoring = read_frozen_labels(args.output, "B4", target)
    path = args.output / "B4_frozen_predictions.csv.gz"
    manifest = json.loads((args.output / "prediction_manifest.json").read_text(encoding="utf-8"))
    if digest(path) != manifest["frozen_predictions_sha256"]:
        raise ValueError("B4 predictions differ from the freeze manifest")
    predictions = pd.read_csv(path, dtype={"cell_id": str}).set_index("cell_id", verify_integrity=True)
    if not scoring.index.equals(predictions.index):
        raise ValueError("Frozen prediction and scoring IDs disagree")
    scoring = scoring.join(predictions, validate="one_to_one")
    scoring["block"] = cross_section.spatial_blocks(target.coords)
    valid = scoring.reference_valid
    edge = scoring.boundary_5of8
    selections = (
        ("overall", valid), ("non_boundary", valid & ~edge), ("boundary", edge),
        ("boundary_complete_neighbours", scoring.complete_neighbour_boundary_5of8),
        ("boundary_strict_centre", edge & scoring.reference_valid_strict),
    )
    results, classes, contrasts = [], [], []
    for analysis, vocabulary in (("six_lineages_primary", LINEAGES),
                                 ("five_lineages_excluding_rare_B", FIVE_LINEAGES)):
        for stratum, mask in selections:
            row, per_class = pair_rows(scoring, mask, vocabulary, analysis, stratum)
            results.append(row)
            classes.extend(per_class)
        contrasts.extend(paired_stratum_contrast(scoring, vocabulary, analysis))
    pd.DataFrame(results).to_csv(args.output / "B4_paired_metrics.csv", index=False)
    pd.DataFrame(classes).to_csv(args.output / "B4_per_lineage_metrics.csv", index=False)
    pd.DataFrame(contrasts).to_csv(args.output / "B4_boundary_contrast.csv", index=False)
    print(pd.DataFrame(results)[["analysis", "stratum", "n", "acc_delta_pp", "macro_f1_delta_pp",
                                  "macro_f1_delta_ci_low_pp", "macro_f1_delta_ci_high_pp"]].to_string(index=False))
    print(pd.DataFrame(contrasts).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "output/independent_breast")
    parser.add_argument("--stage", choices=("fit", "freeze", "score", "all"), default="all")
    parser.add_argument("--model", choices=("both", *MODELS), default="both")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.epochs <= 0 or args.patience <= 0 or args.batch_size <= 0 or args.threads <= 0:
        parser.error("Training parameters must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(cross_section.config.SEED)
    np.random.seed(cross_section.config.SEED)
    dgl.seed(cross_section.config.SEED)
    steps = {"fit": fit, "freeze": freeze, "score": score}
    for operation in steps.values() if args.stage == "all" else (steps[args.stage],):
        operation(args)


if __name__ == "__main__":
    main()

