"""Score the Table 1 out-of-fold predictions under one external-boundary rule."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors


HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
EXTERNAL = ANALYSIS / "external_reference_inputs"
OTHER = EXTERNAL / "other8"
DIRECT = OTHER / "direct_reference"
AUDIT = ANALYSIS / "benchmark_provenance"
REP1 = "Breast_Rep1"
SAMPLE2 = "Breast_Sample2"
MODELS = ("Baseline", "SAMNet")
DATASETS = (REP1, SAMPLE2, "Lung", "Brain_Alzheimers", "Brain_Glioblastoma",
            "Kidney", "Pancreas", "Skin", "MERFISH_Lung")
METRICS = ("agreement", "macro_f1", "weighted_f1")
BOOTSTRAPS = 2000
SEED = 20261214
REFERENCE_METADATA = {
    REP1: ("Janesick et al., workbook R1 Fig 1–5 supervised", "matched scFFPE transfer published by original authors",
           "https://zenodo.org/records/10076046",
           "Same source specimen and target RNA. Published Stromal aligned with the working Fibroblast category."),
    SAMPLE2: ("Wu et al., GSE176078", "breast cancer scRNA, six external donors",
              "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078",
              "Broad lineages. Mast and adipocytes are outside this transfer vocabulary."),
    "Lung": ("Kim et al., GSE131907", "lung adenocarcinoma and non-tumor lung scRNA",
             "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE131907",
             "Epithelial labels combine tumor and non-tumor lineages."),
    "Brain_Alzheimers": ("Darmanis et al., GSE67835", "adult cortical scRNA, epilepsy surgery specimens",
                        "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE67835",
                        "Broad glial/neuronal programs and other lineages. Reference lacks AD-matched pathology."),
    "Brain_Glioblastoma": ("Darmanis et al., GSE67835", "adult cortical scRNA, epilepsy surgery specimens",
                          "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE67835",
                          "Broad glial/neuronal programs and other lineages. Reference lacks GBM malignant-state labels."),
    "Kidney": ("GSE159115, author-annotated normal subset", "non-malignant kidney scRNA",
               "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE159115",
               "Immune subtypes pooled. Reference lacks matched papillary renal cancer labels."),
    "Pancreas": ("Baron et al., GSE84133", "adult pancreas scRNA, four external donors",
                 "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133",
                 "Broad lineages and Schwann program. Reference lacks PDAC or cycling-state validation."),
    "Skin": ("Tirosh et al., GSE72056", "metastatic melanoma scRNA",
             "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72056",
             "Melanocytic program and represented lineages. Retained cells predominantly melanocytic; reference lacks keratinocytes."),
    "MERFISH_Lung": ("Kim et al., GSE131907", "lung adenocarcinoma and non-tumor lung scRNA transferred to MERFISH",
                     "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE131907",
                     "Broad lineages transferred across platforms. Coverage is low."),
}
PUBLISHED_SOURCE = (
    "Janesick et al., workbook Xenium Fig 6 unsupervised", "published clustering/marker annotations of the same Xenium section",
    "https://zenodo.org/records/10076046", "The annotations are from the same section. Their prior use by the annotator is unknown.",
)
SAMPLE2_LINEAGES = OTHER / "Breast_Sample2_published_scored_cells.csv.gz"
COMPARTMENTS = {
    **dict.fromkeys(["Myeloid", "T_NK", "B_lineage", "Mast", "Granulocyte", "Immune"], "Immune"),
    **dict.fromkeys(["Endothelial", "Mesenchymal", "Adipocyte"], "Stromal"),
    **dict.fromkeys(["Epithelial", "Keratinocyte"], "Epithelial"),
}


@dataclass
class Reference:
    name: str
    labels: pd.Series
    valid: np.ndarray
    classes: tuple
    different: np.ndarray
    complete: np.ndarray

    @property
    def boundary(self):
        return self.valid & (self.different >= 5)

    @property
    def complete_boundary(self):
        return self.complete & (self.different >= 5)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_predictions(dataset, reference, audit_metrics):
    folder = AUDIT.parents[1] / "results/predictions" / dataset
    frames = []
    hashes = {}
    for fold in range(5):
        path = folder / f"fold{fold}.csv.gz"
        frame = pd.read_csv(path, dtype={"cell_id": str}, usecols=["row_id","cell_id","y_true","Baseline","SAMNet"]).assign(main_fold=fold)
        hashes[path.name] = file_hash(path)
        for model in MODELS:
            row = audit_metrics.loc[(dataset, fold, model)]
            outcome, pred = frame.y_true, frame[model]
            observed = [len(frame), np.mean(outcome == pred), f1_score(outcome, pred, average="macro"),
                        f1_score(outcome, pred, average="weighted")]
            np.testing.assert_allclose(observed, row[["n", "acc", "macro_f1", "weighted_f1"]].to_numpy(float),
                                       atol=1e-12, rtol=0, err_msg=f"{dataset} {fold} {model} original scores")
        frames.append(frame)
    joined = pd.concat(frames, ignore_index=True).set_index("cell_id", verify_integrity=True)
    require(joined.row_id.is_unique and set(joined.row_id) == set(range(len(joined))),
            f"{dataset}: main predictions do not cover every original row exactly once")
    require(reference.cell_id.is_unique and set(joined.index) == set(reference.cell_id),
            f"{dataset}: reference and main cell ID sets differ")
    joined = joined.loc[reference.cell_id].reset_index()
    expected_truth = reference.true_label if dataset == REP1 else reference.y_true
    require(joined.y_true.equals(expected_truth) and joined.main_fold.equals(reference.fold.astype(int)),
            f"{dataset}: original labels or held-out folds differ")
    if dataset != REP1:
        require(joined.row_id.equals(reference.row_id), f"{dataset}: original input row IDs differ")
    return joined, hashes


def neighborhoods(xy, saved_path):
    with np.load(saved_path,allow_pickle=False) as packed:
        near = packed['neighbors'].astype(np.int64)
    total = len(xy)
    require(near.shape == (total, 8) and near.min() >= 0 and near.max() < total,
            f"Unexpected nearest-neighbor index dimensions/range: {saved_path.name}")
    require(not np.any(near == np.arange(total)[:, None]), f"Self neighbor in {saved_path.name}")
    require((np.diff(np.sort(near, axis=1)) > 0).all(), f"Duplicate neighbor in {saved_path.name}")
    # Validate the neighbor set against raw coordinates. Distance ties are valid.
    xy32 = xy.astype(np.float32)
    index = NearestNeighbors(n_neighbors=8, algorithm="kd_tree").fit(xy32)
    distances = index.kneighbors(return_distance=True)[0]
    archived_distances = np.sort(np.linalg.norm(xy32[near] - xy32[:, None, :], axis=2), axis=1)
    np.testing.assert_allclose(archived_distances, distances, atol=1e-5, rtol=1e-6, err_msg=saved_path.name)
    return near


def make_reference(name, labels, valid, near, compartments, classes=None):
    valid = np.asarray(valid, dtype=bool)
    require(labels[valid].notna().all() and not labels[valid].isin(["Unknown"]).any(),
            f"{name}: unresolved reference passed quality rules")
    grouping = labels.replace(compartments).fillna("Unknown").to_numpy()
    known_different = (valid[near] & (grouping[near] != grouping[:, None])).sum(axis=1)
    complete = valid & valid[near].all(axis=1)
    return Reference(name, labels.fillna("Unknown"), valid,
                     tuple(sorted(labels[valid].unique())) if classes is None else tuple(classes),
                     known_different, complete)


def confidence_filter(frame, thresholds):
    return ((frame.score >= thresholds["score"]) & (frame.margin >= thresholds["margin"]) &
            (frame.detected_shared_genes >= thresholds["detected_shared_genes"])).to_numpy()


def label_predictions(frame, codebook, mapping):
    for book in (frame.y_true, frame.Baseline, frame.SAMNet):
        require(set(book.unique()) <= set(codebook), "Prediction code is missing from its original label encoder")
    for label in codebook.values():
        require(label in mapping, f"Prediction label lacks an external mapping: {label}")
    label_map = {code: mapping[label] for code, label in codebook.items()}
    return {model: frame[model].map(label_map) for model in MODELS}


def spatial_blocks(xy):
    grid = ((xy - xy.min(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1e-8) * 8).astype(int).clip(0, 7)
    return grid[:, 0] * 8 + grid[:, 1]


def per_block_confusions(labels, predictions, blocks, mask, classes):
    y = pd.Categorical(labels[mask], categories=classes).codes.astype(int)
    require((y >= 0).all(), "Selected external label is outside the scoring vocabulary")
    size = len(classes) + 1
    values = []
    for model in MODELS:
        pred = pd.Categorical(predictions[model][mask], categories=classes).codes.astype(int)
        pred[pred < 0] = size - 1
        indices = size**2 * blocks[mask] + size * y + pred
        cm = np.bincount(indices, minlength=64 * size**2).reshape(64, size, size)
        values.append(cm)
    return np.stack(values, axis=1)


def scores(confusion):
    true = confusion.sum(axis=-1)[..., :-1]
    predicted = confusion.sum(axis=-2)[..., :-1]
    correct = np.diagonal(confusion, axis1=-2, axis2=-1)[..., :-1]
    f1 = np.divide(2 * correct, true + predicted, out=np.zeros_like(correct, dtype=float),
                   where=(true + predicted) > 0)
    n = true.sum(axis=-1)
    return 100 * np.stack((correct.sum(axis=-1) / n, f1.mean(axis=-1), (f1 * true).sum(axis=-1) / n), axis=-1)


def bootstrap_values(matrices, sampled):
    weights = np.eye(len(matrices), dtype=np.int16)[sampled].sum(axis=1)
    resampled = scores(np.einsum("sb,bmij->smij", weights, matrices))
    return resampled[:, 1] - resampled[:, 0]


def sample_blocks(n):
    return np.random.default_rng(SEED).integers(n, size=(BOOTSTRAPS, n))


def score_row(dataset, cohort, reference, predictions, mask, blocks, classes=None):
    classes = reference.classes if classes is None else classes
    n = int(mask.sum())
    row = {
        "dataset": dataset, "reference": reference.name, "cohort": cohort, "n": n,
        "annotated_total": len(mask), "coverage_pct": 100 * n / len(mask),
        "evaluation_labels": "|".join(classes),
    }
    if not n:
        return row, None
    matrices = per_block_confusions(reference.labels, predictions, blocks, mask, classes)
    occupied = matrices.sum(axis=(1, 2, 3)) > 0
    values = scores(matrices.sum(axis=0))
    boot = bootstrap_values(matrices[occupied], sample_blocks(occupied.sum()))
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    for index, metric in enumerate(METRICS):
        row.update({
            f"baseline_{metric}_pct": values[0, index], f"samnet_{metric}_pct": values[1, index],
            f"delta_{metric}_pp": values[1, index] - values[0, index],
            f"delta_{metric}_ci_low_pp": low[index], f"delta_{metric}_ci_high_pp": high[index],
        })
    b = predictions["Baseline"][mask] != reference.labels[mask]
    s = predictions["SAMNet"][mask] != reference.labels[mask]
    corrected, new = int((b & ~s).sum()), int((~b & s).sum())
    row.update({
        "occupied_blocks": int(occupied.sum()), "baseline_errors": int(b.sum()), "samnet_errors": int(s.sum()),
        "corrected": corrected, "new_errors": new, "both_wrong": int((b & s).sum()),
        "net_corrected": corrected - new, "net_correction_pct": 100 * (corrected - new) / b.sum() if b.any() else None,
    })
    np.testing.assert_allclose(row["delta_agreement_pp"], 100 * (corrected - new) / n, atol=1e-12)
    return row, boot


def add_fold_scores(rows, dataset, cohort, reference, predictions, mask, folds):
    for fold in range(5):
        selected = mask & (folds == fold)
        if not selected.any():
            continue
        counts = per_block_confusions(reference.labels, predictions, np.zeros(len(mask), dtype=int),
                                      selected, reference.classes).sum(axis=0)
        model_scores = scores(counts)
        rows.append({
            "dataset": dataset, "reference": reference.name, "cohort": cohort, "fold": fold,
            "n": int(selected.sum()), **{f"delta_{key}_pp": value for key, value in
                                       zip(METRICS, model_scores[1] - model_scores[0])},
        })


def published_reference(data, near, mapping, source_labels=None):
    """Score the retained cohort using the study's lineage mapping of the published labels."""
    frozen = pd.read_csv(SAMPLE2_LINEAGES, dtype={"cell_id": str}).set_index("cell_id", verify_integrity=True)
    require(len(frozen) == len(data) and data.cell_id.isin(frozen.index).all(),
            "Sample2 lineage table and target cohort differ")
    frozen = frozen.loc[data.cell_id]
    mapped = frozen.external_lineage.reset_index(drop=True)
    require(mapped.isin(mapping.values()).all(), "Unknown Sample2 lineage")
    if source_labels is not None:
        labels = pd.read_csv(source_labels, dtype={"Barcode": str}).set_index("Barcode", verify_integrity=True)
        require(data.cell_id.isin(labels.index).all(), "Published Sample2 annotations lack target cell IDs")
        source = labels.loc[data.cell_id, "Cluster"].reset_index(drop=True).map(mapping)
        np.testing.assert_array_equal(mapped, source, err_msg="Sample2 lineage mapping differs from the source")
    published = make_reference("published_same_section", mapped, mapped.ne("Unknown"), near, COMPARTMENTS)
    for actual, archived in (
        (published.valid, frozen.external_valid),
        (published.boundary, frozen.certified_boundary), (published.complete_boundary, frozen.external_boundary),
    ):
        np.testing.assert_array_equal(actual, archived)
    return published


def sample2_comparison(data, transfer, published, predictions, blocks, output):
    rows, contrasts = [], []
    for ref in (transfer, published):
        for name, mask in (("route_all", ref.valid), ("route_boundary", ref.boundary),
                           ("route_complete_boundary", ref.complete_boundary)):
            rows.append(score_row(SAMPLE2, name, ref, predictions, mask, blocks)[0])
    shared = tuple(sorted(set(transfer.classes) & set(published.classes)))
    require(len(shared) == 6, "Sample2 shared label vocabulary changed")
    matched = (transfer.valid & published.valid & transfer.labels.isin(shared) &
               published.labels.isin(shared)).to_numpy()
    matched_cohorts = {
        "matched_all": matched,
        "matched_transfer_boundary": matched & transfer.boundary,
        "matched_published_boundary": matched & published.boundary,
        "matched_boundary_intersection": matched & transfer.boundary & published.boundary,
    }
    for name, mask in matched_cohorts.items():
        transfer_row, transfer_boot = score_row(SAMPLE2, name, transfer, predictions, mask, blocks, shared)
        published_row, published_boot = score_row(SAMPLE2, name, published, predictions, mask, blocks, shared)
        rows.extend([transfer_row, published_row])
        contrast = {
            "cohort": name, "n": transfer_row["n"],
            "same_reference_label_n": int((transfer.labels[mask] == published.labels[mask]).sum()),
            "reference_label_agreement_pct": 100 * np.mean(transfer.labels[mask] == published.labels[mask]),
        }
        lo, hi = np.percentile(transfer_boot - published_boot, [2.5, 97.5], axis=0)
        for index, metric in enumerate(METRICS):
            contrast[f"transfer_minus_published_delta_{metric}_pp"] = (
                transfer_row[f"delta_{metric}_pp"] - published_row[f"delta_{metric}_pp"]
            )
            contrast[f"ci_low_{metric}_pp"], contrast[f"ci_high_{metric}_pp"] = lo[index], hi[index]
        contrasts.append(contrast)
    pd.DataFrame(rows).to_csv(output / "sample2_reference_comparison.csv", index=False)
    pd.DataFrame(contrasts).to_csv(output / "sample2_paired_reference_contrast.csv", index=False)
    pd.crosstab(transfer.labels[matched].rename("transfer_label"),
                published.labels[matched].rename("published_label")).to_csv(output / "sample2_matched_label_crosstab.csv")
    pd.DataFrame({
        "cell_id": data.cell_id, "fold": data.fold, "transfer_label": transfer.labels,
        "published_label": published.labels, "transfer_accepted": transfer.valid,
        "published_accepted": published.valid, "transfer_boundary": transfer.boundary,
        "published_boundary": published.boundary, "matched_shared_vocabulary": matched, **predictions,
    }).to_csv(output / "sample2_scoring_manifest.csv.gz", index=False)


def run(output, source_labels=None):
    verification = load_json(AUDIT / "audit_verification.json")
    require(verification["current_main_summary_matches_table1_mean_and_std"] and
            verification["current_main_runs_exactly_reproduce_saved_metrics"] == 90,
            "Expected 90 verified main-grid model/fold runs")
    folds_audit = pd.read_csv(AUDIT / "reinference_metrics.csv").query("family == 'current_main'")
    require(len(folds_audit) == 90 and folds_audit.saved_main_metrics_match.eq(True).all(),
            "Missing or unverified main-grid score records")
    folds_audit = folds_audit.set_index(["dataset", "fold", "model"], verify_integrity=True)
    rep1_ontology = load_json(EXTERNAL / "frozen_ontology.json")
    rep1_codes = {int(k): v for k, v in load_json(EXTERNAL / "historical_prediction_inventory.json")["mapping"].items()}
    direct_codes = load_json(OTHER / "input_audit.json")
    direct_maps = load_json(DIRECT / "scoring_protocol.json")["prediction_mapping"]
    transfer_metadata = load_json(DIRECT / "transfer_audit.json")
    filters = load_json(DIRECT / "transfer_protocol.json")
    summary, all_scores, fold_scores, sensitivity = [], [], [], []
    input_audit = {
        "prediction_family": "current_main, Table 1", "verified_training_fold_models": 90,
        "boundary": "Reference-valid center and at least five of eight original raw-coordinate neighbors valid and in a different compartment",
        "bootstrap": {"seed": SEED, "repetitions": BOOTSTRAPS, "grid": "8x8, occupied blocks sampled with replacement"},
        "datasets": {},
    }
    for dataset in DATASETS:
        is_rep1 = dataset == REP1
        reference_file = (EXTERNAL / "paired_external_validation_cells.csv.gz" if is_rep1 else
                          DIRECT / f"{dataset}_scored_cells.csv.gz")
        neighbor_file = (EXTERNAL / "fixed_raw_coordinate_neighbors.npz" if is_rep1 else
                         OTHER / f"{dataset}_neighbors8.npz")
        frame = pd.read_csv(reference_file, dtype={"cell_id": str})
        main, hashes = read_predictions(dataset, frame, folds_audit)
        xy = frame[["x_centroid", "y_centroid"] if is_rep1 else ["x", "y"]].to_numpy()
        require(np.isfinite(xy).all(), f"{dataset}: invalid raw coordinates")
        near = neighborhoods(xy, neighbor_file)
        blocks = spatial_blocks(xy)
        if is_rep1:
            reference = make_reference("published_matched_scffpe_transfer", frame.external_lineage,
                                       frame.external_lineage.notna(), near, rep1_ontology["lineage_to_compartment"])
            require(np.array_equal(reference.complete, frame.external_complete_neighbourhood),
                    "Rep1 complete-neighborhood mask did not reproduce")
            codes, mapping = rep1_codes, rep1_ontology["our_to_lineage"]
        else:
            reference = make_reference("independent_scrna_transfer", frame.external_evaluation_label,
                                       confidence_filter(frame, filters["primary"]), near, COMPARTMENTS)
            for actual, archived in (
                (reference.valid, frame.accepted_primary), (reference.boundary, frame.certified_boundary),
                (reference.different, frame.known_different_neighbors),
            ):
                np.testing.assert_array_equal(actual, archived, err_msg=dataset)
            codes, mapping = dict(enumerate(direct_codes[dataset]["classes"])), direct_maps[dataset]
        require(np.array_equal(reference.complete_boundary, frame.external_boundary),
                f"{dataset}: complete-neighborhood boundary mask did not reproduce")
        require(main.y_true.map(codes).equals(frame.cell_type), f"{dataset}: original label encoding differs")
        predictions = label_predictions(main, codes, mapping)
        overall = score_row(dataset, "overall", reference, predictions, reference.valid, blocks)[0]
        boundary = score_row(dataset, "boundary_5_of_8", reference, predictions, reference.boundary, blocks)[0]
        complete = score_row(dataset, "boundary_5_of_8_complete", reference, predictions, reference.complete_boundary, blocks)[0]
        all_scores.extend([overall, boundary, complete])
        for cohort, mask in (("overall", reference.valid), ("boundary_5_of_8", reference.boundary)):
            add_fold_scores(fold_scores, dataset, cohort, reference, predictions, mask, main.main_fold.to_numpy())
        metadata = REFERENCE_METADATA[dataset]
        direct = transfer_metadata.get(dataset, {})
        summary.append({
            "dataset": dataset, "source": metadata[0], "reference_nature": metadata[1],
            "source_url": metadata[2], "label_granularity": "|".join(reference.classes), "scope": metadata[3],
            "reference_cells": direct.get("reference_cells"), "reference_groups": direct.get("reference_samples_or_groups"),
            "shared_genes": direct.get("shared_genes"), "panel_genes": direct.get("panel_genes"),
            "annotated_cells": len(frame), "accepted_cells": overall["n"], "coverage_pct": overall["coverage_pct"],
            "weak_coverage_below_40pct": overall["coverage_pct"] < 40,
            "boundary_cells": boundary["n"], "complete_boundary_cells": complete["n"],
            **{f"{prefix}_{key}": row[key] for prefix, row in (("overall", overall), ("boundary", boundary))
               for key in ("baseline_agreement_pct", "samnet_agreement_pct", "delta_agreement_pp",
                           "delta_agreement_ci_low_pp", "delta_agreement_ci_high_pp",
                           "baseline_macro_f1_pct", "samnet_macro_f1_pct", "delta_macro_f1_pp",
                           "delta_macro_f1_ci_low_pp", "delta_macro_f1_ci_high_pp",
                           "baseline_errors", "corrected", "new_errors", "net_corrected", "net_correction_pct")},
        })
        for threshold in range(3, 8):
            for cohort, valid in (("known_different", reference.valid), ("complete", reference.complete)):
                row, _ = score_row(dataset, cohort, reference, predictions, valid & (reference.different >= threshold), blocks)
                sensitivity.append({"different_neighbors_min": threshold, **row})
        if not is_rep1:
            strict = make_reference("independent_scrna_transfer_strict", reference.labels,
                                    confidence_filter(frame, filters["strict"]), near, COMPARTMENTS, reference.classes)
            for name, mask in (("overall", strict.valid), ("boundary_5_of_8", strict.boundary)):
                all_scores.append(score_row(dataset, name, strict, predictions, mask, blocks)[0])
        input_audit["datasets"][dataset] = {
            "n_annotated": len(frame), "n_accepted": overall["n"], "n_boundary_complete": complete["n"],
            "n_boundary_5_of_8": boundary["n"], "folds": main.main_fold.value_counts().sort_index().to_dict(),
            "matched_exactly_by_id_fold_and_label": True, "reference_scored_cells_sha256": file_hash(reference_file),
            "archived_neighbor_indices_sha256": file_hash(neighbor_file), "main_oof_sha256": hashes,
        }
        if dataset == SAMPLE2:
            ontology = load_json(OTHER / "Sample2_published_ontology.json")
            require(ontology["original"] == mapping, "Sample2 methods have different prediction mappings")
            published = published_reference(frame, near, ontology["published"], source_labels)
            sample2_comparison(frame, reference, published, predictions, blocks, output)
            input_audit["sample2_published"] = {
                "source": PUBLISHED_SOURCE, "lineage_table_sha256": file_hash(SAMPLE2_LINEAGES),
                "ontology_sha256": file_hash(OTHER / "Sample2_published_ontology.json"),
                "n_id_matched": len(frame), "n_accepted": int(published.valid.sum()),
                "n_boundary_5_of_8": int(published.boundary.sum()),
            }
            if source_labels is not None:
                input_audit["sample2_published"]["raw_labels_sha256"] = file_hash(source_labels)
        print(f"{dataset}: {overall['n']:,}/{len(frame):,}, boundary {boundary['n']:,}, "
              f"Δ agreement {overall['delta_agreement_pp']:+.4f} / {boundary['delta_agreement_pp']:+.4f} pp",
              flush=True)
    for filename, rows in (
        ("nine_dataset_summary.csv", summary), ("reference_metrics.csv", all_scores),
        ("fold_effects.csv", fold_scores), ("boundary_sensitivity.csv", sensitivity),
    ):
        pd.DataFrame(rows).to_csv(output / filename, index=False)
    (output / "input_audit.json").write_text(json.dumps(input_audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ANALYSIS.parent / "output/external_reference_validation")
    parser.add_argument("--published-labels", type=Path,
                        help="Optional local Sample2 CSV with Barcode and Cluster columns to check the lineage mapping.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.output, args.published_labels)
