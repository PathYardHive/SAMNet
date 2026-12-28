"""Localize bidirectional SAMNet boundary errors in the verified Table 1 predictions."""

import argparse
from collections import Counter
import hashlib
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "benchmark_provenance"
INPUTS = HERE / "inputs"
PAPER_NAMES = {
    "Breast Rep1": "Breast_Rep1", "Breast Sample2": "Breast_Sample2", "Lung": "Lung",
    "Alzheimer's brain": "Brain_Alzheimers", "Glioblastoma brain": "Brain_Glioblastoma",
    "Kidney": "Kidney", "Pancreas": "Pancreas",
}
THRESHOLDS = dict(zip(PAPER_NAMES.values(), (0.625, 0.625, 0.625, 0.875, 0.875, 0.75, 0.75)))
TUMOR_DATASETS = ("Breast_Rep1", "Breast_Sample2", "Lung", "Pancreas")
TARGET_INTERFACES = ("Tumor-Immune", "Tumor-Stroma")
STAT_COLUMNS = ("n_boundary", "baseline_errors", "samnet_errors", "corrected", "new_errors", "both_wrong", "both_correct")
BOOTSTRAPS = 5000
SEED = 20261214


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_table_s5():
    rows = pd.read_csv(INPUTS/"reference_compartments.csv")
    mappings = {name: {} for name in PAPER_NAMES.values()}
    counts = {name: {} for name in PAPER_NAMES.values()}
    for row in rows.itertuples(index=False):
        require(row.reference_label not in mappings[row.dataset], "Duplicate reference class")
        mappings[row.dataset][row.reference_label] = row.compartment
        counts[row.dataset][row.reference_label] = int(row.n_cells)
    require(all(mappings.values()), "Missing tissue-specific compartment mappings")
    return mappings, counts


def read_joined(dataset, archive, audit, expected_counts, mapping):
    joined_folds, fingerprints = [], []
    for fold in range(5):
        pred_file = AUDIT.parents[1] / "results/predictions" / dataset / f"fold{fold}.csv.gz"
        boundary_file = archive / dataset / "boundary" / f"boundary_info_fold{fold}.csv"
        if not boundary_file.is_file():
            boundary_file = boundary_file.with_suffix(".csv.gz")
        pred = pd.read_csv(pred_file, dtype={"cell_id": str}, usecols=["row_id","cell_id","y_true","Baseline","SAMNet"])
        boundary = pd.read_csv(boundary_file, dtype={"cell_id": str})
        joined = pred.merge(boundary, on="cell_id", how="inner", validate="one_to_one")
        require(len(joined) == len(pred) == len(boundary), f"{dataset}/{fold}: held-out IDs differ")
        for model in ("Baseline", "SAMNet"):
            check = audit.loc[(dataset, fold, model)]
            require(len(pred) == check.n and np.isclose(np.mean(pred[model] == pred.y_true), check.acc, atol=1e-12, rtol=0),
                    f"{dataset}/{fold}/{model}: audited Table 1 accuracy does not reproduce")
        joined_folds.append(joined.assign(fold=fold))
        fingerprints.append({
            "fold": fold, "n": len(joined), "boundary_sha256": hashlib.sha256(gzip.decompress(boundary_file.read_bytes()) if boundary_file.suffix==".gz" else boundary_file.read_bytes()).hexdigest(),
            "prediction_sha256": hashlib.sha256(pred_file.read_bytes()).hexdigest(),
        })
    full = pd.concat(joined_folds).sort_values("row_id").reset_index(drop=True)
    require(full.cell_id.is_unique and np.array_equal(full.row_id, np.arange(len(full))),
            f"{dataset}: original labeled cohort is not covered exactly once")
    for column, target in (("y_true", "reference_label"), ("Baseline", "baseline_label"), ("SAMNet", "samnet_label")):
        full[target] = full[column].map(dict(enumerate(sorted(mapping))))
        require(full[target].notna().all(), f"{dataset}: an original class code was not mapped")
    require(full.reference_label.value_counts().to_dict() == expected_counts, f"{dataset}: Table S5 fine-label counts differ")
    full["center_compartment"] = full.reference_label.map(mapping)
    full["is_boundary"] = full.boundary.astype(str).str.lower().map({"0": False, "1": True, "false": False, "true": True})
    require(full.is_boundary.notna().all() and full.interface.notna().all(), f"{dataset}: malformed archived masks")
    np.testing.assert_array_equal(full.is_boundary, full.heterogeneity >= THRESHOLDS[dataset], err_msg=dataset)
    require(full.loc[~full.is_boundary, "interface"].eq("Internal").all(), f"{dataset}: unexpected interior label")
    require(np.isfinite(full[["x_centroid", "y_centroid", "heterogeneity"]]).to_numpy().all(), f"{dataset}: missing spatial data")
    return full, fingerprints


def interface_key(left, right):
    return "-".join(sorted([left, right], key=lambda value: (value != "Tumor", value)))


def assign_interfaces(full, dataset):
    # The stored fold masks are primary. Validate their labels independently with
    # raw centroids, the Table S5 compartment map and the archived KNN convention.
    xy = full[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float32)
    centers = full.center_compartment.to_numpy()
    near = NearestNeighbors(n_neighbors=9, algorithm="kd_tree").fit(xy).kneighbors(xy, return_distance=False)
    near = near[:, 1:]
    center_occurrences = (near == np.arange(len(xy))[:, None]).sum()
    observed_heterogeneity = (centers[near] != centers[:, None]).mean(axis=1)
    matched_heterogeneity = observed_heterogeneity == full.heterogeneity.to_numpy()
    boundaries = full.loc[full.is_boundary].copy()
    parts = boundaries.interface.str.split("-", n=1, expand=True).to_numpy()
    center = boundaries.center_compartment.to_numpy()
    require((parts[:, 0] != parts[:, 1]).all() and ((parts == center[:, None]).sum(axis=1) == 1).all(),
            f"{dataset}: archived interface does not include the central compartment")
    opposite = np.where(parts[:, 0] == center, parts[:, 1], parts[:, 0])
    categories = np.unique(centers)
    adjacent = centers[near[boundaries.index]]
    off_center_counts = (adjacent[:, :, None] == categories).sum(axis=1) * (center[:, None] != categories)
    max_count = off_center_counts.max(axis=1)
    choose_opposite = off_center_counts[np.arange(len(opposite)), np.searchsorted(categories, opposite)]
    dominant_matches = choose_opposite == max_count
    boundaries["opposite_compartment"] = opposite
    boundaries["interface"] = [interface_key(a, b) for a, b in zip(center, opposite)]
    boundaries["dominant_neighbor_tied"] = (off_center_counts == max_count[:, None]).sum(axis=1) > 1
    boundaries["knn_recheck_matches_archive"] = matched_heterogeneity[boundaries.index] & dominant_matches
    boundaries["event"] = np.select(
        [(boundaries.Baseline != boundaries.y_true) & (boundaries.SAMNet == boundaries.y_true),
         (boundaries.Baseline == boundaries.y_true) & (boundaries.SAMNet != boundaries.y_true),
         (boundaries.Baseline != boundaries.y_true) & (boundaries.SAMNet != boundaries.y_true)],
        ["corrected", "new_error", "both_wrong"], default="both_correct",
    )
    boundaries["baseline_error"] = boundaries.event.isin(["corrected", "both_wrong"])
    boundaries["samnet_error"] = boundaries.event.isin(["new_error", "both_wrong"])
    coords = full[["x_centroid", "y_centroid"]].to_numpy()
    grid = (8 * (coords - coords.min(axis=0)) / np.maximum(np.ptp(coords, axis=0), 1e-8)).astype(int).clip(0, 7)
    block = grid[:, 0] * 8 + grid[:, 1]
    boundaries["spatial_block"] = block[boundaries.index]
    validation = {
        "knn_heterogeneity_disagreements_all_cells": int((~matched_heterogeneity).sum()),
        "knn_heterogeneity_disagreements_boundary_cells": int((~matched_heterogeneity[boundaries.index]).sum()),
        "archived_opposite_not_dominant_under_knn_recheck": int((~dominant_matches).sum()),
        "self_remaining_after_archived_knn_self_removal": int(center_occurrences),
        "tied_dominant_neighborhoods": int(boundaries.dominant_neighbor_tied.sum()),
    }
    return boundaries, np.unique(block), validation


def totals(data):
    events = data.event.value_counts()
    corrected, introduced = events.get("corrected", 0), events.get("new_error", 0)
    both_wrong = events.get("both_wrong", 0)
    return np.array([len(data), corrected + both_wrong, introduced + both_wrong,
                     corrected, introduced, both_wrong, events.get("both_correct", 0)], dtype=np.int64)


def divide(num, den):
    return np.divide(num, den, out=np.full(np.shape(num), np.nan, dtype=float), where=den != 0)


def rates(counts):
    n, be, _, corrected, new, _, _ = np.moveaxis(np.asarray(counts), -1, 0)
    return {
        "one_way_correction_pct": 100 * divide(corrected, be),
        "net_correction_pct": 100 * divide(corrected - new, be),
        "accuracy_delta_pp": 100 * divide(corrected - new, n),
    }


def make_row(group, section):
    counts = totals(group)
    n, baseline_errors, samnet_errors, corrected, new, both_wrong, both_correct = counts
    section_n, section_errors, _, section_corrected, *_ = section
    require(baseline_errors - samnet_errors == corrected - new and n == corrected + new + both_wrong + both_correct,
            "Outcome count identities failed")
    row = dict(zip(STAT_COLUMNS, counts))
    row.update({
        "net_corrected": corrected - new,
        **rates(counts),
        "boundary_cell_share_pct": 100 * n / section_n,
        "baseline_error_share_pct": 100 * baseline_errors / section_errors,
        "correction_share_pct": 100 * corrected / section_corrected,
        "correction_enrichment_vs_baseline_error_share": (
            (corrected / section_corrected) / (baseline_errors / section_errors) if baseline_errors else np.nan
        ),
    })
    return row


def block_matrix(group):
    matrix = np.zeros((64, len(STAT_COLUMNS)), dtype=np.int64)
    for block, cells in group.groupby("spatial_block", sort=False):
        matrix[block] = totals(cells)
    return matrix


def contrast_rows(dataset, all_cells, occupied, grid_weights, subset_tag):
    non_tied = ~all_cells.dominant_neighbor_tied & all_cells.knn_recheck_matches_archive
    eligible = all_cells if subset_tag == "archived_interface" else all_cells.loc[non_tied]
    section = totals(eligible)
    results = []
    for target in TARGET_INTERFACES:
        group = eligible.loc[eligible.interface.eq(target)]
        others = eligible.loc[~eligible.interface.eq(target)]
        a, b = totals(group), totals(others)
        point_a, point_b = rates(a), rates(b)
        boot_a = rates(grid_weights @ block_matrix(group)[occupied])
        boot_b = rates(grid_weights @ block_matrix(others)[occupied])
        row = {
            "dataset": dataset, "subset": subset_tag, "interface": target,
            **{f"interface_{key}": value for key, value in make_row(group, section).items()},
            **{f"other_{key}": value for key, value in make_row(others, section).items()},
        }
        for metric in point_a:
            samples = boot_a[metric] - boot_b[metric]
            samples = samples[np.isfinite(samples)]
            # The eight primary interface/section contrasts form one family
            # for each metric. The sensitivity subset is reported separately.
            tail = 2.5 / (len(TUMOR_DATASETS) * len(TARGET_INTERFACES))
            bounds = np.percentile(samples, [2.5, 97.5, tail, 100 - tail]) if len(samples) else [np.nan] * 4
            stem = metric.removesuffix("_pct").removesuffix("_pp")
            row[f"{stem}_interface_minus_rest_pp"] = point_a[metric] - point_b[metric]
            for key, value in zip(("ci95_low", "ci95_high", "family95_low", "family95_high"), bounds):
                row[f"{stem}_{key}_pp"] = value
            row[f"{stem}_finite_bootstraps"] = len(samples)
        results.append(row)
    return results


def error_transitions(dataset, boundary):
    frames = []
    for event, column in (("corrected", "baseline_label"), ("new_error", "samnet_label")):
        sub = boundary.loc[boundary.event.eq(event)]
        counts = sub.groupby(["interface", "reference_label", column], sort=True).size().rename("cells").reset_index()
        frames.append(counts.rename(columns={column: "erroneous_label"}).assign(dataset=dataset, event=event))
    return pd.concat(frames, ignore_index=True)[
        ["dataset", "interface", "event", "reference_label", "erroneous_label", "cells"]
    ]


def run(archive, output):
    audit = pd.read_csv(AUDIT / "reinference_metrics.csv")
    audit = audit.loc[audit.family.eq("current_main")].set_index(["dataset", "fold", "model"], verify_integrity=True)
    verified = json.loads((AUDIT / "audit_verification.json").read_text(encoding="utf-8"))
    require(verified["current_main_summary_matches_table1_mean_and_std"] and len(audit) == 90,
            "Table 1 prediction-version verification is missing")
    mappings, expected_counts = read_table_s5()
    anchor = pd.read_csv(AUDIT / "original_boundary_current_main.csv").set_index("dataset")
    summaries = {key: [] for key in ("section", "interface", "reference_label", "interface_reference_label",
                                      "interface_center_compartment", "fold_interface")}
    contrasts, transitions, manifests = [], [], []
    quality = {
        "prediction_family": "current_main Table 1", "boundary": "archived original reference-label masks",
        "bootstrap": {"seed": SEED, "replicates": BOOTSTRAPS, "grid": "8x8 on full retained section",
                      "family": "8 primary interface-vs-rest contrasts per metric (Bonferroni intervals)"},
        "datasets": {},
    }
    for dataset, mapping in mappings.items():
        full, inputs = read_joined(dataset, archive, audit, expected_counts[dataset], mapping)
        boundary, occupied, validation = assign_interfaces(full, dataset)
        section = totals(boundary)
        row = make_row(boundary, section)
        for reported, expected in (("n_boundary", "n_boundary"), ("baseline_errors", "baseline_errors"),
                                   ("corrected", "corrected"), ("new_errors", "new_errors"),
                                   ("both_wrong", "both_wrong"), ("net_correction_pct", "net_pct"),
                                   ("one_way_correction_pct", "one_way_pct"), ("accuracy_delta_pp", "accuracy_change_pp")):
            np.testing.assert_allclose(row[reported], anchor.loc[dataset, expected], atol=1e-10, rtol=0, err_msg=dataset)
        summaries["section"].append({"dataset": dataset, "threshold": THRESHOLDS[dataset],
                                     "n_retained_section": len(full), **row})
        for name, keys in (
            ("interface", ["interface"]), ("reference_label", ["reference_label"]),
            ("interface_reference_label", ["interface", "reference_label"]),
            ("interface_center_compartment", ["interface", "center_compartment"]),
            ("fold_interface", ["fold", "interface"]),
        ):
            for names, group in boundary.groupby(keys, sort=True):
                names = names if isinstance(names, tuple) else (names,)
                summaries[name].append({"dataset": dataset, **dict(zip(keys, names)), **make_row(group, section)})
        if dataset in TUMOR_DATASETS:
            random = np.random.default_rng(SEED)
            draws = random.multinomial(len(occupied), np.full(len(occupied), 1 / len(occupied)), size=BOOTSTRAPS)
            for subset in ("archived_interface", "untied_knn_consistent"):
                contrasts.extend(contrast_rows(dataset, boundary, occupied, draws, subset))
        columns = ["cell_id", "fold", "x_centroid", "y_centroid", "reference_label", "baseline_label", "samnet_label",
                   "center_compartment", "opposite_compartment", "interface", "heterogeneity", "event", "spatial_block",
                   "dominant_neighbor_tied", "knn_recheck_matches_archive"]
        manifests.append(boundary[columns].assign(dataset=dataset))
        transitions.append(error_transitions(dataset, boundary))
        quality["datasets"][dataset] = {
            "n_retained": len(full), "n_boundary": len(boundary), "original_threshold": THRESHOLDS[dataset],
            "exact_section_aggregate_match": True, "source_inputs": inputs, **validation,
        }
        print(f"{dataset}: {len(boundary):,} boundary cells, {row['corrected']:,} corrected, "
              f"{row['new_errors']:,} new, net {row['net_correction_pct']:.2f}%; {validation}", flush=True)
    for name, rows in summaries.items():
        pd.DataFrame(rows).to_csv(output / f"by_{name}.csv", index=False)
    pd.DataFrame(contrasts).to_csv(output / "focus_interface_contrasts.csv", index=False)
    pd.concat(transitions, ignore_index=True).to_csv(output / "error_transitions.csv", index=False)
    pd.concat(manifests, ignore_index=True).to_csv(output / "boundary_cells.csv.gz", index=False)
    (output / "input_audit.json").write_text(json.dumps(quality, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=INPUTS, help="Root containing per-fold boundary inputs")
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "output/boundary")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    run(arguments.archive, arguments.output)
