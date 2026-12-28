"""Count paired annotation errors by reference-class abundance and boundary status."""

from hashlib import sha256
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = HERE.parent / "benchmark_provenance"
BOUNDARY_RESULTS = HERE.parent / "boundary_events" / "results"
ANNOTATIONS = {
    "Breast_Rep1": "breast", "Breast_Sample2": "breast2", "Lung": "lung",
    "Brain_Alzheimers": "brain", "Brain_Glioblastoma": "brain2",
    "Kidney": "kidney", "Pancreas": "pancreas", "Skin": "skin", "MERFISH_Lung": None,
}
COUNTS = ["cells", "baseline_errors", "samnet_errors", "corrected", "new_errors"]
AMBIGUOUS_LABELS = {"Mixed_Cell", "Unassigned"}
PRIMARY_CUT = 1.0
ARCHIVE_LABEL_ALIASES = {"Pancreas": {"Cycling_Epithelial": "Cycling Epithelial"}}


def read_predictions(dataset, audit):
    folds = []
    directory = AUDIT.parents[1] / "results/predictions" / dataset
    for fold in range(5):
        frame = pd.read_csv(directory / f"fold{fold}.csv.gz", dtype={"cell_id": str}, usecols=["row_id","cell_id","y_true","Baseline","SAMNet"])
        if frame.isna().any().any():
            raise ValueError(f"Missing prediction fields for {dataset} fold {fold}")
        for model in ("Baseline", "SAMNet"):
            anchor = audit.loc[(dataset, fold, model)]
            if len(frame) != anchor.n:
                raise ValueError(f"Unexpected held-out cell total for {dataset} fold {fold}")
            np.testing.assert_allclose(frame[model].eq(frame.y_true).mean(), anchor.acc, rtol=0, atol=1e-12)
        folds.append(frame.assign(fold=fold))
    cells = pd.concat(folds, ignore_index=True)
    if not cells.cell_id.is_unique:
        raise ValueError(f"Repeated cell across folds in {dataset}")
    np.testing.assert_array_equal(np.sort(cells.row_id), np.arange(len(cells)), err_msg=dataset)

    tag = ANNOTATIONS[dataset]
    name = (f"{tag}_cell_type_annotation_high_confidence.csv.gz" if tag
            else "GSM9049384_MERFISH_cell_annotation.csv.gz")
    labels = pd.read_csv(ROOT / "data/annotations" / name, dtype={"cell_id": str}, usecols=["cell_id", "cell_type"])
    labels = labels.set_index("cell_id").cell_type
    if not labels.index.is_unique or set(cells.cell_id) != set(labels.index):
        raise ValueError(f"Prediction and reference label cohorts differ for {dataset}")
    levels = dict(enumerate(sorted(labels.unique())))
    cells["reference_label"] = cells.y_true.map(levels)
    np.testing.assert_array_equal(cells.reference_label, labels.loc[cells.cell_id], err_msg=dataset)
    cells["baseline_label"] = cells.Baseline.map(levels)
    cells["samnet_label"] = cells.SAMNet.map(levels)
    if cells[["baseline_label", "samnet_label"]].isna().any().any():
        raise ValueError(f"Invalid prediction code for {dataset}")
    cells["baseline_errors"] = cells.Baseline.ne(cells.y_true)
    cells["samnet_errors"] = cells.SAMNet.ne(cells.y_true)
    cells["corrected"] = cells.baseline_errors & ~cells.samnet_errors
    cells["new_errors"] = ~cells.baseline_errors & cells.samnet_errors
    return cells, labels.value_counts()


def attach_boundary(cells, archive, anchor):
    fields = ["reference_label", "baseline_label", "samnet_label"]
    joined = cells.merge(archive[["fold", "cell_id", "event", *fields]],
                         on=["fold", "cell_id"], how="left", validate="one_to_one", suffixes=("", "_archive"))
    is_boundary = joined.event.notna()
    selected = joined.loc[is_boundary]
    if len(joined) != anchor.n_retained_section or len(selected) != len(archive) or len(selected) != anchor.n_boundary:
        raise ValueError(f"Incomplete boundary error analysis boundary roster for {anchor.name}")
    aliases = ARCHIVE_LABEL_ALIASES.get(anchor.name, {})
    for field in fields:
        np.testing.assert_array_equal(selected[field], selected[f"{field}_archive"].replace(aliases), err_msg=anchor.name)
    events = np.select([selected.corrected, selected.new_errors, selected.baseline_errors],
                       ["corrected", "new_error", "both_wrong"], default="both_correct")
    np.testing.assert_array_equal(events, selected.event, err_msg=anchor.name)
    for column in COUNTS[1:]:
        if selected[column].sum() != anchor[column]:
            raise ValueError(f"{anchor.name} does not reproduce the boundary error analysis total for {column}")
    return cells.assign(stratum=np.where(is_boundary.to_numpy(), "boundary", "non_boundary"))


def count_by_label(cells, reference_counts, dataset, has_boundary):
    grouped = cells.groupby(["stratum", "reference_label"], sort=False)
    count = grouped[COUNTS[1:]].sum()
    count["cells"] = grouped.size()
    count = count.reset_index()
    if has_boundary:
        all_rows = count.groupby("reference_label", as_index=False)[COUNTS].sum().assign(stratum="all_cells")
        count = pd.concat([count, all_rows], ignore_index=True)
    return count.assign(dataset=dataset, section_cells=len(cells),
                        label_cells_in_section=count.reference_label.map(reference_counts),
                        ambiguous_label=count.reference_label.isin(AMBIGUOUS_LABELS))


def label_groups(rows, cut):
    # Compare whole numbers so a class exactly at 1% belongs to the common group.
    return np.where(100 * rows.label_cells_in_section < cut * rows.section_cells, "rare", "common")


def add_rates(frame):
    net = frame.corrected - frame.new_errors
    if not (net == frame.baseline_errors - frame.samnet_errors).all():
        raise ValueError("Paired event counts do not reconcile")
    return frame.assign(
        net_error_reduction=net,
        baseline_error_rate_pct=100 * frame.baseline_errors / frame.cells,
        net_error_reduction_pct=100 * net / frame.baseline_errors.replace(0, np.nan),
        accuracy_delta_pp=100 * net / frame.cells,
    )


def summarise(rows, keys, cut):
    by_abundance = rows.assign(abundance_group=label_groups(rows, cut))
    groups = by_abundance.groupby([*keys, "abundance_group"], as_index=False)[COUNTS].sum()
    totals = rows.groupby(keys, as_index=False)[COUNTS].sum().assign(abundance_group="all_classes")
    return add_rates(pd.concat([groups, totals], ignore_index=True)).sort_values([*keys, "abundance_group"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE.parents[1]/"output/headroom")
    args=parser.parse_args()
    audit = pd.read_csv(AUDIT / "reinference_metrics.csv")
    audit = audit.loc[audit.family.eq("current_main")].set_index(["dataset", "fold", "model"])
    original = json.loads((AUDIT / "audit_verification.json").read_text(encoding="utf-8"))
    if not original["current_main_summary_matches_table1_mean_and_std"] or len(audit) != 90 or not audit.index.is_unique:
        raise ValueError("The Table 1 audit is missing or incomplete")
    boundary_file = BOUNDARY_RESULTS / "boundary_cells.csv.gz"
    archive = pd.read_csv(boundary_file, dtype={"cell_id": str})
    anchors = pd.read_csv(BOUNDARY_RESULTS / "by_section.csv").set_index("dataset")
    if not anchors.index.is_unique or set(archive.dataset) != set(anchors.index) or not set(anchors.index) < set(ANNOTATIONS):
        raise ValueError("Unexpected boundary error analysis study sections")
    counts = []
    for dataset in ANNOTATIONS:
        cells, reference_counts = read_predictions(dataset, audit)
        has_boundary = dataset in anchors.index
        if has_boundary:
            cells = attach_boundary(cells, archive.loc[archive.dataset.eq(dataset)], anchors.loc[dataset])
        else:
            cells = cells.assign(stratum="all_cells")
        counts.append(count_by_label(cells, reference_counts, dataset, has_boundary))
    by_label = pd.concat(counts, ignore_index=True)
    primary = by_label.loc[by_label.dataset.isin(anchors.index)]
    all_cells = by_label.loc[by_label.stratum.eq("all_cells")]
    pooled = pd.concat([
        summarise(primary, ["stratum"], PRIMARY_CUT).assign(cohort="seven_primary"),
        summarise(all_cells, ["stratum"], PRIMARY_CUT).assign(cohort="nine_overall"),
    ], ignore_index=True)
    sensitivity = []
    for subset, rows in (("all_labels", primary), ("exclude_mixed_unassigned", primary.loc[~primary.ambiguous_label])):
        for cut in (0.5, PRIMARY_CUT, 2.0):
            sensitivity.append(summarise(rows, ["stratum"], cut).assign(subset=subset, rare_cut_pct=cut))

    output = args.output
    output.mkdir(exist_ok=True,parents=True)
    pooled.to_csv(output / "pooled_counts.csv", index=False)
    summarise(by_label, ["dataset", "stratum"], PRIMARY_CUT).to_csv(output / "section_counts.csv", index=False)
    by_label = by_label.assign(reference_share_pct=100 * by_label.label_cells_in_section / by_label.section_cells,
                               abundance_group=label_groups(by_label, PRIMARY_CUT))
    add_rates(by_label).to_csv(output / "reference_label_counts.csv", index=False)
    pd.concat(sensitivity, ignore_index=True).to_csv(output / "threshold_sensitivity.csv", index=False)
    metadata = {
        "main_threshold_pct": PRIMARY_CUT,
        "reference_share_denominator": "all retained reference-labelled cells in the relevant section",
        "boundary_from": "boundary error analysis reference-defined Table S5/S14 boundary cells, held-out main-grid predictions",
        "boundary_source_sha256": sha256(boundary_file.read_bytes()).hexdigest(),
        "boundary_thresholds": anchors.threshold.to_dict(),
        "scored_cells": {d: int(cell_counts) for d, cell_counts in all_cells.groupby("dataset").cells.sum().items()},
        "whole_section_only": sorted(set(ANNOTATIONS) - set(anchors.index)),
    }
    (output / "inputs_checked.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(pooled.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
