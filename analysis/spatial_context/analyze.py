"""Summarise how the archived spatial advantage varies across the nine study datasets."""

import argparse
from itertools import permutations
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = HERE.parent / "benchmark_provenance"
sys.path.insert(0, str(HERE.parent / "boundary_events"))
import analyze_boundary_events as boundary_analysis


DATASETS = {
    "Breast_Rep1": ("Breast Rep1", "breast", "Lineages, tumour and epithelial subtypes"),
    "Breast_Sample2": ("Breast Sample2", "breast2", "Lineages and basal/luminal tumour classes"),
    "Lung": ("Lung", "lung", "Lineages, epithelial subtypes and a cycling tumour class"),
    "Brain_Alzheimers": ("Alzheimer's brain", "brain", "Neural and glial types, plus activation labels"),
    "Brain_Glioblastoma": ("Glioblastoma brain", "brain2", "Neural and glial types, plus reactive/activated labels"),
    "Kidney": ("Kidney", "kidney", "Lineage and tissue-type labels, including Mixed_Cell"),
    "Pancreas": ("Pancreas", "pancreas", "Lineages, epithelial subtypes and cycling classes"),
    "Skin": ("Skin", "skin", "Lineages and epidermal subtypes, including Mixed_Cell"),
    "MERFISH_Lung": ("MERFISH Lung", None, "Cluster-derived lineages and Unassigned, with state-rich clusters"),
}
TAGS = ("main", "off25", "off50")
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def model_means(summary):
    data = pd.read_csv(summary)
    return {(DATASETS[row.dataset][0], row.model): float(row.macro_f1_mean)
            for row in data.itertuples(index=False) if row.dataset in DATASETS and row.model in {"Baseline","SAMNet","scDeepSort"}}


def counts_and_folds(dataset, annotation_tag, model_audit):
    annotation_dir = ROOT / "data" / "annotations"
    name = (f"{annotation_tag}_cell_type_annotation_high_confidence.csv.gz" if annotation_tag
            else "GSM9049384_MERFISH_cell_annotation.csv.gz")
    annotation = pd.read_csv(annotation_dir / name, usecols=["cell_id", "cell_type"],
                             dtype={"cell_id": str}).set_index("cell_id", verify_integrity=True)
    base = AUDIT.parents[1] / "results/predictions" / dataset
    parts = [pd.read_csv(base / f"fold{i}.csv.gz", usecols=["cell_id", "y_true"],
                         dtype={"cell_id": str}) for i in range(5)]
    full = pd.concat(parts, ignore_index=True)
    if not full.cell_id.is_unique or set(full.cell_id) != set(annotation.index):
        raise ValueError(f"The archived held-out predictions do not cover {dataset} exactly once")
    actual = annotation.loc[full.cell_id, "cell_type"].to_numpy()
    levels = sorted(annotation.cell_type.unique())
    np.testing.assert_array_equal(np.asarray(levels)[full.y_true.to_numpy()], actual)
    audited = model_audit.loc[dataset, "n"].unstack("model")
    np.testing.assert_array_equal(audited.loc[:, "SAMNet"].to_numpy(), [len(p) for p in parts])
    return annotation.cell_type.value_counts()


def uniform_boundary(dataset, archive, audit, expected, mapping, section):
    cells, fingerprints = boundary_analysis.read_joined(dataset, archive, audit, expected, mapping)
    # Verify both the experimental cohort and the published threshold before re-cutting.
    if len(cells) != int(section.n_retained_section) or cells.is_boundary.sum() != section.n_boundary:
        raise ValueError(f"Published boundary total disagrees for {dataset}")
    h = cells.heterogeneity.to_numpy()
    if not np.isin(h, np.arange(9) / 8).all():
        raise ValueError(f"Non-discrete eight-neighbour heterogeneity for {dataset}")
    return int((h >= 5 / 8).sum()), [f["boundary_sha256"] for f in fingerprints]


def run(archive, outline, output):
    model_audit = pd.read_csv(AUDIT / "reinference_metrics.csv")
    model_audit = model_audit.loc[model_audit.family.eq("current_main")].set_index(
        ["dataset", "fold", "model"], verify_integrity=True).sort_index()
    mappings, counts = boundary_analysis.read_table_s5()
    original = pd.read_csv(HERE.parent / "boundary_events" / "results" / "by_section.csv").set_index("dataset")
    displayed = model_means(outline)
    rows, class_rows, boundary_hashes = [], [], {}
    for key, (title, tag, task) in DATASETS.items():
        by_class = counts_and_folds(key, tag, model_audit)
        directory = ROOT / "results" / "robustness" / key
        grid = pd.read_csv(directory / f"pooled_robustness_{key}.csv")
        if not grid.fold_base.eq(grid.fold_sgmp).all() or grid.groupby("tag").size().to_dict() != dict.fromkeys(TAGS, 5):
            raise ValueError(f"Expected five paired folds for each origin in {key}")
        main = grid.loc[grid.tag.eq("main")].sort_values("fold_base")
        check = model_audit.loc[key, "macro_f1"].unstack("model")
        np.testing.assert_allclose(main.macro_f1_base, check["Baseline"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(main.macro_f1_sgmp, check["SAMNet"], rtol=0, atol=1e-9)
        for model in ("SAMNet", "Baseline"):
            if abs(displayed[title, model] - check[model].mean()) > 0.000051:
                raise ValueError(f"Displayed Table 1 {model} value disagrees in {key}")
        grid["delta_macro_f1_pp"] = 100 * (grid.macro_f1_sgmp - grid.macro_f1_base)
        effects = grid.groupby("tag").delta_macro_f1_pp.mean()
        n = int(by_class.sum())
        n_boundary = None
        if key in mappings:
            n_boundary, boundary_hashes[key] = uniform_boundary(key, archive, model_audit, counts[key],
                                                               mappings[key], original.loc[key])
        rows.append({
            "dataset": key, "display": title, "label_description": task, "cells": n, "classes": len(by_class),
            "largest_class": by_class.index[0], "largest_class_pct": 100 * by_class.iloc[0] / n,
            "uniform_boundary_cells": n_boundary,
            "uniform_boundary_pct": None if n_boundary is None else 100 * n_boundary / n,
            **{f"delta_{i}_pp": float(effects[i]) for i in TAGS},
            "pooled_delta_pp": float(grid.delta_macro_f1_pp.mean()),
            "positive_folds_of_15": int((grid.delta_macro_f1_pp > 0).sum()),
            "scdeepsort_minus_samnet_pp": round(100 * (displayed[title, "scDeepSort"] - displayed[title, "SAMNet"]), 2),
        })
        class_rows.extend({"dataset": key, "class": name, "cells": int(count), "share_pct": 100 * count / n}
                          for name, count in by_class.items())
    output.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results["uniform_boundary_cells"] = results["uniform_boundary_cells"].astype("Int64")
    results.to_csv(output / "dataset_context.csv", index=False)
    pd.DataFrame(class_rows).to_csv(output / "class_abundance.csv", index=False)
    association = {
        "unadjusted_tests": "Two-sided, exact permutation across dataset ranks. Descriptive only.",
        "largest_class_share": rank_association(results, "largest_class_pct"),
        "uniform_boundary_share": rank_association(results.dropna(subset=["uniform_boundary_pct"]), "uniform_boundary_pct"),
        "uniform_boundary_archive_sha256_by_fold": boundary_hashes,
    }
    (output / "descriptive_associations.json").write_text(json.dumps(association, indent=2) + "\n", encoding="utf-8")
    print(results.drop(columns=["display", "label_description"]).round(3).to_string(index=False))
    print({k: v for k, v in association.items() if k != "uniform_boundary_archive_sha256_by_fold"})


def rank_association(data, column):
    x = rankdata(data[column])
    y = rankdata(data.pooled_delta_pp)
    x -= x.mean()
    y -= y.mean()
    divisor = np.linalg.norm(x) * np.linalg.norm(y)
    observed = float(x @ y)
    extremes, trials = 0, 0
    for pairing in permutations(y):
        extremes += abs(float(x @ pairing)) >= abs(observed) - 1e-12
        trials += 1
    omitted = [spearmanr(sub[column], sub.pooled_delta_pp).statistic
               for i in data.index for sub in (data.drop(i),)]
    return {"n": len(data), "rho": observed / divisor, "p_exact_two_sided": extremes / trials,
            "leave_one_dataset_out_rho_min": float(min(omitted)), "leave_one_dataset_out_rho_max": float(max(omitted))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=boundary_analysis.INPUTS)
    parser.add_argument("--summary", "--outline", dest="outline", type=Path, default=ROOT/"results/benchmark/table1_summary.csv", help="Table 1 source CSV")
    parser.add_argument("--output", type=Path, default=ROOT / "output/spatial_context")
    args = parser.parse_args()
    run(args.archive, args.outline, args.output)


if __name__ == "__main__":
    main()

