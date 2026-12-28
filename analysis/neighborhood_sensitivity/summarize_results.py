"""Verify held-out CPU predictions and pair baseline and archived SAMNet folds."""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ARCHIVE = HERE.parents[1] / "results/k_ablation"
DATASETS = {"Skin": (4, 8, 12, 16, 24), "Breast_Rep1": (4, 8, 12, 16)}
FOLDS = list(range(5))
METRICS = ["acc", "macro_f1", "weighted_f1"]


def read_folds(path):
    metrics = pd.read_csv(path).set_index("fold", verify_integrity=True).sort_index()
    if metrics.index.tolist() != FOLDS or metrics.columns.tolist() != METRICS:
        raise ValueError(f"Unexpected fold IDs or metrics in {path}")
    if not ((metrics >= 0) & (metrics <= 1)).all().all():
        raise ValueError(f"Invalid metric in {path}")
    return metrics


def verify_baseline(dataset, ks):
    directory = RESULTS / dataset
    audit = json.loads((directory / "run_audit.json").read_text(encoding="utf-8"))
    fold_audit = {item["fold"]: item for item in audit["folds"]}
    if (audit["dataset"] != dataset or audit["device"] != "cpu"
            or tuple(audit["eligible_k"]) != ks or sorted(fold_audit) != FOLDS):
        raise ValueError(f"Invalid CPU audit for {dataset}")
    baseline = read_folds(directory / "fold_metrics_baseline.csv")
    held_out = []
    for fold, row in baseline.iterrows():
        pred = pd.read_csv(directory / f"fold{fold}_heldout_predictions.csv.gz", dtype={"cell_id": str})
        if len(pred) != fold_audit[fold]["n_test"] or pred.isna().any().any():
            raise ValueError(f"Incomplete predictions for {dataset} fold {fold}")
        recomputed = [accuracy_score(pred.y_true, pred.y_pred),
                      f1_score(pred.y_true, pred.y_pred, average="macro"),
                      f1_score(pred.y_true, pred.y_pred, average="weighted")]
        np.testing.assert_allclose(recomputed, row.to_numpy(), atol=1e-12, rtol=0)
        held_out.append(pred[["row_id", "cell_id"]])
    held_out = pd.concat(held_out, ignore_index=True)
    if held_out.cell_id.duplicated().any():
        raise ValueError(f"A test cell appears more than once for {dataset}")
    np.testing.assert_array_equal(np.sort(held_out.row_id), np.arange(audit["cells"]))
    return baseline


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE.parents[1]/"output/k_sensitivity")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    paired_frames = []
    summary_rows = []
    for dataset, ks in DATASETS.items():
        baseline = verify_baseline(dataset, ks)
        for k in ks:
            samnet = read_folds(ARCHIVE / dataset / f"K{k}" / "fold_metrics_sgmp_G.csv")
            paired = baseline.add_prefix("baseline_").join(samnet.add_prefix("samnet_"), validate="one_to_one")
            paired.insert(0, "K", k)
            paired.insert(0, "dataset", dataset)
            summary = {"dataset": dataset, "K": k, "n_folds": len(FOLDS)}
            for metric in METRICS:
                delta = 100 * (samnet[metric] - baseline[metric])
                paired[f"delta_{metric}_pp"] = delta
                summary.update({
                    f"baseline_{metric}_mean": baseline[metric].mean(),
                    f"baseline_{metric}_sd": baseline[metric].std(ddof=1),
                    f"samnet_{metric}_mean": samnet[metric].mean(),
                    f"samnet_{metric}_sd": samnet[metric].std(ddof=1),
                    f"delta_{metric}_mean_pp": delta.mean(),
                    f"delta_{metric}_sd_pp": delta.std(ddof=1),
                    f"delta_{metric}_positive_folds": int((delta > 0).sum()),
                })
            paired_frames.append(paired.reset_index())
            summary_rows.append(summary)
    pd.concat(paired_frames, ignore_index=True).to_csv(args.output / "k_paired_folds.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(args.output / "k_paired_summary.csv", index=False)
    print(f"Verified both CPU baselines and paired {len(summary_rows) * len(FOLDS)} fold records.")


if __name__ == "__main__":
    main()
