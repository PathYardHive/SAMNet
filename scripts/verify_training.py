"""Verify training-only weights, held-out predictions and checkpoint selection without raw matrices."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ("Baseline", "SAMNet", "GraphSAGE", "GAT", "MoNet", "GATv2", "scDeepSort")
METRICS = ("acc", "macro_f1", "weighted_f1")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


@lru_cache(maxsize=45)
def main_frame(dataset, fold):
    return pd.read_csv(RESULTS / "predictions" / dataset / f"fold{fold}.csv.gz", dtype={"cell_id": str})


@lru_cache(maxsize=9)
def cohort(dataset):
    full = pd.concat([main_frame(dataset, f) for f in range(5)]).sort_values("row_id")
    check(full.cell_id.is_unique, dataset)
    np.testing.assert_array_equal(full.row_id, np.arange(len(full)))
    return full.y_true.to_numpy(), full.cell_id.to_numpy()


@lru_cache(maxsize=135)
def partition(dataset, tag, fold):
    folder = RESULTS / "shifted_splits" / tag if tag in ("off25", "off50") else RESULTS / "splits"
    path = folder / dataset / f"fixed_3way_split_fold{fold}.npz"
    with np.load(path) as z:
        ids = [np.sort(z[role + "_ids"]) for role in ("train", "val", "test")]
    y, _ = cohort(dataset)
    np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(len(y)))
    counts = np.bincount(y[ids[0]], minlength=y.max()+1)
    check(counts.min() > 0, f"Missing training class in {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest(), counts, ids[2]


def scores(y, pred, n_classes):
    check(np.all((pred >= 0) & (pred < n_classes)), "Invalid prediction")
    truth = np.bincount(y, minlength=n_classes)
    output = np.bincount(pred, minlength=n_classes)
    hits = np.bincount(y[y == pred], minlength=n_classes)
    active = truth + output > 0
    f1 = 2.0 * hits[active] / (truth[active] + output[active])
    return [np.mean(y == pred), f1.mean(), np.average(f1, weights=truth[active])]


def verify_training():
    rows = pd.read_csv(RESULTS / "training_inventory.csv", keep_default_na=False)
    check(Counter(rows.stage) == {"core":90, "comparison":180, "ablation":140, "grid":180, "k":45}, "Wrong fit counts")
    check(not rows.duplicated(["dataset", "model", "tag", "fold"]).any(), "Repeated fit")
    check(rows.policy.eq("train_only").all(), "Unexpected class-weight source")
    archive = ROOT / "release_assets/core_checkpoints.zip"
    checkpoints = ZipFile(archive) if archive.exists() else None
    try:
        for r in rows.itertuples(index=False):
            record = json.loads((ROOT / r.summary).read_text(encoding="utf-8"))
            identity = (r.dataset, r.model, r.fold)
            check(identity == (record["dataset"], record["model"], record["fold"]), r.summary)
            check(record["policy"] == "train_only", r.summary)
            sha, counts, test = partition(r.dataset, r.tag, r.fold)
            check(sha == r.source_split_sha256 == record["source_split_sha256"], r.summary)
            np.testing.assert_array_equal(counts, record["split_class_counts"]["train"])
            np.testing.assert_allclose(record["class_weights"], counts.sum() / (len(counts) * counts), rtol=1e-7)
            history = pd.read_csv(ROOT / record["training_history"])
            selected = history.loc[history.val_macro_f1.idxmax(), "epoch"]
            check(selected == record["best_epoch"], f"Wrong validation checkpoint: {r.summary}")
            y, cells = cohort(r.dataset)
            if r.stage in ("core", "comparison"):
                table = main_frame(r.dataset, r.fold)
                pred = table[r.model].to_numpy()
            else:
                file = ROOT / record["prediction_file"]
                check(hashlib.sha256(file.read_bytes()).hexdigest() == r.prediction_sha256, file)
                table = pd.read_csv(file, dtype={"cell_id": str})
                pred = table.prediction.to_numpy()
            np.testing.assert_array_equal(table.row_id, test)
            np.testing.assert_array_equal(table.cell_id, cells[test])
            np.testing.assert_array_equal(table.y_true, y[test])
            np.testing.assert_allclose(scores(y[test], pred, len(counts)),
                                       [record["test_metrics"][m] for m in METRICS], rtol=0, atol=1e-10)
            if r.checkpoint_member and checkpoints:
                check(hashlib.sha256(checkpoints.read(r.checkpoint_member)).hexdigest() == r.checkpoint_sha256, r.summary)
    finally:
        if checkpoints:
            checkpoints.close()
    for ds in rows.dataset.unique():
        for tag in ("main","off25","off50"):
            y, _ = cohort(ds)
            held = [partition(ds,tag,f)[2] for f in range(5)]
            np.testing.assert_array_equal(np.sort(np.concatenate(held)), np.arange(len(y)))
    print("635 training records, 135 partitions, training-only weights and held-out scores verified.")


if __name__ == "__main__":
    verify_training()
