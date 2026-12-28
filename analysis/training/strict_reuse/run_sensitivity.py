"""Fold-local spatial grid and neighborhood experiments, with resumable epoch states."""
import argparse
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT.parents[1]/"output/training"
sys.path.insert(0, str(ROOT))
import train_paired as paired
from train_additional_models import atomic_save, atomic_json, initial_hash

KS = {"Skin": (4, 8, 12, 16, 24), "Breast_Rep1": (4, 8, 12, 16)}
OFFSETS = {"off25": (0.25, 0.25), "off50": (0.5, 0.5)}
ROLES = ("train", "val", "test")


def freeze_partitions(data, inputs, graph_module, tag):
    """Use the archived main folds for all K and the original split algorithm for offsets."""
    name = data.dataset
    if tag not in OFFSETS:
        return [(inputs.RESULTS / "splits" / name / f"fixed_3way_split_fold{f}.npz",
                 inputs.split(name, f)) for f in range(5)]
    target = inputs.RESULTS / "shifted_splits" / tag / name
    if not target.is_dir(): raise FileNotFoundError(target)
    partitions = []
    for offset in ((0., 0.), OFFSETS[tag]):
        masks = graph_module.spatial_block_kfold_masks(data.coords_norm, n_folds=5, grid_n=8,
                                                       seed=42, grid_offset=offset)
        for f, mask in enumerate(masks):
            ids = {role: mask[f"{role}_idx"].numpy() for role in ROLES}
            if offset == (0., 0.):
                anchor = inputs.split(name, f)
                for role in ROLES:
                    np.testing.assert_array_equal(ids[role], anchor[role])
                continue
            np.testing.assert_array_equal(np.sort(np.concatenate(list(ids.values()))), np.arange(len(data.y)))
            assert np.bincount(data.y[ids["train"]], minlength=int(data.y.max()) + 1).min() > 0
            path = target / f"fixed_3way_split_fold{f}.npz"
            if path.exists():
                with np.load(path) as existing:
                    for role in ROLES:
                        np.testing.assert_array_equal(existing[role + "_ids"], ids[role])
            else:
                raise FileNotFoundError(path)
            partitions.append((path, ids))
    np.testing.assert_array_equal(np.sort(np.concatenate([ids["test"] for _, ids in partitions])), np.arange(len(data.y)))
    return partitions


def build_graph(coords, k, inputs):
    if k == 8:
        return inputs.graph(coords)
    near = NearestNeighbors(n_neighbors=k).fit(coords).kneighbors(coords, return_distance=False)
    src = np.repeat(np.arange(len(coords)), k)
    g = paired.dgl.add_self_loop(paired.dgl.graph((src, near.ravel()), num_nodes=len(coords)))
    source, target = g.edges()
    xy = torch.tensor(coords, dtype=torch.float32)
    g.ndata["coord"] = xy
    delta = xy[target] - xy[source]
    g.edata["geo"] = torch.cat([delta, torch.norm(delta, dim=1, keepdim=True)], dim=1)
    return g


def fit(data, split, fold, tag, model_type, model_name, x, y, graph, k, classes, threads):
    path, ids = split
    folder = HERE / "sensitivity" / tag / data.dataset / model_name / f"fold{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    summary = folder / "summary.json"
    checkpoint = folder / "checkpoint.pth"
    predictions = folder / "predictions.csv.gz"
    state = folder / "training_state.pth"
    rng_file = folder / "end_rng.pt"
    if summary.is_file():
        old = json.loads(summary.read_text())
        assert old["checkpoint_sha256"] == paired.digest(checkpoint)
        assert old["prediction_sha256"] == paired.digest(predictions)
        assert old["source_split_sha256"] == paired.digest(path)
        print("VERIFIED EXISTING", tag, data.dataset, model_name, fold, flush=True)
        torch.set_rng_state(torch.load(rng_file, map_location="cpu", weights_only=True))
        return
    train, val, test = (ids[role] for role in ROLES)
    c = len(classes)
    counts = {role: np.bincount(data.y[ids[role]], minlength=c) for role in ROLES}
    assert counts["train"].min() > 0
    weights = len(train) / (c * counts["train"].astype(np.float64))
    w = torch.tensor(weights, dtype=torch.float32)
    spatial = model_name == "SAMNet"
    model = model_type(x.shape[1], 64, c, 4, .3) if spatial else model_type(x.shape[1], 64, c, .3)
    opt = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.0001)
    init = initial_hash(model)
    if fold == 0:
        anchor = ROOT.parents[1] / "results/fit_records/core/main" / data.dataset / model_name / "fold0/summary.json"
        assert json.loads(anchor.read_text())["initial_model_sha256"] == init
    config = dict(dataset=data.dataset, model=model_name, fold=fold, tag=tag, k=k, seed=42,
                  policy="train_only", weight_source="train_labels_only",
                  source_split_sha256=paired.digest(path), split_counts={r: len(ids[r]) for r in ROLES},
                  split_class_counts={r: counts[r].tolist() for r in ROLES}, class_names=classes,
                  class_weights=weights.tolist(), class_counts=counts["train"].tolist(),
                  initialization="seed42_continuous_fold_stream_per_setting", initial_model_sha256=init,
                  lr=.005, weight_decay=.0001, clip_norm=5., schedule="constant",
                  epochs_limit=100, validation_patience=50, checkpoint_selection="first highest validation Macro F1",
                  graph_nodes=len(y), graph_edges=graph.e if spatial else 0,
                  batch_size=8192 if spatial else None, compact_node_projection=spatial,
                  threads=threads, device="cpu", torch=str(torch.__version__), dgl=paired.dgl.__version__)
    config_path = folder / "config.json"
    if config_path.exists():
        old = json.loads(config_path.read_text())
        assert {k:v for k,v in old.items() if k != "threads"} == {k:v for k,v in config.items() if k != "threads"}
    atomic_json(config, config_path)
    batches = [graph.batches(ids[r], 8192) for r in ROLES] if spatial else None
    history, best, best_epoch, best_state, start = [], -1., -1, None, 0
    if state.is_file():
        saved = torch.load(state, map_location="cpu", weights_only=True)
        assert saved["initial_model_sha256"] == init
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        history, best, best_epoch, best_state = (saved[k] for k in ("history", "best", "best_epoch", "best_state"))
        start = 100 if saved["epoch"] - best_epoch >= 50 else saved["epoch"] + 1
    print("TRAIN", data.dataset, tag, model_name, fold, "epoch", start, flush=True)
    for epoch in range(start, 100):
        tick = time.monotonic()
        if spatial:
            loss, train_pred = paired.spatial_train_epoch(model, x, y, batches[0], graph, w, opt)
            val_pred = paired.spatial_eval(model, x, batches[1])
        else:
            loss, train_pred = paired.baseline_train_epoch(model, x, y, train, w, opt)
            val_pred = paired.baseline_eval(model, x, val)
        assert np.isfinite(loss)
        tm = paired.scores(data.y[train], train_pred)
        vm = paired.scores(data.y[val], val_pred)
        if vm["macro_f1"] > best:
            best, best_epoch = float(vm["macro_f1"]), epoch
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        history.append(dict(epoch=epoch, loss=loss, best_epoch=best_epoch, seconds=time.monotonic()-tick,
                            **{"train_"+m:float(v) for m,v in tm.items()}, **{"val_"+m:float(v) for m,v in vm.items()}))
        if epoch % 5 == 4 or epoch == 99 or epoch - best_epoch >= 50:
            atomic_save(dict(initial_model_sha256=init, model=model.state_dict(), optimizer=opt.state_dict(),
                             history=history, rng=torch.get_rng_state(), best=best, best_epoch=best_epoch,
                             best_state=best_state, epoch=epoch), state)
            pd.DataFrame(history).to_csv(folder / "training.csv", index=False)
            print(data.dataset, tag, model_name, fold, epoch, "best", best_epoch, "sec", round(history[-1]["seconds"], 2), flush=True)
        if epoch - best_epoch >= 50:
            break
    assert best_state is not None
    atomic_save(torch.get_rng_state(), rng_file)
    atomic_save(best_state, checkpoint)
    model.load_state_dict(best_state)
    pred = paired.spatial_eval(model, x, batches[2]) if spatial else paired.baseline_eval(model, x, test)
    pd.DataFrame(dict(row_id=test, cell_id=data.ids[test], y_true=data.y[test], prediction=pred)).to_csv(
        predictions, index=False, compression={"method":"gzip", "mtime":0})
    result = dict(**config, best_validation_macro_f1=best, best_epoch=best_epoch, last_epoch=history[-1]["epoch"],
                  elapsed_seconds=sum(row["seconds"] for row in history), test_metrics=paired.scores(data.y[test], pred),
                  prediction_sha256=paired.digest(predictions), checkpoint_sha256=paired.digest(checkpoint))
    atomic_json(result, summary)
    print("COMPLETED", data.dataset, tag, model_name, fold, result["test_metrics"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", choices=paired.DATASETS, required=True)
    parser.add_argument("--tag", choices=tuple(OFFSETS) + ("K4","K8","K12","K16","K24"), required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    k = 8 if args.tag in OFFSETS else int(args.tag[1:])
    if args.tag not in OFFSETS:
        assert k in KS[args.dataset]
    HERE.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    os.environ.update(SCST_SPLIT_OUT=str(HERE / ".runtime"), SCST_GEOMETRY_PERTURBATION="none", SCST_SGMP_MODE="full")
    sys.path.insert(0, str(args.package / "analysis/benchmark"))
    import inputs
    sys.path.insert(0, str(args.package / "samnet"))
    import graph as graph_module
    from ablations.SGMPNet_Gate import SGMPNet_G
    from ablations.Baseline import BaselineNet
    paired.COMPACT = True
    paired.preflight_oracle(SGMPNet_G)
    data = inputs.load_input(args.dataset, args.data_root)
    data.dataset = args.dataset
    x, y = torch.from_numpy(data.x), torch.from_numpy(data.y)
    classes = json.loads((args.package / "results/fit_records/core/main" / args.dataset / "SAMNet/fold0/summary.json").read_text())["class_names"]
    assert len(classes) == int(data.y.max()) + 1
    splits = freeze_partitions(data, inputs, graph_module, args.tag)
    if args.check_only:
        print("Verified", args.dataset, args.tag, [len(ids["test"]) for _,ids in splits], flush=True)
        return
    models = [("SAMNet", SGMPNet_G)]
    if args.tag in OFFSETS:
        models.insert(0, ("Baseline", BaselineNet))
    for name, model_type in models:
        graph = paired.IncomingGraph(build_graph(data.coords_norm, k, inputs)) if name == "SAMNet" else None
        if graph is not None:
            assert graph.e == (k+1)*len(data.y)
        paired.seed_all(42)
        for f, split in enumerate(splits):
            fit(data, split, f, args.tag, model_type, name, x, y, graph, k, classes, args.threads)
            gc.collect()
    print("DONE", args.dataset, args.tag, flush=True)


if __name__ == "__main__":
    main()
