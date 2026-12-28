"""Train the original comparison models or explicit SGMP ablations with fold-local weights."""
import argparse
import gc
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import train_paired as paired

HERE = Path(__file__).resolve().parent
COMPARATORS = ("GraphSAGE", "GAT", "MoNet", "GATv2")
ABLATIONS = ("No_spatial_attention", "No_geometry_gate", "No_residual", "Edge_shuffle")
PRIMARY = ("Breast_Rep1", "Breast_Sample2", "Lung", "Brain_Alzheimers", "Brain_Glioblastoma", "Kidney", "Pancreas")
MODES = {"No_spatial_attention":"no_spatial_attention", "No_geometry_gate":"no_geo_gate", "No_residual":"no_residual", "Edge_shuffle":"full"}


def atomic_save(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def atomic_json(value, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def initial_hash(model):
    return hashlib.sha256(b"".join(v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest()


def comparator_epoch(model, data, labels, indices, weights, optimizer):
    model.train()
    optimizer.zero_grad()
    logits = model(data)["logits"][indices]
    loss = F.cross_entropy(logits, labels[indices], weight=weights)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    optimizer.step()
    return loss.detach().item(), logits.detach().argmax(1).numpy()


@torch.no_grad()
def comparator_predict(model, data, indices):
    model.eval()
    return model(data)["logits"][indices].argmax(1).numpy()


def train_fold(args, inputs, d, label_names, model_type, model_name, data, graph, x, y, fold, indices, start_rng, batches):
    directory = args.output / d.dataset / model_name / f"fold{fold}"
    directory.mkdir(parents=True, exist_ok=True)
    summary_path = directory / "summary.json"
    checkpoint = directory / "checkpoint.pth"
    prediction_path = directory / "predictions.csv.gz"
    resume_path = directory / "training_state.pth"
    rng_path = directory / "end_rng.pt"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        assert summary["prediction_sha256"] == paired.digest(prediction_path)
        assert summary["checkpoint_sha256"] == paired.digest(checkpoint)
        print("VERIFIED EXISTING", d.dataset, model_name, fold, flush=True)
        return torch.load(rng_path, map_location="cpu", weights_only=True)

    train, val, test = (indices[role] for role in ("train", "val", "test"))
    c = len(label_names)
    counts = np.bincount(d.y[train], minlength=c)
    assert len(counts) == c and counts.min() > 0
    class_weights = len(train)/(c * counts.astype(np.float64))
    weights = torch.as_tensor(class_weights, dtype=torch.float32)
    is_ablation = model_name in ABLATIONS
    torch.set_rng_state(start_rng.clone())
    model = model_type(x.shape[1], 64, c, num_heads=4, dropout=.3)
    model_hash = initial_hash(model)
    if is_ablation:
        recovery = json.loads((HERE/"historical_rng"/f"{d.dataset}_rng_recovery.json").read_text())
        assert model_hash == recovery[fold]["init_sha256"], (d.dataset, model_name, fold, "initialization mismatch")
    elif model_name == "GAT" and d.dataset == "MERFISH_Lung" and fold == 0:
        # The previous missing-fold recovery used this exact initial seed and source model.
        assert torch.equal(start_rng, torch.Generator().manual_seed(42).get_state())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.0001)
    manifest = dict(dataset=d.dataset, model=model_name, fold=fold, policy="train_only", seed=42,
        initialization=("matched_original_full_SAMNet_fold" if is_ablation else "original_seed42_continuous_model_fold_stream"),
        initial_model_sha256=model_hash, class_weights=class_weights.tolist(), class_counts=counts.tolist(),
        class_names=label_names, weight_source="train_labels_only", split_counts={k:len(v) for k,v in indices.items()},
        split_class_counts={k:np.bincount(d.y[v],minlength=c).tolist() for k,v in indices.items()},
        source_split_sha256=paired.digest(inputs.RESULTS/"splits"/d.dataset/f"fixed_3way_split_fold{fold}.npz"),
        graph_nodes=len(y), graph_edges=data.g1.num_edges(), k=8, optimizer="AdamW", lr=.005,
        weight_decay=.0001, clip_norm=5., schedule="constant", epochs_limit=100,
        validation_patience=50, checkpoint_selection="first highest validation Macro F1", device="cpu",
        threads=args.threads, torch=torch.__version__, dgl=paired.dgl.__version__,
        implementation="equivalent_destination_batches" if is_ablation else "original_DGL_model_full_graph",
        perturbation="seed42_permutation_of_edge_geometry_rows_with_fixed_connectivity" if model_name=="Edge_shuffle" else "none",
        geometry_sha256=hashlib.sha256(data.g1.edata["geo"].numpy().tobytes()).hexdigest(),
        compact_node_projection=paired.COMPACT if is_ablation else None)
    config = directory/"config.json"
    if config.exists():
        old = json.loads(config.read_text())
        # Thread assignment may change on a later CPU resume. All model and data
        # conditions, weights, and initialization must still agree exactly.
        assert {k:v for k,v in old.items() if k!="threads"} == {k:v for k,v in manifest.items() if k!="threads"}, (directory,"protocol differs")
    atomic_json(manifest, config)
    start = 0
    history = []
    best = -1.
    best_epoch = -1
    best_state = None
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        assert saved["initial_model_sha256"] == model_hash
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        history = saved["history"]
        best, best_epoch, best_state = saved["best"], saved["best_epoch"], saved["best_state"]
        start = 100 if saved["epoch"]-best_epoch>=50 else saved["epoch"] + 1
        print("RESUMED", d.dataset, model_name, fold, "at epoch", start, flush=True)
    else:
        print("START", d.dataset, model_name, fold, "train weights", class_weights.round(4).tolist(), flush=True)

    wall_start = time.monotonic()
    epoch = start - 1
    for epoch in range(start, 100):
        tick = time.monotonic()
        if is_ablation:
            loss, train_pred = paired.spatial_train_epoch(model,x,y,batches[0],graph,weights,optimizer)
            val_pred = paired.spatial_eval(model,x,batches[1])
        else:
            loss, train_pred = comparator_epoch(model,data,y,train,weights,optimizer)
            val_pred = comparator_predict(model,data,val)
        assert np.isfinite(loss), (d.dataset,model_name,fold,epoch,"nonfinite loss")
        tm = paired.scores(d.y[train],train_pred)
        vm = paired.scores(d.y[val],val_pred)
        if vm["macro_f1"] > best:
            best, best_epoch = float(vm["macro_f1"]), epoch
            best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
        history.append(dict(epoch=epoch,loss=loss,**{"train_"+k:float(v) for k,v in tm.items()},
            **{"val_"+k:float(v) for k,v in vm.items()},best_epoch=best_epoch,seconds=time.monotonic()-tick))
        pd.DataFrame(history).to_csv(directory/"training.csv",index=False)
        if epoch%5==0 or epoch==99:
            print(f"{d.dataset} {model_name} fold={fold} epoch={epoch} loss={loss:.4f} valMF1={best:.4f} best={best_epoch} sec={history[-1]['seconds']:.2f}",flush=True)
        if epoch%5==4 or epoch==99 or epoch-best_epoch>=50:
            atomic_save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),
                history=history,best=best,best_epoch=best_epoch,best_state=best_state,epoch=epoch,
                initial_model_sha256=model_hash), resume_path)
        if epoch-best_epoch>=50:
            break
    assert best_state is not None and len(history)>0
    end_rng = torch.get_rng_state().clone()
    atomic_save(best_state, checkpoint)
    model.load_state_dict(best_state)
    prediction = paired.spatial_eval(model,x,batches[2]) if is_ablation else comparator_predict(model,data,test)
    assert len(prediction)==len(test)
    pd.DataFrame(dict(row_id=test,cell_id=d.ids[test],y_true=d.y[test],prediction=prediction)).to_csv(
        prediction_path,index=False,compression={"method":"gzip","mtime":0})
    atomic_save(end_rng,rng_path)
    summary = {**manifest,"best_validation_macro_f1":best,"best_epoch":best_epoch,"last_epoch":history[-1]["epoch"],
        "elapsed_seconds":sum(row["seconds"] for row in history),"test_metrics":paired.scores(d.y[test],prediction),
        "checkpoint_sha256":paired.digest(checkpoint),"prediction_sha256":paired.digest(prediction_path)}
    atomic_json(summary,summary_path)
    print("COMPLETED",d.dataset,model_name,fold,summary["test_metrics"],"run seconds",round(time.monotonic()-wall_start,2),flush=True)
    return end_rng


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package",type=Path,required=True)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=HERE.parents[1]/"output/training/additional_models")
    parser.add_argument("--dataset",choices=paired.DATASETS,nargs="+",required=True)
    parser.add_argument("--model",choices=COMPARATORS+ABLATIONS,nargs="+",required=True)
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--use-recorded-settings",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True,exist_ok=True)
    os.environ["SCST_SPLIT_OUT"]=str(args.output/".runtime")
    os.environ["SCST_GEOMETRY_PERTURBATION"]="none"
    os.environ["SCST_SGMP_MODE"]="full"
    sys.path.insert(0,str(args.package/"analysis/benchmark"))
    import inputs
    sys.path.insert(0,str(args.package/"samnet"))
    from ablations.GraphSAGE import GraphSAGE_Expr
    from ablations.GAT import GAT_Expr
    from ablations.GeometricBaselines import MoNet_Expr,GATv2_Expr
    from ablations.SGMPNet_Gate import SGMPNet_G
    from models.sgmp import sgmp_gate
    models={"GraphSAGE":GraphSAGE_Expr,"GAT":GAT_Expr,"MoNet":MoNet_Expr,"GATv2":GATv2_Expr}
    models.update({name:SGMPNet_G for name in ABLATIONS})
    if any(m in ABLATIONS for m in args.model):
        assert all(m in ABLATIONS for m in args.model) and all(ds in PRIMARY for ds in args.dataset)
    for ds in args.dataset:
        print("LOAD",ds,flush=True)
        d=inputs.load_input(ds,args.data_root)
        d.dataset=ds
        x,y=torch.from_numpy(d.x),torch.from_numpy(d.y)
        annotation="GSM9049384_MERFISH_cell_annotation.csv.gz" if ds=="MERFISH_Lung" else f"{paired.ANNOTATIONS[ds]}_cell_type_annotation_high_confidence.csv.gz"
        labels=pd.read_csv(args.package/"data/annotations"/annotation,dtype={"cell_id":str},usecols=["cell_id","cell_type"])
        aligned=pd.DataFrame({"cell_id":d.ids,"code":d.y}).merge(labels,on="cell_id",validate="one_to_one")
        grouped=aligned.groupby("code").cell_type.unique()
        assert len(aligned)==len(d.ids) and all(len(v)==1 for v in grouped)
        names=[v[0] for v in grouped]
        base_graph=inputs.graph(d.coords_norm)
        original_geometry=base_graph.edata["geo"].clone()
        splits=[inputs.split(ds,k) for k in range(5)]
        for model_name in args.model:
            is_ablation=model_name in ABLATIONS
            if args.use_recorded_settings:
                stage="ablation" if is_ablation else "comparison"
                file=args.package/"results/fit_records"/stage/"main"/ds/model_name/"fold0/summary.json"
                args.threads=int(json.loads(file.read_text())["threads"])
                torch.set_num_threads(args.threads)
            if is_ablation:
                paired.SGMP_MODE=MODES[model_name]
                sgmp_gate.SGMP_MODE=MODES[model_name]
                paired.COMPACT=True
                paired.preflight_oracle(SGMPNet_G,shuffle_geometry=model_name=="Edge_shuffle")
                base_graph.edata["geo"]=original_geometry
                if model_name=="Edge_shuffle":
                    perm=torch.randperm(len(original_geometry),generator=torch.Generator().manual_seed(42))
                    base_graph.edata["geo"]=original_geometry[perm]
                    assert torch.equal(original_geometry[perm],base_graph.edata["geo"])
                graph=paired.IncomingGraph(base_graph)
            else:
                graph=None
                base_graph.edata["geo"]=original_geometry
            data=SimpleNamespace(g1=base_graph,node_feature=x)
            paired.seed_all(42)
            for fold,indices in enumerate(splits):
                assert np.array_equal(np.sort(np.concatenate(list(indices.values()))),np.arange(len(y)))
                if is_ablation:
                    start_rng=torch.load(HERE/"historical_rng"/f"{ds}_fold{fold}_rng.pt",map_location="cpu",weights_only=True)
                    batches=tuple(graph.batches(indices[k],8192) for k in ("train","val","test"))
                else:
                    start_rng=torch.get_rng_state().clone()
                    batches=None
                end_rng=train_fold(args,inputs,d,names,models[model_name],model_name,data,graph,x,y,fold,indices,start_rng,batches)
                torch.set_rng_state(end_rng)
                del batches
                gc.collect()
            del graph,data
        del x,y,d,base_graph,original_geometry
        gc.collect()
    print("ALL REQUESTED ADDITIONAL RUNS COMPLETE",args.model,args.dataset,flush=True)


if __name__=="__main__":
    main()
