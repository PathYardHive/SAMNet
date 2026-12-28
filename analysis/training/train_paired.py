"""Paired five-fold class-weight control on the frozen manuscript cohorts.

The original model layers, fixed indices, preprocessing, learning rate,
seed, dropout, optimizer, clipping, and validation checkpoint selection are
retained. Class weights are estimated only from the active training fold.
For one-layer SGMP, incoming edges are processed in receiver batches and
gradients are accumulated before one optimizer step per epoch. The three
full-graph dropout masks preserve the original sampling sizes and order.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import io
import json
import os
import random
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import dgl
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

HERE=Path(__file__).resolve().parent
ANNOTATIONS={"Breast_Rep1":"breast","Breast_Sample2":"breast2","Lung":"lung","Brain_Alzheimers":"brain","Brain_Glioblastoma":"brain2","Kidney":"kidney","Pancreas":"pancreas","Skin":"skin","MERFISH_Lung":None}
DATASETS=tuple(ANNOTATIONS)
POLICIES=("train_only",)
AGGREGATION="index_add"
COMPACT=False
SGMP_MODE="full"

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    dgl.seed(seed); dgl.random.seed(seed)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def scores(y,p):
    return dict(acc=accuracy_score(y,p),macro_f1=f1_score(y,p,average="macro",zero_division=0),
                weighted_f1=f1_score(y,p,average="weighted",zero_division=0))

class IncomingGraph:
    """An exact destination-wise partition of the frozen directed DGL graph."""
    def __init__(self,g):
        s,t=g.edges()
        self.s=s
        self.t=t
        self.geo=g.edata["geo"]
        self.n=g.num_nodes()
        self.e=g.num_edges()
        order=torch.argsort(t,stable=True)
        counts=torch.bincount(t,minlength=self.n)
        self.order=order
        self.ptr=np.concatenate(([0],np.cumsum(counts.numpy())))
        assert self.ptr[-1]==self.e and np.all(np.diff(self.ptr)>0)

    def batches(self,indices,batch_size):
        batches=[]
        for ids in torch.as_tensor(np.asarray(indices),dtype=torch.long).split(batch_size):
            arr=ids.numpy()
            lengths=torch.from_numpy((self.ptr[arr+1]-self.ptr[arr]).copy())
            starts=self.ptr[arr]
            local=np.repeat(np.arange(len(arr),dtype=np.int64),lengths.numpy())
            offs=np.arange(int(lengths.sum()))-np.repeat(np.cumsum(lengths.numpy())-lengths.numpy(),lengths.numpy())
            eids=self.order[torch.from_numpy(starts[local]+offs)]
            receivers=torch.from_numpy(local)
            src=self.s[eids]
            geo=self.geo[eids]
            # The two self-loop occurrences have exactly identical geometry.
            # Evaluate that repeated triplet once, then use its original edge multiplicity.
            zero=(geo==0).all(1)
            if bool(zero.any()):
                nonzero=torch.where(~zero)[0]
                unique_geo=torch.cat([geo[nonzero],torch.zeros((1,3),dtype=geo.dtype)],dim=0)
                inverse=torch.full((len(geo),),len(nonzero),dtype=torch.long)
                inverse[nonzero]=torch.arange(len(nonzero))
            else:
                unique_geo=geo
                inverse=None
            assert torch.equal(self.t[eids],ids[receivers])
            nodes=torch.unique(torch.cat([ids,src]),sorted=True)
            local_ids=torch.searchsorted(nodes,ids)
            local_src=torch.searchsorted(nodes,src)
            batches.append((ids,eids,src,receivers,lengths,unique_geo,inverse,nodes,local_ids,local_src))
        return batches

def project(model,x):
    layer=model.sgmp_gate
    h0=model.encoder(x)["H_0"]
    wh=layer.input_proj(h0).reshape(-1,layer.num_heads,layer.head_dim)
    expr=layer.expr_gate(wh.flatten(1)).reshape_as(wh)
    a=layer.expression_attention.attn.weight
    # Algebraic expansion of Linear(concat(Wh_source, Wh_destination)).
    source=F.linear(wh,a[:,:layer.head_dim]).squeeze(-1)
    destination=F.linear(wh,a[:,layer.head_dim:]).squeeze(-1)
    return h0,wh,expr,source,destination

def masks(g,heads=4,width=64,p=.3):
    return (F.dropout(torch.ones((g.e,heads)),p=.1,training=True),
            F.dropout(torch.ones((g.n,width)),p=p,training=True),
            F.dropout(torch.ones((g.n,width)),p=p,training=True))

def receiver_logits(model,projected,batch,drop=None,compact=False):
    h0,wh,expr,source,destination=projected
    ids,eids,src,receivers,lengths,geo,inverse,nodes,local_ids,local_src=batch
    pids,psrc=(local_ids,local_src) if compact else (ids,src)
    layer=model.sgmp_gate
    emb=layer.geometry_encoder(geo)
    exp=F.leaky_relu(source[psrc]+destination[pids][receivers],negative_slope=.2)
    if SGMP_MODE=="no_spatial_attention":
        e=exp
    else:
        spat=layer.spatial_attention(emb)
        if inverse is not None:spat=spat[inverse]
        e=exp+torch.sigmoid(layer.beta).view(1,-1)*spat
    # Softmax is grouped over all incoming edge instances, including both self edges.
    mx=torch.segment_reduce(e.detach(),"max",lengths=lengths)
    z=torch.exp(e-mx[receivers])
    alpha=z/torch.segment_reduce(z,"sum",lengths=lengths)[receivers]
    if drop is not None:alpha=alpha*drop[0][eids]
    if SGMP_MODE=="no_geo_gate":
        gated=(torch.sigmoid(expr)*wh)[psrc]
    else:
        gategeo=layer.geo_gate(emb).reshape(-1,layer.num_heads,layer.head_dim)
        if inverse is not None:gategeo=gategeo[inverse]
        gated=torch.sigmoid(gategeo+expr[psrc])*wh[psrc]
    msg=gated*alpha.unsqueeze(-1)
    if AGGREGATION=="segment":
        aggregated=torch.segment_reduce(msg,"sum",lengths=lengths)
    else:
        # The indexed sum is the same incoming-message reduction; this CPU
        # kernel avoids a slower generic segment-reduction backward.
        aggregated=torch.zeros((len(ids),layer.num_heads,layer.head_dim),dtype=msg.dtype).index_add_(0,receivers,msg)
    hl=layer.out_proj(aggregated.flatten(1))
    hl=layer.activation(layer.norm(hl if SGMP_MODE=="no_residual" else layer.lambda_res*hl+h0[pids]))
    if drop is not None:hl=hl*drop[1][ids]
    clf=model.classifier.classifier
    hidden=clf[1](clf[0](hl))
    if drop is not None:hidden=hidden*drop[2][ids]
    return clf[3](hidden)

def compact_spatial_train_epoch(model,x,y,batches,graph,weights,opt):
    model.train()
    opt.zero_grad()
    drop=masks(graph)
    denom=weights[y[torch.cat([b[0] for b in batches])]].sum()
    losses=[]; predictions=[]
    for b in batches:
        ids=b[0]
        projected=project(model,x[b[7]])
        logits=receiver_logits(model,projected,b,drop,compact=True)
        loss=F.cross_entropy(logits,y[ids],weight=weights,reduction="sum")/denom
        loss.backward()
        losses.append(float(loss.detach()))
        predictions.append(logits.detach().argmax(1))
    torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
    opt.step()
    return sum(losses),torch.cat(predictions).numpy()

def spatial_train_epoch(model,x,y,batches,graph,weights,opt):
    if COMPACT:
        return compact_spatial_train_epoch(model,x,y,batches,graph,weights,opt)
    model.train()
    opt.zero_grad()
    orig=project(model,x)
    leaves=tuple(a.detach().requires_grad_(True) for a in orig)
    drop=masks(graph)
    denom=weights[y[torch.cat([b[0] for b in batches])]].sum()
    losses=[]; predictions=[]
    for b in batches:
        ids=b[0]
        logits=receiver_logits(model,leaves,b,drop)
        loss=F.cross_entropy(logits,y[ids],weight=weights,reduction="sum")/denom
        loss.backward()
        losses.append(float(loss.detach()))
        predictions.append(logits.detach().argmax(1))
    # Removing the residual eliminates the direct contribution of h0. Its
    # gradient still flows through the projected expression tensors.
    active = [(a, leaf.grad) for a, leaf in zip(orig, leaves) if leaf.grad is not None]
    torch.autograd.backward(tuple(a for a, _ in active), tuple(grad for _, grad in active))
    torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
    opt.step()
    return sum(losses),torch.cat(predictions).numpy()

@torch.no_grad()
def spatial_eval(model,x,batches):
    model.eval()
    projected=project(model,x)
    return torch.cat([receiver_logits(model,projected,b).argmax(1) for b in batches]).numpy()

def baseline_train_epoch(model,x,y,indices,weights,opt):
    model.train()
    opt.zero_grad()
    logits=model(SimpleNamespace(node_feature=x))["logits"][indices]
    loss=F.cross_entropy(logits,y[indices],weight=weights)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
    opt.step()
    return float(loss.detach()),logits.detach().argmax(1).numpy()

@torch.no_grad()
def baseline_eval(model,x,indices):
    model.eval()
    return model(SimpleNamespace(node_feature=x))["logits"][indices].argmax(1).numpy()

def preflight_oracle(model_class, shuffle_geometry=False):
    """Verify the batched CPU expression/gradient/dropout path on a complete graph."""
    from copy import deepcopy
    seed_all(13)
    n=130; f=24
    x=torch.randn(n,f)
    xy=torch.randn(n,2)
    dist=torch.cdist(xy,xy)
    near=dist.topk(8,largest=False).indices
    graph=dgl.add_self_loop(dgl.graph((torch.arange(n).repeat_interleave(8),near.flatten()),num_nodes=n))
    s,t=graph.edges()
    delta=xy[t]-xy[s]
    graph.edata["geo"]=torch.cat([delta,delta.norm(dim=1,keepdim=True)],1)
    if shuffle_geometry:
        permutation=torch.randperm(graph.num_edges(),generator=torch.Generator().manual_seed(42))
        graph.edata["geo"]=graph.edata["geo"][permutation]
    incoming=IncomingGraph(graph)
    a=model_class(f,64,4,4,.3)
    b=deepcopy(a)
    ids=np.sort(np.random.default_rng(21).choice(n,size=92,replace=False))
    batches=incoming.batches(ids,23)
    y=torch.arange(n)%4
    weights=torch.tensor([1.,.7,1.4,2.])
    a.eval();b.eval()
    with torch.no_grad():
        reference=a(SimpleNamespace(g1=graph,node_feature=x))["logits"][ids]
        alternative=torch.cat([receiver_logits(b,project(b,x),batch) for batch in batches])
    torch.testing.assert_close(alternative,reference,atol=4e-6,rtol=2e-5)
    # Verify stochastic logits, RNG consumption and gradient accumulation.
    a.train();b.train()
    rng=torch.get_rng_state()
    ref=a(SimpleNamespace(g1=graph,node_feature=x))["logits"][ids]
    ref_loss=F.cross_entropy(ref,y[ids],weight=weights)
    ref_loss.backward()
    end=torch.get_rng_state()
    torch.set_rng_state(rng)
    orig=project(b,x)
    leaves=tuple(v.detach().requires_grad_(True) for v in orig)
    drop=masks(incoming)
    denom=weights[y[ids]].sum()
    z=[]
    for batch in batches:
        pred=receiver_logits(b,leaves,batch,drop)
        z.append(pred.detach())
        (F.cross_entropy(pred,y[batch[0]],weight=weights,reduction="sum")/denom).backward()
    active = [(a, leaf.grad) for a, leaf in zip(orig, leaves) if leaf.grad is not None]
    torch.autograd.backward(tuple(a for a, _ in active), tuple(grad for _, grad in active))
    torch.testing.assert_close(torch.cat(z),ref,atol=5e-6,rtol=3e-5)
    assert torch.equal(end,torch.get_rng_state()),"Dropout RNG consumption differs from original"
    maxerror=0.
    for (name,pa),(_,pb) in zip(a.named_parameters(),b.named_parameters()):
        if pa.grad is None:
            assert pb.grad is None,name
            continue
        torch.testing.assert_close(pa.grad,pb.grad,atol=1e-5,rtol=2e-4,msg=lambda msg: f"{name}: {msg}")
        maxerror=max(maxerror,float((pa.grad-pb.grad).abs().max()))
    c=deepcopy(a); c.zero_grad(); c.train()
    torch.set_rng_state(rng)
    drop=masks(incoming)
    z=[]
    for batch in batches:
        pred=receiver_logits(c,project(c,x[batch[7]]),batch,drop,compact=True)
        z.append(pred.detach())
        (F.cross_entropy(pred,y[batch[0]],weight=weights,reduction="sum")/denom).backward()
    torch.testing.assert_close(torch.cat(z),ref,atol=5e-6,rtol=3e-5)
    assert torch.equal(end,torch.get_rng_state())
    for (name,pa),(_,pc) in zip(a.named_parameters(),c.named_parameters()):
        if pa.grad is None:
            assert pc.grad is None,name
            continue
        torch.testing.assert_close(pa.grad,pc.grad,atol=1e-5,rtol=2e-4,msg=lambda msg:f"Compact {name}: {msg}")
        maxerror=max(maxerror,float((pa.grad-pc.grad).abs().max()))
    print(f"Oracle passed: full and compact projection, evaluation, masked-dropout training logits, gradients and RNG state; maximum parameter-gradient difference {maxerror:.3g}",flush=True)

def train_fold(args,inputs,data,graph,x,y,fold,indices,policy,fold_dir,start_rng,classes,batches=None):
    from ablations.Baseline import BaselineNet
    from ablations.SGMPNet_Gate import SGMPNet_G
    fold_dir.mkdir(parents=True,exist_ok=True)
    summary=fold_dir/"summary.json"
    if summary.exists() and (fold_dir/"predictions.csv.gz").exists() and (fold_dir/"end_rng.pt").exists():
        print(f"Verified existing run {data.dataset} {args.model} fold {fold} {policy}",flush=True)
        return torch.load(fold_dir/"end_rng.pt",weights_only=True)
    torch.set_rng_state(start_rng.clone())
    nclasses=len(classes)
    spatial=args.model=="SAMNet"
    model=SGMPNet_G(x.shape[1],64,nclasses,4,.3) if spatial else BaselineNet(x.shape[1],64,nclasses,.3)
    init_hash=hashlib.sha256(b"".join(v.detach().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    if args.historical_rng is not None and spatial:
        ref=json.loads((args.historical_rng/f"{data.dataset}_rng_recovery.json").read_text())
        assert init_hash==ref[fold]["init_sha256"], "Historical fold initialization does not match"
    optimizer=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.0001)
    train, val, test=[indices[k] for k in ("train","val","test")]
    # Only the strict condition estimates weights from the training set.
    weight_y=y[train].numpy()
    w=compute_class_weight(class_weight="balanced",classes=np.arange(nclasses),y=weight_y)
    weights=torch.tensor(w,dtype=torch.float32)
    counts={name:np.bincount(y[indices[name]].numpy(),minlength=nclasses).tolist() for name in ("train","val","test")}
    manifest=dict(dataset=data.dataset,model=args.model,fold=fold,policy=policy,seed=42,initial_model_sha256=init_hash,
                  graph_nodes=len(y),graph_edges=(graph.e if spatial else 0),epochs_limit=args.epochs,validation_patience=args.patience,
                  lr=.005,weight_decay=.0001,clip_norm=5.,schedule="constant",class_weights=w.tolist(),class_names=classes,
                  class_counts={k:int(v) for k,v in zip(classes,np.bincount(weight_y,minlength=nclasses))},
                  split_counts={k:len(v) for k,v in indices.items()},split_class_counts=counts,
                  source_split_sha256=digest(inputs.RESULTS/"splits"/data.dataset/f"fixed_3way_split_fold{fold}.npz"),
                  device="cpu",torch=torch.__version__,dgl=dgl.__version__,threads=args.threads,batch_size=args.batch_size if spatial else None,aggregation_kernel=AGGREGATION if spatial else None,compact_node_projection=COMPACT if spatial else None)
    (fold_dir/"config.json").write_text(json.dumps(manifest,indent=2))
    if spatial:
        tb,vb,eb=batches
    best=-1.;best_epoch=-1
    history=[]; started=time.monotonic()
    cp=fold_dir/"checkpoint.pth"
    for epoch in range(args.epochs):
        tick=time.monotonic()
        if spatial:
            loss,pred=spatial_train_epoch(model,x,y,tb,graph,weights,optimizer)
            valpred=spatial_eval(model,x,vb)
        else:
            loss,pred=baseline_train_epoch(model,x,y,train,weights,optimizer)
            valpred=baseline_eval(model,x,val)
        if not np.isfinite(loss):raise RuntimeError("Nonfinite training loss")
        vm=scores(y[val].numpy(),valpred)
        tm=scores(y[train].numpy(),pred)
        if vm["macro_f1"]>best:
            best=vm["macro_f1"];best_epoch=epoch
            torch.save(model.state_dict(),cp)
        history.append(dict(epoch=epoch,loss=loss,**{"train_"+k:v for k,v in tm.items()},
                            **{"val_"+k:v for k,v in vm.items()},best_epoch=best_epoch,seconds=time.monotonic()-tick))
        pd.DataFrame(history).to_csv(fold_dir/"training.csv",index=False)
        if epoch%5==0 or epoch==args.epochs-1:
            print(f"{data.dataset} {args.model} fold={fold} {policy} epoch={epoch} loss={loss:.4f} valMF1={vm['macro_f1']:.4f} best={best_epoch}:{best:.4f} sec={history[-1]['seconds']:.2f}",flush=True)
        if epoch-best_epoch>=args.patience:break
    end_rng=torch.get_rng_state().clone()
    model.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True))
    prediction=spatial_eval(model,x,eb) if spatial else baseline_eval(model,x,test)
    predpath=fold_dir/"predictions.csv.gz"
    pd.DataFrame(dict(row_id=test,cell_id=data.ids[test],y_true=data.y[test],prediction=prediction)).to_csv(predpath,index=False,compression={"method":"gzip","mtime":0})
    torch.save(end_rng,fold_dir/"end_rng.pt")
    result={**manifest,"best_validation_macro_f1":best,"best_epoch":best_epoch,"last_epoch":epoch,
            "elapsed_seconds":time.monotonic()-started,"test_metrics":scores(data.y[test],prediction),
            "checkpoint_sha256":digest(cp),"prediction_sha256":digest(predpath)}
    tmp=summary.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2));tmp.replace(summary)
    print("COMPLETED",data.dataset,args.model,fold,policy,result["test_metrics"],flush=True)
    return end_rng

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package",type=Path,required=True)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=HERE.parents[1]/"output/training/core")
    parser.add_argument("--dataset",choices=DATASETS,nargs="+",default=list(DATASETS))
    parser.add_argument("--model",choices=("Baseline","SAMNet"),required=True)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--batch-size",type=int,default=8192)
    parser.add_argument("--epochs",type=int,default=100)
    parser.add_argument("--patience",type=int,default=50)
    parser.add_argument("--oracle-only",action="store_true")
    parser.add_argument("--compact",action="store_true")
    parser.add_argument("--aggregation",choices=("index_add","segment"),default="index_add")
    parser.add_argument("--policy",choices=POLICIES,nargs="+",default=list(POLICIES))
    parser.add_argument("--use-recorded-settings",action="store_true",help="Use the recorded CPU and receiver batch settings per fold")
    parser.add_argument("--historical-rng",type=Path,help="Use the verified fold-initialization states.")
    parser.add_argument("--fold",type=int,choices=range(5),nargs="+",default=list(range(5)))
    args=parser.parse_args()
    global AGGREGATION,COMPACT
    AGGREGATION=args.aggregation; COMPACT=args.compact
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True,exist_ok=True)
    os.environ["SCST_SPLIT_OUT"]=str(args.output/".runtime")
    os.environ["SCST_SGMP_MODE"]="full"
    os.environ["SCST_GEOMETRY_PERTURBATION"]="none"
    sys.path.insert(0,str(args.package/"analysis/benchmark"))
    import inputs
    sys.path.insert(0,str(args.package/"samnet"))
    from ablations.SGMPNet_Gate import SGMPNet_G
    if args.model=="SAMNet":
        preflight_oracle(SGMPNet_G)
    if args.oracle_only:return
    settings = pd.read_csv(HERE/"fit_settings.csv").set_index(["dataset","model","fold"]) if args.use_recorded_settings else None
    if args.use_recorded_settings and args.model=="SAMNet" and args.historical_rng is None:
        args.historical_rng=HERE/"historical_rng"
    for ds in args.dataset:
        print("Loading exact main-grid cohort",ds,flush=True)
        d=inputs.load_input(ds,args.data_root)
        d.dataset=ds
        x=torch.from_numpy(d.x)
        y=torch.from_numpy(d.y)
        annfile="GSM9049384_MERFISH_cell_annotation.csv.gz" if ds=="MERFISH_Lung" else f"{ANNOTATIONS[ds]}_cell_type_annotation_high_confidence.csv.gz"
        ann=pd.read_csv(args.package/"data/annotations"/annfile,dtype={"cell_id":str},usecols=["cell_id","cell_type"])
        merged=pd.DataFrame({"cell_id":d.ids,"code":d.y}).merge(ann,on="cell_id",validate="one_to_one")
        cls=merged.groupby("code").cell_type.unique()
        assert len(merged)==len(d.ids) and all(len(v)==1 for v in cls)
        classes=[v[0] for v in cls]
        g0=inputs.graph(d.coords_norm) if args.model=="SAMNet" else None
        graph=IncomingGraph(g0) if g0 is not None else None
        if graph is not None and (args.package/"release_assets/core_checkpoints.zip").is_file():
            model=SGMPNet_G(x.shape[1],64,len(classes),4,.3)
            model.load_state_dict(torch.load(io.BytesIO(inputs.checkpoint_bytes(ds,"sgmp_G",0)),map_location="cpu",weights_only=True))
            held=inputs.split(ds,0)["test"]
            expected=pd.read_csv(inputs.RESULTS/"predictions"/ds/"fold0.csv.gz").SAMNet.to_numpy()
            pred=spatial_eval(model,x,graph.batches(held,args.batch_size))
            mismatches=int((pred!=expected).sum())
            print(f"Existing checkpoint {ds}: {mismatches}/{len(pred)} prediction disagreements using equivalent CPU implementation.",flush=True)
            if mismatches:
                model.eval()
                with torch.no_grad():
                    direct=model(SimpleNamespace(g1=g0,node_feature=x))["logits"][held].argmax(1).numpy()
                assert np.array_equal(pred,direct),"Equivalent implementation differs from native checkpoint inference"
            del model
        seed_all(42)
        for fold in args.fold:
            if settings is not None:
                row=settings.loc[ds,args.model,fold]
                args.threads=int(row.threads)
                torch.set_num_threads(args.threads)
                if args.model=="SAMNet":
                    args.batch_size=int(row.batch_size)
                    COMPACT=bool(row.compact) if pd.notna(row.compact) else False
                    AGGREGATION="index_add" if pd.isna(row.aggregation) else row.aggregation
            indices=inputs.split(ds,fold)
            assert np.array_equal(np.sort(np.concatenate(list(indices.values()))),np.arange(len(y)))
            assert np.bincount(d.y[indices["train"]],minlength=len(classes)).min()>0
            if graph is not None:
                batches=tuple(graph.batches(indices[k],args.batch_size) for k in ("train","val","test"))
            else:batches=None
            if args.historical_rng is not None and args.model=="SAMNet":
                start_rng=torch.load(args.historical_rng/f"{ds}_fold{fold}_rng.pt",map_location="cpu",weights_only=True)
            else:
                start_rng=torch.get_rng_state().clone()
            for policy in args.policy:
                fold_dir=args.output/ds/args.model/policy/f"fold{fold}"
                end_rng=train_fold(args,inputs,d,graph,x,y,fold,indices,policy,fold_dir,start_rng,classes,batches)
                torch.set_rng_state(end_rng)
            if batches is not None:del batches
        del graph,g0,x,y,d
    print("ALL REQUESTED RUNS COMPLETE",args.model,flush=True)

if __name__=="__main__":
    main()

