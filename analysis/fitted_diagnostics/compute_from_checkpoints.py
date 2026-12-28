"""Recompute the fitted-model diagnostics from fixed main-grid checkpoints."""
import argparse, io
from pathlib import Path
import sys, hashlib, json, gc, gzip
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import dgl
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"benchmark"))
from inputs import ROOT as repo, load_input, graph, checkpoint_bytes
sys.path.insert(0,str(repo/"samnet"))
from ablations.SGMPNet_Gate import SGMPNet_G as model_cls
import plot_saved
from plot_saved import titles
ARCH=repo/"analysis/boundary_events/inputs"
CKPT=repo/"results/checkpoints"
audit=repo/"analysis/benchmark_provenance"
anchors=pd.read_csv(repo/"analysis/boundary_events/results/by_section.csv").set_index("dataset")
hashes={(ds,f["fold"]):f["checkpoint_sha256"] for ds in titles
        for f in json.loads((HERE/"inputs"/f"{ds}_diagnostics.json").read_text())["folds"]}

def load_fold_table(ds,fold,ids,y):
    fp=repo/'results/predictions'/ds/f'fold{fold}.csv.gz'
    bp=ARCH/ds/'boundary'/f'boundary_info_fold{fold}.csv.gz'
    pred=pd.read_csv(fp,dtype={'cell_id':str},usecols=["row_id","cell_id","y_true","Baseline","SAMNet"])
    b=pd.read_csv(bp,dtype={'cell_id':str})
    merged=pred.merge(b,on='cell_id',validate='one_to_one',how='inner')
    assert len(merged)==len(pred)==len(b)
    ids_index=merged.row_id.to_numpy(dtype=int)
    np.testing.assert_array_equal(ids[ids_index],merged.cell_id.to_numpy())
    np.testing.assert_array_equal(y[ids_index],merged.y_true.to_numpy())
    mask=merged.boundary.astype(str).str.lower().map({'0':False,'1':True,'false':False,'true':True})
    assert mask.notna().all()
    np.testing.assert_array_equal(mask,merged.heterogeneity>=anchors.loc[ds,'threshold'])
    return merged.assign(is_boundary=mask,fold=fold),fp,bp

def diagnostics(ds):
    d=load_input(ds,args.data_root)
    x, norm_coords, ids, y=d.x,d.coords_norm,d.ids,d.y
    full=graph(norm_coords)
    src,dst=full.edges(); node=torch.from_numpy(x)
    sources,targets=src.numpy(),dst.numpy()
    frames=[]; edges_dist=[]; edges_attn=[]; fold_records=[]; self_count=0
    for k in range(5):
        fold, fp,bp=load_fold_table(ds,k,ids,y)
        sel=fold.row_id.to_numpy(dtype=int)
        checkpoint=checkpoint_bytes(ds,'sgmp_G',k)
        digest=hashlib.sha256(checkpoint).hexdigest()
        expected_hash=hashes.get((ds,k))
        if expected_hash is not None:assert digest==expected_hash,(ds,k,digest,expected_hash)
        m=model_cls(x.shape[1],64,int(y.max())+1,4,.3)
        m.load_state_dict(torch.load(io.BytesIO(checkpoint),map_location='cpu',weights_only=True),strict=True)
        m.eval()
        # A single SGMP layer only needs the complete incoming edge set of each
        # held-out destination. Keeping all original nodes preserves source input.
        heldout=np.zeros(len(x),dtype=bool);heldout[sel]=True
        eid=np.flatnonzero(heldout[targets])
        g=dgl.edge_subgraph(full,torch.from_numpy(eid),relabel_nodes=False)
        inf=SimpleNamespace(g1=g,node_feature=node)
        with torch.no_grad():
            out=m(inf)
            prob=torch.softmax(out['logits'][sel],dim=1)
            conf,pred=prob.max(1)
            attn=out['attention'].mean(dim=1).cpu().numpy().reshape(-1)
            gate=out['gate_values'].mean(dim=(1,2)).cpu().numpy().reshape(-1)
        pred=pred.cpu().numpy();conf=conf.cpu().numpy()
        # The archived full-graph prediction is the independent validation of
        # identical held-out forward behaviour.
        expected=fold.SAMNet.to_numpy()
        disagree=int((pred!=expected).sum())
        if disagree:
            print('Retry full graph',ds,k,'edge-restricted mismatches',disagree,flush=True)
            del out,g,inf,gate,attn;gc.collect()
            with torch.no_grad():
                out=m(SimpleNamespace(g1=full,node_feature=node))
                prob=torch.softmax(out['logits'][sel],dim=1)
                conf,pred=prob.max(1)
                attn=out['attention'][eid].mean(1).cpu().numpy().reshape(-1)
                gate=out['gate_values'][eid].mean(dim=(1,2)).cpu().numpy().reshape(-1)
            pred=pred.cpu().numpy();conf=conf.cpu().numpy()
            s,t=sources[eid],targets[eid]
            distances=full.edata['geo'][eid,2].numpy()
            used='full graph'
        else:
            gs,gt=g.edges();s,t=gs.numpy(),gt.numpy()
            distances=g.edata['geo'][:,2].numpy()
            used='complete incoming-edge subset'
            assert np.array_equal(s,sources[eid]) and np.array_equal(t,targets[eid])
        np.testing.assert_array_equal(pred,expected,err_msg=f'{ds}/fold{k} checkpoint versus verified archive')
        assert np.isfinite(conf).all() and np.isfinite(gate).all() and np.isfinite(attn).all()
        sums=np.bincount(t,weights=gate,minlength=len(x));ct=np.bincount(t,minlength=len(x))
        assert (ct[sel]>0).all()
        fold['confidence']=conf;fold['gate_mean']=sums[sel]/ct[sel]
        frames.append(fold[['cell_id','fold','row_id','y_true','Baseline','SAMNet','x_centroid','y_centroid','heterogeneity','is_boundary','confidence','gate_mean']])
        valid=s!=t
        self_count+=int((~valid).sum())
        edges_dist.append(distances[valid].copy())
        edges_attn.append(attn[valid].copy())
        fold_records.append(dict(fold=k,n=len(fold),edge_instances=len(t),self_instances=int((~valid).sum()),prediction_mismatches=0,method=used,
                                 checkpoint_sha256=digest,expected_inventory_hash=expected_hash,prediction_sha256=hashlib.sha256(fp.read_bytes()).hexdigest(),
                                 boundary_sha256=hashlib.sha256(gzip.decompress(bp.read_bytes())).hexdigest()))
        print(ds,'fold',k,'n',len(fold),'edges',len(t),'exact predictions',flush=True)
        del m,out,gate,attn,prob
        if used!='full graph':del g,inf
        gc.collect()
    df=pd.concat(frames,ignore_index=True).sort_values('row_id')
    assert len(df)==len(x) and df.cell_id.is_unique and df.is_boundary.sum()==anchors.loc[ds,'n_boundary']
    assert np.array_equal(df.row_id,np.arange(len(x)))
    df['event']=np.select([df.Baseline.ne(df.y_true)&df.SAMNet.eq(df.y_true),df.Baseline.eq(df.y_true)&df.SAMNet.ne(df.y_true),
                            df.Baseline.ne(df.y_true)&df.SAMNet.ne(df.y_true)],['corrected','new_error','both_wrong'],default='both_correct')
    counts=df.loc[df.is_boundary,'event'].value_counts()
    for name,col in [('corrected','corrected'),('new_error','new_errors'),('both_wrong','both_wrong'),('both_correct','both_correct')]:
        assert counts[name]==int(anchors.loc[ds,col]),(ds,name,counts[name])
    dist=np.concatenate(edges_dist); attn=np.concatenate(edges_attn)
    assert len(dist)+self_count==9*len(df)
    rho=float(spearmanr(dist,attn).statistic)
    rng=np.random.default_rng(42)
    idx=rng.choice(len(dist),size=min(15000,len(dist)),replace=False)
    np.savez_compressed(ROOT/f'{ds}_nonself_attention.npz',distance=dist,attention=attn,plot_indices=idx)
    df.to_csv(ROOT/f'{ds}_diagnostics.csv.gz',index=False)
    record=dict(dataset=ds,n=len(df),boundary_n=int(df.is_boundary.sum()),interior_n=int((~df.is_boundary).sum()),
                gate_boundary_mean=float(df.loc[df.is_boundary,'gate_mean'].mean()),gate_interior_mean=float(df.loc[~df.is_boundary,'gate_mean'].mean()),
                gate_boundary_median=float(df.loc[df.is_boundary,'gate_mean'].median()),gate_interior_median=float(df.loc[~df.is_boundary,'gate_mean'].median()),
                confidence_mean=float(df.confidence.mean()), nonself_edges=len(dist),self_edges=self_count,distinct_node_zero_distance=int((dist==0).sum()),
                rho=rho,plot_edges=len(idx),paired_counts={str(k):int(v) for k,v in counts.items()},folds=fold_records)
    (ROOT/f'{ds}_diagnostics.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    plot_saved.plot(ds,df,dist,attn,idx,record)
    del full,x,node,df,dist,attn;gc.collect()
    print(ds,'completed',record['gate_boundary_mean'],record['gate_interior_mean'],rho,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=list(titles),nargs="+",default=list(titles))
    parser.add_argument("--data-root",type=Path,default=repo/"data")
    parser.add_argument("--output",type=Path,default=repo/"output/diagnostics_refit")
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    ROOT=args.output
    ROOT.mkdir(parents=True,exist_ok=True)
    plot_saved.OUT=ROOT/"figures"
    plot_saved.OUT.mkdir(exist_ok=True)
    for ds in args.dataset:
        diagnostics(ds)
