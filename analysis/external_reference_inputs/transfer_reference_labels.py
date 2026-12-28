"""Panel-matched external scRNA reference transfer, no target labels or spatial smoothing."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import pandas as pd,numpy as np,anndata as ad,json,sys,hashlib
from scipy.stats import rankdata
from sklearn.metrics import accuracy_score,f1_score
import argparse
P=Path(__file__).resolve().parent
ROOT=P.parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--counts-dir",type=Path,default=ROOT/"output/external_counts")
parser.add_argument("--reference-dir",type=Path,default=ROOT/"local_reference_data/panel_refs")
parser.add_argument("--output",type=Path,default=ROOT/"output/reference_transfer")
parser.add_argument("--dataset",nargs="+")
args=parser.parse_args()
O=args.counts_dir
D=args.output
D.mkdir(parents=True,exist_ok=True)
proto={'method':'Within-panel normalized external single-cell expression averaged per source sample and mapped lineage; Spearman correlation; class score 80th percentile across sample profiles; no fine-tuning','normalization_reference':'Each reference cell scaled to panel total 10000; average abundance per sample/lineage; rank across common genes','normalization_query':'Rank raw target counts across exactly the same common genes (library scalar does not affect ranks)','primary':{'score':0.2,'margin':0.05,'detected_shared_genes':10},'strict':{'score':0.3,'margin':0.1,'detected_shared_genes':10},'thresholds':'Heuristic and not calibrated error probabilities; chosen before direct-reference target scores','reference_assessment':'Leave an entire reference sample/group out; no target labels used; this is expression-reference internal validation, not biological truth','spatial_coordinates_used':False,'query_clustering_or_majority_vote':False,'target_labels_or_model_predictions_used':False,'brain_neurons':'Reference only supports a neuronal program; does not distinguish GABAergic/glutamatergic','brain_glia':'Program labels do not establish non-malignancy in GBM','kidney_pancreas':'Immune subtypes merged; only broad lineages, no renal tumor or PDAC state validation','skin':'Metastatic melanoma reference lacks keratinocytes and healthy melanocytes; direct score is a disease-reference sensitivity analysis, not whole-skin truth'}
(D/'transfer_protocol.json').write_text(json.dumps(proto,indent=2))
proto['brain_glia_primary_resolution']='Glial_program: astroglial/OPC/oligodendroglial pooled; external reference OPCs occur only in AB_S8, with zero leave-group-out recall. Granular stage1 diagnostics retained.'
(D/'transfer_protocol.json').write_text(json.dumps(proto,indent=2))
def normalized_rank(x):
 r=rankdata(x,axis=1).astype(np.float32);r-=r.mean(axis=1,keepdims=True);return r/np.maximum(np.linalg.norm(r,axis=1,keepdims=True),1e-10)
def predict(x,profiles,clabels,classes):
 corr=normalized_rank(x)@normalized_rank(profiles).T
 return np.stack([np.quantile(corr[:,clabels==c],.8,axis=1) if (clabels==c).any() else np.full(len(x),-1.) for c in classes],axis=1)
out={}
path=D/'transfer_audit.json'
if path.exists():out=json.loads(path.read_text())
for f in sorted(args.reference_dir.glob('*_GSE*.npz')):
 if args.dataset and not any(f.name.startswith(ds+'_GSE') for ds in args.dataset):continue
 if f.name.endswith('_scores.npz'):continue
 ds=f.name.split('_GSE')[0];source='GSE'+f.stem.split('_GSE')[1]
 print('DIRECT TRANSFER',ds,source,flush=True);r=np.load(f);x=r['expression'];genes=r['genes'];lab=r['labels'];groups=r['groups'];classes=np.unique(lab)
 if ds.startswith('Brain_'):
  # External reference diagnostic: all 18 OPCs are from AB_S8; leave-group-out
  # OPC recall is zero. Use the manuscript's broad glial program for primary
  # validation. Fine-grained stage1 results are retained separately.
  lab=np.where(np.isin(lab,['Astroglial_program','OPC_program','Oligodendroglial_program']),'Glial_program',lab);classes=np.unique(lab)
  proto['brain_glia_primary_resolution']='Glial_program: astroglial/OPC/oligodendroglial pooled; justified by external reference-only single-group OPC support. Granular diagnostic retained.'
  (D/'transfer_protocol.json').write_text(json.dumps(proto,indent=2))
 xn=x/np.maximum(x.sum(axis=1,keepdims=True),1e-10)*10000
 profiles=[];pl=[];pg=[];pn=[]
 for g in np.unique(groups):
  for c in classes:
   m=(groups==g)&(lab==c)
   if m.any():profiles.append(xn[m].mean(axis=0));pl.append(c);pg.append(g);pn.append(int(m.sum()))
 profiles=np.stack(profiles);pl=np.array(pl);pg=np.array(pg)
 loo=np.empty(len(x),dtype=object)
 for g in np.unique(groups):
  test=groups==g;train=pg!=g
  scores=predict(x[test],profiles[train],pl[train],classes);loo[test]=classes[scores.argmax(axis=1)]
 looacc=accuracy_score(lab,loo);loof1=f1_score(lab,loo,labels=classes,average='macro',zero_division=0)
 pd.crosstab(pd.Series(lab,name='reference_label'),pd.Series(loo,name='held_out_group_prediction')).to_csv(D/f'{ds}_{source}_reference_holdout_crosstab.csv')
 a=ad.read_h5ad(O/f'{ds}_raw_counts.h5ad');assert set(genes)<=set(a.var_names);q=a[:,genes].X
 scores=[]
 for start in range(0,a.n_obs,2000):scores.append(predict(q[start:start+2000].toarray(),profiles,pl,classes))
 scores=np.vstack(scores);ix=np.argsort(scores,axis=1);top=scores[np.arange(a.n_obs),ix[:,-1]];margin=top-scores[np.arange(a.n_obs),ix[:,-2]]
 df=pd.DataFrame({'cell_id':a.obs_names,'external_lineage':classes[ix[:,-1]],'score':top,'margin':margin,'detected_shared_genes':np.asarray((q>0).sum(axis=1)).ravel()})
 df.to_csv(D/f'{ds}_direct_labels.csv.gz',index=False);np.savez_compressed(D/f'{ds}_direct_scores.npz',scores=scores,lineages=classes)
 pd.DataFrame({'sample':pg,'lineage':pl,'reference_cells':pn}).to_csv(D/f'{ds}_reference_profiles.csv',index=False)
 info={'source':source,'reference_cells':len(x),'reference_samples_or_groups':len(np.unique(groups)),'reference_profiles':len(profiles),'reference_lineages':classes.tolist(),'shared_genes':len(genes),'panel_genes':a.n_vars,'shared_gene_names':genes.tolist(),'reference_group_holdout_accuracy_pct':100*looacc,'reference_group_holdout_macro_f1_pct':100*loof1,'input_panel_reference_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'primary_accepted_cells':int(((top>=.2)&(margin>=.05)&(df.detected_shared_genes>=10)).sum()),'n_target_cells':a.n_obs}
 out[ds]=info;path.write_text(json.dumps(out,indent=2));print(json.dumps({ds:{k:v for k,v in info.items() if k!='shared_gene_names'}}),flush=True)
