from pathlib import Path
import numpy as np
import pandas as pd
import json
base=Path(__file__).resolve().parent/"results"
archive=Path(__file__).resolve().parent/"inputs"
cells=pd.read_csv(base/'boundary_cells.csv.gz')
raw=pd.read_csv(base/'focus_interface_contrasts.csv')
out=[]
for ds,interface in [('Lung','Tumor-Stroma'),('Breast_Sample2','Tumor-Immune')]:
    co=pd.concat([pd.read_csv(archive/ds/'boundary'/f'boundary_info_fold{i}.csv.gz',usecols=['x_centroid','y_centroid']) for i in range(5)])
    xy=co.to_numpy()
    g=(8*(xy-xy.min(axis=0))/np.maximum(np.ptp(xy,axis=0),1e-8)).astype(int).clip(0,7)
    occupied=np.unique(g[:,0]*8+g[:,1])
    subset=cells.loc[cells.dataset.eq(ds)].copy()
    subset['focal']=subset.interface.eq(interface)
    subset['change']=(subset.reference_label.eq(subset.samnet_label).astype(int)-subset.reference_label.eq(subset.baseline_label).astype(int))
    n=subset.groupby(['reference_label','focal']).size().unstack(fill_value=0)
    common=n.index[(n>=50).all(axis=1)].tolist()
    weights=n.loc[common,True].to_numpy()/n.loc[common,True].sum()
    draws=np.random.default_rng(20261214).multinomial(len(occupied),np.full(len(occupied),1/len(occupied)),size=5000)
    count=np.zeros((len(occupied),2,len(common)))
    net=np.zeros_like(count)
    for j,focal in enumerate([True,False]):
        for k,cls in enumerate(common):
            group=subset.loc[subset.focal.eq(focal)&subset.reference_label.eq(cls)].groupby('spatial_block').change.agg(['size','sum']).reindex(occupied,fill_value=0)
            count[:,j,k]=group['size']
            net[:,j,k]=group['sum']
    raw_count=np.zeros((len(occupied),2)); raw_net=np.zeros_like(raw_count)
    for j,focal in enumerate([True,False]):
        group=subset.loc[subset.focal.eq(focal)].groupby('spatial_block').change.agg(['size','sum']).reindex(occupied,fill_value=0)
        raw_count[:,j]=group['size'];raw_net[:,j]=group['sum']
    raw_boot=(draws@raw_net)/(draws@raw_count)
    raw_ci=np.percentile(100*(raw_boot[:,0]-raw_boot[:,1]),[2.5,97.5])
    row=raw.loc[raw.dataset.eq(ds)&raw.interface.eq(interface)&raw['subset'].eq('archived_interface')].iloc[0]
    np.testing.assert_allclose(raw_ci,[row.accuracy_delta_ci95_low_pp,row.accuracy_delta_ci95_high_pp],atol=1e-9,rtol=0)
    bc=np.einsum('rb,bgc->rgc',draws,count)
    bn=np.einsum('rb,bgc->rgc',draws,net)
    ok=(bc>0).all(axis=(1,2))
    boot=100*np.sum((bn[ok]/bc[ok])*weights,axis=2)
    ci=np.percentile(boot[:,0]-boot[:,1],[2.5,97.5])
    points=100*np.sum((net.sum(axis=0)/count.sum(axis=0))*weights,axis=1)
    out.append(dict(dataset=ds,interface=interface,n_occupied_blocks=len(occupied),reference_types=common,
                    focal_n=int(count[:,0,:].sum()),other_n=int(count[:,1,:].sum()),
                    weights=weights.tolist(),focal_delta=float(points[0]),other_delta=float(points[1]),contrast=float(points[0]-points[1]),
                    ci=ci.tolist(),valid_replicates=int(ok.sum()),attempted_replicates=5000,seed=20261214,
                    raw_ci=raw_ci.tolist()))
print(json.dumps(out,indent=2))
import argparse
parser=argparse.ArgumentParser(description="Cell-type-standardised boundary accuracy contrasts (Table S19)")
parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[2]/"output/S19_standardisation.json")
args=parser.parse_args()
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")

