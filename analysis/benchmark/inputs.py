"""Reconstruct the exact published main-grid cohort from provider expression files."""
from pathlib import Path
from types import SimpleNamespace
import gzip
from zipfile import ZipFile
import tarfile
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/"results"
XENIUM = {
    "Breast_Rep1": "Xenium_FFPE_Human_Breast_Cancer_Rep1/outs",
    "Breast_Sample2": "Xenium_V1_FFPE_Preview_Human_Breast_Cancer_Sample_2_outs",
    "Lung": "Xenium_V1_humanLung_Cancer_FFPE/outs",
    "Brain_Alzheimers": "Xenium_V1_FFPE_Human_Brain_Alzheimers_With_Addon/outs",
    "Brain_Glioblastoma": "Xenium_V1_FFPE_Human_Brain_Glioblastoma_With_Addon_outs",
    "Kidney": "Xenium_V1_hKidney_cancer_section_outs",
    "Pancreas": "Xenium_V1_human_Pancreas_FFPE_outs",
    "Skin": "Xenium_Prime_Human_Skin_FFPE_outs",
}
DATASETS = (*XENIUM, "MERFISH_Lung")
PREFIX = "GSM9049384_Lung_Adenocarcinoma_TMA1_MERFISH_cellpose"

def checkpoint_bytes(dataset, model, fold):
    archive=ROOT/"release_assets/core_checkpoints.zip"
    if not archive.is_file():
        raise FileNotFoundError(f"Download core_checkpoints.zip into {archive.parent}; see RELEASE_ASSETS.md.")
    member=f"{dataset}/checkpoint_{model}_fold{fold}.pth"
    with ZipFile(archive) as z:
        return z.read(member)

def anchor(dataset):
    frames=[pd.read_csv(RESULTS/"predictions"/dataset/f"fold{k}.csv.gz",
                       dtype={"cell_id":str},usecols=["row_id","cell_id","y_true"]) for k in range(5)]
    a=pd.concat(frames,ignore_index=True).sort_values("row_id")
    assert a.cell_id.is_unique
    np.testing.assert_array_equal(a.row_id,np.arange(len(a)))
    return a

def load_input(dataset, data_root=ROOT/"data", *, normalize=True):
    """Return raw counts or main-grid standardised inputs, preserving cell order."""
    a=anchor(dataset)
    ids=a.cell_id.to_numpy()
    y=a.y_true.to_numpy(dtype=np.int64)
    data_root=Path(data_root)
    if dataset=="MERFISH_Lung":
        with tarfile.open(data_root/"GSE299886_RAW.tar") as archive:
            with gzip.open(archive.extractfile(PREFIX+"_cell_metadata.csv.gz"),"rt") as f:
                meta=pd.read_csv(f,dtype={"EntityID":str})
            with gzip.open(archive.extractfile(PREFIX+"_cell_by_gene.csv.gz"),"rt") as f:
                exp=pd.read_csv(f,dtype={"cell":str})
        common=meta[["EntityID","center_x","center_y","transcript_count"]].rename(columns={"EntityID":"cell"})
        common=common.merge(exp[["cell"]],on="cell",validate="one_to_one")
        common=common.loc[common.transcript_count>0]
        full=exp.set_index("cell").loc[common.cell]
        fullcoords=common[["center_x","center_y"]].to_numpy()
        rows=full.index.get_indexer(ids)
        assert (rows>=0).all()
        coords=fullcoords[rows]
        genes=full.columns.to_numpy()
        if normalize:
            # Original MERFISH preprocessing fits both scalers before label filtering.
            raw=full.to_numpy(dtype=np.float32); np.log1p(raw,out=raw)
            centre=raw.mean(axis=0); scale=raw.std(axis=0)+1e-8
            x=raw[rows].copy(); x-=centre; x/=scale
            norm=(coords-fullcoords.mean(axis=0))/(fullcoords.std(axis=0)+1e-8)
        else:
            x=csr_matrix(full.loc[ids].to_numpy(dtype=np.float32));norm=None
    else:
        import scanpy as sc
        base=data_root/XENIUM[dataset]
        raw=sc.read_10x_h5(base/"cell_feature_matrix.h5")
        raw.var_names_make_unique()
        raw.obs_names=raw.obs_names.astype(str).str.strip()
        assert raw.obs_names.is_unique and all(s in raw.obs_names for s in ids)
        raw=raw[ids.tolist()]
        genes=raw.var_names.to_numpy()
        metadata=pd.read_csv(base/"cells.csv.gz",dtype={"cell_id":str}).set_index("cell_id",verify_integrity=True)
        coords=metadata.loc[ids,["x_centroid","y_centroid"]].to_numpy()
        if normalize:
            x=raw.X.toarray().astype(np.float32,copy=False)
            np.log1p(x,out=x);centre=x.mean(axis=0);scale=x.std(axis=0)+1e-8
            x-=centre;x/=scale
            norm=(coords-coords.mean(axis=0))/(coords.std(axis=0)+1e-8)
        else:
            x=csr_matrix(raw.X);norm=None
    assert len(ids)==len(y)==len(coords) and np.isfinite(coords).all()
    return SimpleNamespace(x=x,coords=coords,coords_norm=norm,ids=ids,y=y,genes=genes)

def graph(coords):
    import torch
    import dgl
    near=NearestNeighbors(n_neighbors=8).fit(coords).kneighbors(coords,return_distance=False)
    src=np.repeat(np.arange(len(coords)),8)
    g=dgl.add_self_loop(dgl.graph((src,near.ravel()),num_nodes=len(coords)))
    s,t=g.edges()
    xy=torch.tensor(coords,dtype=torch.float32)
    g.ndata["coord"]=xy
    delta=xy[t]-xy[s]
    g.edata["geo"]=torch.cat([delta,torch.norm(delta,dim=1,keepdim=True)],dim=1)
    return g

def split(dataset, fold):
    path=RESULTS/"splits"/dataset/f"fixed_3way_split_fold{fold}.npz"
    with np.load(path) as f:
        values={name:np.sort(f[name+"_ids"]).astype(np.int64) for name in ("train","val","test")}
    assert len(np.unique(np.concatenate(list(values.values()))))==sum(len(x) for x in values.values())
    a=pd.read_csv(RESULTS/"predictions"/dataset/f"fold{fold}.csv.gz",dtype={"cell_id":str})
    np.testing.assert_array_equal(values["test"],a.row_id.to_numpy())
    return values

