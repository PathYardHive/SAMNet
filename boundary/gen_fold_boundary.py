"""gen_fold_boundary.py
Follows the detect_boundary.py logic: KNN is computed once globally and each fold only slices the arrays
"""
import sys
from pathlib import Path
cur_file = Path(__file__).resolve()
scst_root = cur_file.parent.parent
net_root = scst_root / "samnet"
if str(scst_root) not in sys.path:
    sys.path.insert(0, str(scst_root))
if str(net_root) not in sys.path:
    sys.path.insert(0, str(net_root))

import numpy as np
import pandas as pd
from collections import Counter
from sklearn.neighbors import NearestNeighbors
from samnet.preprocess import XeniumPreprocessor

# ========= config ========
DATASET_NAME = "Lung"  # "Breast_Sample2" / "Brain_Alzheimers" / "Lung_MERFISH" / "Pancreas_Xenium" / "Kidney"
MASK_ROOT = Path("./kfold_npz") / DATASET_NAME
NPZ_TPL = "fixed_3way_split_fold{fold}.npz"
OUT_BOUNDARY_ROOT = Path("./boundary/results_5fold") / DATASET_NAME / "boundary"
OUT_BOUNDARY_ROOT.mkdir(parents=True, exist_ok=True)
K = 8
THRESHOLD = 0.625

# adapt the SUPER_LABEL mapping to the dataset
SUPER_LABEL = {
            "Lung_Adenocarcinoma": "Tumor",
            "Lung_Cancer_Proliferating": "Tumor",

            "CAF": "Stroma",
            "Endothelial": "Stroma",
            "Vascular_Smooth_Muscle": "Stroma",

            "Macrophage": "Immune",
            "CD4_T": "Immune",
            "B_Cell": "Immune",
            "Plasma_Cell": "Immune",
            "Dendritic_Cell": "Immune",
            "Mast_Cell": "Immune",

            "Bronchial_Epithelium": "Epithelial",
            "Alveolar_Epithelium": "Epithelial"
        }

def global_compute_full_boundary(dataset):
    """
    whole section: KNN, boundary, heterogeneity and interface are computed only once
    input: a fully-built XeniumPreprocessor object
    return: full_df, full_boundary_mask, full_heterogeneity, full_interface
    """
    full_df = dataset.cells_filtered.reset_index(drop=True)
    # ---- take the coordinates from cells_filtered (x/y centroid), not from dataset.pos ----
    coords = full_df[["x_centroid", "y_centroid"]].values.astype(np.float32)
    raw_celltype = full_df["cell_type"].values
    super_labels = pd.Series(raw_celltype).map(SUPER_LABEL).fillna("Unknown").values

    print(f"Global full cells count: {len(full_df)}")

    # global KNN
    print("Global build KNN (K=8) ...")
    nbrs = NearestNeighbors(n_neighbors=K+1, algorithm="kd_tree", metric="euclidean", n_jobs=-1)
    nbrs.fit(coords)
    _, indices = nbrs.kneighbors(coords)
    neighbor_idx = indices[:, 1:]

    # heterogeneity
    center_labels = super_labels
    neighbor_labels = super_labels[neighbor_idx]
    different = (neighbor_labels != center_labels[:, None])
    full_heterogeneity = different.mean(axis=1)

    # boundary mask
    full_boundary_mask = (full_heterogeneity >= THRESHOLD)

    # interface
    full_interface = []
    for i in range(len(full_df)):
        c_label = super_labels[i]
        neigh_lab = super_labels[neighbor_idx[i]]
        cnt = Counter(neigh_lab)
        if not full_boundary_mask[i]:
            full_interface.append("Internal")
            continue
        cnt.pop(c_label, None)
        if len(cnt) == 0:
            full_interface.append("Internal")
            continue
        major = cnt.most_common(1)[0][0]
        pair = sorted([str(c_label), str(major)])
        full_interface.append(f"{pair[0]}-{pair[1]}")

    return full_df, full_boundary_mask, full_heterogeneity, full_interface

def generate_one_fold(fold, full_df, full_boundary_mask, full_heterogeneity, full_interface):
    npz_path = MASK_ROOT / NPZ_TPL.format(fold=fold)
    data = np.load(npz_path)
    test_ids = data["test_ids"]

    # slice the global arrays directly, do NOT recompute KNN
    sub_df = full_df.iloc[test_ids].copy()
    sub_df["boundary"] = full_boundary_mask[test_ids].astype(int)
    sub_df["heterogeneity"] = full_heterogeneity[test_ids]
    sub_df["interface"] = [full_interface[i] for i in test_ids]

    out_csv = OUT_BOUNDARY_ROOT / f"boundary_info_fold{fold}.csv"
    sub_df[["cell_id","x_centroid","y_centroid","boundary","heterogeneity","interface"]].to_csv(out_csv, index=False)
    print(f"fold {fold} -> {out_csv}, test cells={len(sub_df)}")
    return str(out_csv)

if __name__=="__main__":
    dataset = XeniumPreprocessor().load_data()
    # whole section, executed once
    full_df, full_boundary_mask, full_heterogeneity, full_interface = global_compute_full_boundary(dataset)
    # loop over folds and slice the arrays into per-fold boundary_info
    for fold in [0,1,2,3,4]:
        generate_one_fold(fold, full_df, full_boundary_mask, full_heterogeneity, full_interface)
    print("\nAll fold boundary_info_fold*.csv done.")
