import os
import numpy as np
import pandas as pd
import anndata as ad
from sklearn.preprocessing import LabelEncoder

# ====================== paths ======================
npz_dataset_root = "./kfold_npz/skin"
celltype_csv_path = "./external/scDeepSort/test/human/human_skin_celltype.csv"
data_csv_path = "./external/scDeepSort/test/human/human_skin_data.csv"
cells_csv_path = "./data/Xenium_Prime_Human_Skin_FFPE_outs/cells.csv.gz"
out_adata_root = "./anndata/Skin"

def main():
    os.makedirs(out_adata_root, exist_ok=True)

    print("Loading expression matrix data.csv (gene × cell) ...")
    # index_col=0: first column holds gene names; header=0: first row holds column names (cell_id)
    data_df_raw = pd.read_csv(data_csv_path, header=0, index_col=0)
    gene_names = data_df_raw.index.values
    cell_ids_expr = data_df_raw.columns.values  # cell ID order taken from the expression matrix
    # transpose to cells x genes
    expr_matrix = data_df_raw.T.values.astype(np.float32)
    n_cells, n_genes = expr_matrix.shape
    print(f"Expression matrix: n_cells={n_cells}, n_genes={n_genes}")

    print("\nLoading cells.csv (spatial coordinate) ...")
    cells_df = pd.read_csv(cells_csv_path)
    cells_df["cell_id"] = cells_df["cell_id"].astype(str)
    # align to the expression matrix cell order
    cells_ordered = cells_df.set_index("cell_id").loc[cell_ids_expr].reset_index()
    P_all = cells_ordered[["x_centroid", "y_centroid"]].values.astype(np.float32)
    print("Spatial coordinate loaded and aligned.")

    print("\nLoading celltype.csv ...")
    celltype_df = pd.read_csv(celltype_csv_path)
    celltype_df["cell"] = celltype_df["cell"].astype(str)
    # align to the expression matrix cell order
    celltype_ordered = celltype_df.set_index("cell").loc[cell_ids_expr].reset_index()
    # encode cell types as an integer label_code
    le = LabelEncoder()
    celltype_ordered["label_code"] = le.fit_transform(celltype_ordered["Cell_type"])
    y_all = celltype_ordered["label_code"].to_numpy(dtype=int)
    cell_type_all = celltype_ordered["Cell_type"].values
    print("Cell type aligned.")

    # loop over the 5 folds
    for fold_idx in range(5):
        npz_filename = f"fixed_3way_split_fold{fold_idx}.npz"
        npz_file = os.path.join(npz_dataset_root, npz_filename)
        print(f"\n==== Process fold {fold_idx}, file: {npz_file} ====")
        arch = np.load(npz_file, allow_pickle=True)
        train_ids = arch["train_ids"]
        val_ids = arch["val_ids"]
        test_ids = arch["test_ids"]

        # build the boolean masks
        train_mask = np.zeros(n_cells, dtype=bool)
        val_mask = np.zeros(n_cells, dtype=bool)
        test_mask = np.zeros(n_cells, dtype=bool)
        train_mask[train_ids] = True
        val_mask[val_ids] = True
        test_mask[test_ids] = True

        # assemble the AnnData object
        adata = ad.AnnData(expr_matrix.copy())
        adata.var["gene_name"] = gene_names
        adata.obsm["spatial"] = P_all.copy()

        adata.obs["cell_id"] = cell_ids_expr
        adata.obs["label_code"] = y_all
        adata.obs["cell_type"] = cell_type_all

        adata.obs["train_mask"] = train_mask
        adata.obs["val_mask"] = val_mask
        adata.obs["test_mask"] = test_mask

        out_h5ad = os.path.join(out_adata_root, f"fold_{fold_idx}.h5ad")
        adata.write_h5ad(out_h5ad)
        print(f"Saved h5ad: {out_h5ad}")
        print(f"  train={train_mask.sum()}, val={val_mask.sum()}, test={test_mask.sum()}")


if __name__ == "__main__":
    main()
