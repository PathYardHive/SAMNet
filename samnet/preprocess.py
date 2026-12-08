import numpy as np
import pandas as pd
import scanpy as sc
import tarfile
import gzip
import torch
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.decomposition import PCA
from dataclasses import dataclass
from config import *

@dataclass
class SpatialData:
    expr_norm: np.ndarray
    expr_pca: np.ndarray
    coords_norm: np.ndarray
    labels: torch.Tensor
    class_weights: torch.Tensor
    cells_filtered: pd.DataFrame
    n_cells: int
    n_classes: int
    gene_names: list
    cell_ids: list
    label_names: list

class XeniumPreprocessor:
    """
    Xenium data loading and preprocessing
    expr_norm      : normalised expression matrix (N,G)
    expr_pca       : PCA expression (N,P)
    coords_norm    : normalised coordinates (N,2)
    labels         : LongTensor (N,)
    class_weights  : Tensor (C,)
    cells_filtered : DataFrame
    n_cells
    n_classes
    """

    def __init__(self):

        self.expr_norm = None
        self.expr_pca = None
        self.coords_norm = None
        self.labels = None
        self.class_weights = None
        self.cells_filtered = None

        self.n_cells = None
        self.n_classes = None

    def load_data(self):
        print("Loading Xenium Dataset...")

        # 1. Read Files
        cells = pd.read_csv(CELLS_PATH)
        adata = sc.read_10x_h5(EXPR_PATH)
        adata.var_names_make_unique()
        anno_df = pd.read_csv(ANNOTATION_PATH)

        # 2. Alignment
        cells["cell_id"] = (cells["cell_id"].astype(str).str.strip())
        anno_df["cell_id"] = (anno_df["cell_id"].astype(str).str.strip())
        adata.obs_names = (adata.obs_names.astype(str).str.strip())

        self.cells_filtered = pd.merge(left=cells,right=anno_df[["cell_id", "cell_type"]],on="cell_id",how="inner")
        keep_ids = self.cells_filtered["cell_id"].unique()
        adata = adata[adata.obs_names.isin(keep_ids)]
        self.n_cells = len(self.cells_filtered)

        print(f"Original Cells : {len(cells)}")
        print(f"Labeled Cells  : {self.n_cells}")

        gene_names = adata.var_names.tolist()  # all genes
        cell_ids = self.cells_filtered["cell_id"].tolist()  # filtered cell IDs, one-to-one with expr_norm

        # 3. Expression
        expr = adata.X.toarray()
        expr_log = np.log1p(expr)
        expr_mean = expr_log.mean(axis=0)
        expr_std = expr_log.std(axis=0) + 1e-8
        self.expr_norm = (expr_log - expr_mean) / expr_std

        # 4. Coordinate (standardisation instead of min-max normalisation)
        coords = self.cells_filtered[["x_centroid", "y_centroid"]].values
        # coord_min = coords.min(axis=0)
        # coord_max = coords.max(axis=0)
        # self.coords_norm = (coords - coord_min) / (coord_max - coord_min + 1e-8)
        coord_mean = coords.mean(axis=0)
        coord_std = coords.std(axis=0) + 1e-8
        self.coords_norm = (coords - coord_mean) / coord_std

        # 5. Label Encoding
        le = LabelEncoder()
        self.labels = torch.tensor(le.fit_transform(self.cells_filtered["cell_type"]),dtype=torch.long)
        label_names = list(le.classes_)  # integer label -> cell type name
        self.n_classes = len(np.unique(self.labels.numpy()))

        class_weights = compute_class_weight(class_weight="balanced",classes=np.unique(self.labels.numpy()),y=self.labels.numpy())
        self.class_weights = torch.tensor(class_weights,dtype=torch.float32)

        # 6. PCA
        print("\nRunning PCA...")
        pca = PCA(n_components=PCA_DIM,random_state=SEED)
        self.expr_pca = pca.fit_transform(self.expr_norm)

        print(f"PCA Explained Variance = {pca.explained_variance_ratio_.sum():.4f}")
        print("\nCell Type Distribution")
        print(self.cells_filtered["cell_type"].value_counts())
        print(f"\nNumber of Classes : {self.n_classes}")
        print(f"Expression Shape : {self.expr_norm.shape}")
        print(f"Coordinate Shape : {self.coords_norm.shape}")

        return SpatialData(
            expr_norm = self.expr_norm,
            expr_pca = self.expr_pca,
            coords_norm = self.coords_norm,
            labels = self.labels,
            class_weights = self.class_weights,
            cells_filtered = self.cells_filtered,
            n_cells = self.n_cells,
            n_classes = self.n_classes,
            gene_names = gene_names,
            cell_ids = cell_ids,
            label_names = label_names)

class MERFISHPreprocessor:
    """
    MERFISH data loading and preprocessing; the output is fully compatible with the spatial data object
    reads csv.gz files directly from the tar archive
    """
    def __init__(self, TAR_PATH, SAMPLE_PATH, ANNO_FILE):
        """
        Args:
            tar_path: full path to GSE299886_RAW.tar
            sample_prefix: sample filename prefix, e.g. "GSM9049384_Lung_Adenocarcinoma_TMA1_MERFISH_cellpose"
            anno_file: cell annotation file (csv with cell_id and cell_type columns)
        """
        self.tar_path = TAR_PATH
        self.sample_prefix = SAMPLE_PATH
        self.anno_file = ANNO_FILE
        self.expr_norm = None
        self.expr_pca = None
        self.coords_norm = None
        self.labels = None
        self.class_weights = None
        self.cells_filtered = None
        self.n_cells = None
        self.n_classes = None

    def load_data(self):
        print("Loading MERFISH Dataset...")
        # ========== 1. read the raw files from the tar archive ==========
        with tarfile.open(self.tar_path, 'r') as tar:
            with tar.extractfile(f"{self.sample_prefix}_cell_metadata.csv.gz") as f_raw:
                with gzip.open(f_raw, 'rt') as f:
                    meta_df = pd.read_csv(f)
            with tar.extractfile(f"{self.sample_prefix}_cell_by_gene.csv.gz") as f_raw:
                with gzip.open(f_raw, 'rt') as f:
                    expr_df = pd.read_csv(f)

        # ========== 2. unify fields and align cell IDs ==========
        meta_df = meta_df.rename(columns={
            "EntityID": "cell_id",
            "center_x": "x_centroid",
            "center_y": "y_centroid"
        })
        expr_df = expr_df.rename(columns={"cell": "cell_id"})

        # keep the cells present in both tables
        common_cells = pd.merge(
            meta_df[["cell_id", "x_centroid", "y_centroid", "transcript_count"]],
            expr_df[["cell_id"]],
            on="cell_id",
            how="inner"
        )
        # drop invalid empty cells
        common_cells = common_cells[common_cells["transcript_count"] > 0].reset_index(drop=True)

        # align the expression matrix to the common order
        expr_df = expr_df.set_index("cell_id").loc[common_cells["cell_id"]].reset_index()
        self.cells_filtered = common_cells
        self.n_cells = len(common_cells)
        gene_names = expr_df.columns[1:].tolist()
        cell_ids = common_cells["cell_id"].tolist()

        # ========== 3. expression normalisation (identical to the Xenium path) ==========
        expr = expr_df.iloc[:, 1:].values.astype(np.float32)
        expr_log = np.log1p(expr)
        expr_mean = expr_log.mean(axis=0)
        expr_std = expr_log.std(axis=0) + 1e-8
        self.expr_norm = (expr_log - expr_mean) / expr_std

        # ========== 4. coordinate standardisation (z-score) ==========
        coords = common_cells[["x_centroid", "y_centroid"]].values
        coord_mean = coords.mean(axis=0)
        coord_std = coords.std(axis=0) + 1e-8
        self.coords_norm = (coords - coord_mean) / coord_std

        # ========== 5. label encoding ==========
        label_names = []
        if self.anno_file is not None:
            anno_df = pd.read_csv(self.anno_file)
            self.cells_filtered = pd.merge(self.cells_filtered, anno_df[["cell_id", "cell_type"]], on="cell_id", how="inner")
            # re-align the expression matrix
            expr_df = expr_df.set_index("cell_id").loc[self.cells_filtered["cell_id"]].reset_index()
            self.expr_norm = (np.log1p(expr_df.iloc[:, 1:].values.astype(np.float32)) - expr_mean) / expr_std
            self.n_cells = len(self.cells_filtered)

            coords_filtered = self.cells_filtered[["x_centroid", "y_centroid"]].values
            self.coords_norm = (coords_filtered - coord_mean) / coord_std
            cell_ids = self.cells_filtered["cell_id"].tolist()

            le = LabelEncoder()
            self.labels = torch.tensor(le.fit_transform(self.cells_filtered["cell_type"]), dtype=torch.long)
            label_names = list(le.classes_)
            self.n_classes = len(label_names)
            class_weights = compute_class_weight(
                class_weight="balanced",
                classes=np.unique(self.labels.numpy()),
                y=self.labels.numpy()
            )
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        else:
            # placeholder when no annotation is available, only to keep the pipeline runnable
            self.labels = torch.zeros(self.n_cells, dtype=torch.long)
            self.n_classes = 1
            self.class_weights = torch.ones(1)
            label_names = ["unannotated"]

        # ========== 6. PCA ==========
        print("\nRunning PCA...")
        pca_dim = min(PCA_DIM, self.expr_norm.shape[1])
        pca = PCA(n_components=pca_dim, random_state=SEED)
        self.expr_pca = pca.fit_transform(self.expr_norm)
        print(f"PCA Explained Variance = {pca.explained_variance_ratio_.sum():.4f}")

        # print statistics
        if self.anno_file is not None:
            print("\nCell Type Distribution")
            print(self.cells_filtered["cell_type"].value_counts())
        print(f"\nNumber of Valid Cells : {self.n_cells}")
        print(f"Number of Genes : {len(gene_names)}")
        print(f"Number of Classes : {self.n_classes}")
        print(f"Expression Shape : {self.expr_norm.shape}")
        print(f"Coordinate Shape : {self.coords_norm.shape}")

        return SpatialData(
            expr_norm = self.expr_norm,
            expr_pca = self.expr_pca,
            coords_norm = self.coords_norm,
            labels = self.labels,
            class_weights = self.class_weights,
            cells_filtered = self.cells_filtered,
            n_cells = self.n_cells,
            n_classes = self.n_classes,
            gene_names = gene_names,
            cell_ids = cell_ids,
            label_names = label_names
        )
