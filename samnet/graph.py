import numpy as np
import torch
import dgl
from dataclasses import dataclass
from sklearn.neighbors import NearestNeighbors
from config import *
from preprocess import SpatialData
import pandas as pd
import gzip
import os
from pathlib import Path

@dataclass
class SpatialGraph:
    # Graph
    g1: dgl.DGLGraph
    # g2: dgl.DGLGraph
    src: torch.Tensor
    dst: torch.Tensor
    node_feature: torch.Tensor
    # Label
    labels: torch.Tensor
    class_weights: torch.Tensor
    # label_names: list
    coords: torch.Tensor

    # Split
    train_idx: torch.Tensor
    val_idx: torch.Tensor
    test_idx: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    # Statistics
    n_cells: int
    n_classes: int


def export_fold_3way_split(train_idx:torch.Tensor, val_idx:torch.Tensor, test_idx:torch.Tensor, save_path):
    """
    For K-Fold use: takes this fold's local cell index tensors and writes fixed_3way_split_foldX.npz
    """
    save_p = Path(save_path)
    save_p.parent.mkdir(exist_ok=True, parents=True)
    train_ids_np = train_idx.cpu().numpy()
    val_ids_np = val_idx.cpu().numpy()
    test_ids_np = test_idx.cpu().numpy()
    assert len(np.intersect1d(train_ids_np, val_ids_np)) == 0
    assert len(np.intersect1d(train_ids_np, test_ids_np)) == 0
    assert len(np.intersect1d(val_ids_np, test_ids_np)) == 0
    np.savez_compressed(
        save_p,
        train_ids=train_ids_np,
        val_ids=val_ids_np,
        test_ids=test_ids_np
    )
    print(f"[Fold-Split Export] {save_p.resolve()}")
    print(f"    train:{len(train_ids_np)} | val:{len(val_ids_np)} | test:{len(test_ids_np)}")


def export_scdeepsort_full_files(spatial_graph: SpatialGraph, spatial_data: SpatialData):
    """
    Export the scDeepSort raw inputs: expression matrix csv.gz and celltype.csv
    all arguments come from SpatialGraph + SpatialData
    the output directory is controlled by SCDEEP_ROOT / SPECIES / TISSUE in config
    """
    scdeep_root = Path(SCDEEP_ROOT)
    species = SPECIES
    tissue = TISSUE
    out_test_dir = scdeep_root / "test" / species
    # note: pathlib mkdir, not os.makedirs
    out_test_dir.mkdir(exist_ok=True, parents=True)

    expr_norm = spatial_graph.node_feature.detach().cpu().numpy()  # N_cell × gene
    label_num = spatial_graph.labels.cpu().numpy()
    gene_names = spatial_data.gene_names
    cell_ids = spatial_data.cell_ids
    label_text_list = spatial_data.label_names
    num2text = {idx: name for idx, name in enumerate(label_text_list)}

    # 1. scDeepSort expression matrix: rows = genes, columns = cells
    expr_T = expr_norm.T
    expr_df = pd.DataFrame(expr_T, index=gene_names, columns=cell_ids)
    base_name = f"{species}_{tissue}_data.csv"
    csv_path = out_test_dir / base_name
    expr_df.to_csv(csv_path)
    # write the gzip archive
    gz_path = out_test_dir / f"{base_name}.gz"
    with open(csv_path, "rb") as f_in, gzip.open(gz_path, "wb") as f_out:
        f_out.writelines(f_in)
    print(f"[scDeepSort Export] compressed expression matrix: {gz_path.resolve()}")

    # 2. celltype.csv
    celltype_df = pd.DataFrame({
        "cell": cell_ids,
        "Cell_type": [num2text[int(i)] for i in label_num]
    })
    celltype_path = out_test_dir / f"{species}_{tissue}_celltype.csv"
    celltype_df.to_csv(celltype_path, index=False)
    print(f"[scDeepSort Export] cell type file: {celltype_path.resolve()}")

    print("[scDeepSort Export] raw input files exported.")


class SpatialGraphBuilder:
    def __init__(self, dataset: SpatialData):
        self.dataset = dataset

    def build(self):
        print("Building Spatial Graph ...")
        coords = self.dataset.coords_norm
        # feat = self.dataset.expr_norm
        n_cells = self.dataset.n_cells
        # 1‑hop Graph
        knn = NearestNeighbors(n_neighbors=K_NEIGHBOR)
        knn.fit(coords)
        indices = knn.kneighbors(coords, return_distance=False)
        src1 = []
        dst1 = []
        for i in range(n_cells):
            for j in indices[i]:
                src1.append(i)
                dst1.append(j)
        g1 = dgl.graph((src1, dst1))
        g1 = dgl.add_self_loop(g1)
        src, dst = g1.edges()
        # Edge Geometry
        coords_tensor = torch.FloatTensor(coords)
        delta = coords_tensor[dst] - coords_tensor[src]
        distance = torch.norm(delta, p=2, dim=1, keepdim=True)
        edge_geometry = torch.cat([delta, distance], dim=1)
        if ABLATED_GEOMETRY:
            mode = "noise"
            if mode == "shuffle":
                edge_geometry = edge_geometry[torch.randperm(edge_geometry.size(0))]
            elif mode == "noise":
                edge_geometry = torch.randn_like(edge_geometry)
            elif mode == "zero":
                edge_geometry = torch.zeros_like(edge_geometry)
        g1.ndata["coord"] = coords_tensor
        g1.edata["geo"] = edge_geometry

        ## ===================== DATA SPLIT (spatial-block holdout: build() default) =====================
        # NOTE: the main experiments use 5-fold spatial-block CV from spatial_block_kfold_masks();
        # the training/inference scripts overwrite the masks below with fold masks. The default split here
        # only exists to keep the SpatialGraph fields complete.
        # Spatial-block holdout:
        # 1. divide the whole tissue section into SPLIT_GRID_N x SPLIT_GRID_N grid blocks
        # 2. shuffle the blocks and assign whole blocks to train / val / test: all cells of a block stay together
        # 3. train / val / test blocks never overlap, which prevents leakage between adjacent regions
        n_cells = coords.shape[0]
        x_min, y_min = coords.min(axis=0)
        x_max, y_max = coords.max(axis=0)
        # assign each cell to grid‑block id
        grid_size_x = (x_max - x_min) / SPLIT_GRID_N
        grid_size_y = (y_max - y_min) / SPLIT_GRID_N
        block_x = np.floor((coords[:, 0] - x_min) / grid_size_x).astype(np.int64)
        block_y = np.floor((coords[:, 1] - y_min) / grid_size_y).astype(np.int64)
        block_id = block_x * SPLIT_GRID_N + block_y
        unique_blocks = np.unique(block_id)
        np.random.shuffle(unique_blocks)
        n_block = len(unique_blocks)
        n_train_block = int(TRAIN_RATIO * n_block)
        n_val_block = int(VAL_RATIO * n_block)
        train_blocks = set(unique_blocks[:n_train_block])
        val_blocks = set(unique_blocks[n_train_block:n_train_block + n_val_block])
        test_blocks = set(unique_blocks[n_train_block + n_val_block:])
        train_mask_np = np.isin(block_id, list(train_blocks))
        val_mask_np = np.isin(block_id, list(val_blocks))
        test_mask_np = np.isin(block_id, list(test_blocks))
        train_mask = torch.from_numpy(train_mask_np)
        val_mask = torch.from_numpy(val_mask_np)
        test_mask = torch.from_numpy(test_mask_np)
        train_idx = torch.where(train_mask)[0]
        val_idx = torch.where(val_mask)[0]
        test_idx = torch.where(test_mask)[0]
        print(f"[Spatial‑Block Split] Grid={SPLIT_GRID_N}×{SPLIT_GRID_N}, total blocks {n_block}")
        print(f"    train cells: {len(train_idx)}, val cells: {len(val_idx)}, test cells: {len(test_idx)}")
        # Print
        print(f"Cells       : {n_cells}")
        print(f"1‑hop Edges : {g1.num_edges()}")

        spatial_graph_out = SpatialGraph(
            g1=g1,
            src=src,
            dst=dst,
            coords=torch.FloatTensor(coords),
            labels=self.dataset.labels,
            # label_names=self.dataset.label_names,
            class_weights=self.dataset.class_weights,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
            n_cells=n_cells,
            n_classes=self.dataset.n_classes,
            node_feature=torch.FloatTensor(self.dataset.expr_norm)
        )

        # ========== optional exports controlled by config ==========
        if EXPORT_SCDEEPSORT_FILES:
            export_scdeepsort_full_files(spatial_graph_out, self.dataset)

        return spatial_graph_out

def spatial_block_kfold_masks(coords:np.ndarray, n_folds:int=5, grid_n:int=SPLIT_GRID_N, seed=SEED, grid_offset=(0.0, 0.0)):
        """
        Build the spatial-block K-Fold split: all grid blocks are grouped into n_folds parts; one part is
        held out as test each round and the remaining blocks are split into train / val.
        return: list[dict], each dict holding that fold's train_mask, val_mask, test_mask, train_idx, val_idx, test_idx
        """
        n_cells = coords.shape[0]
        x_min, y_min = coords.min(axis=0)
        x_max, y_max = coords.max(axis=0)
        grid_size_x = (x_max - x_min)/grid_n
        grid_size_y = (y_max - y_min)/grid_n
        ox, oy = grid_offset
        block_x = np.floor((coords[:,0]-x_min-ox*grid_size_x)/grid_size_x).astype(np.int64)
        block_y = np.floor((coords[:,1]-y_min-oy*grid_size_y)/grid_size_y).astype(np.int64)
        # NOTE: no clipping is applied - this matches the main experiments. Thin blocks appear along the
        # right/top edges (block_x/y can equal grid_n);
        # with a grid offset, thin blocks with negative index (-1) also appear along the left/bottom edges.
        # Thin blocks take part in the shuffle as ordinary blocks, so the split remains disjoint and complete.
        # Adding np.clip would change the block set (52 -> 50) and make tag="main" unable to reproduce the
        # main-experiment split (verified fold by fold against kfold_npz).
        block_id = block_x * grid_n + block_y
        unique_blocks = np.unique(block_id)
        rng = np.random.default_rng(seed)
        rng.shuffle(unique_blocks)
        # split all blocks into n_folds parts, each part serving as the test fold
        fold_block_list = np.array_split(unique_blocks, n_folds)
        fold_splits = []
        for test_blocks in fold_block_list:
            rest_blocks = np.setdiff1d(unique_blocks, test_blocks)
            # fold-specific RNG for reproducibility
            fold_rng = np.random.default_rng(seed=seed + len(fold_splits))
            fold_rng.shuffle(rest_blocks)
            n_rest = len(rest_blocks)
            n_trainb = int(TRAIN_RATIO/(TRAIN_RATIO+VAL_RATIO)*n_rest)
            train_blocks = rest_blocks[:n_trainb]
            val_blocks = rest_blocks[n_trainb:]
            # build masks
            train_mask_np = np.isin(block_id, train_blocks)
            val_mask_np = np.isin(block_id, val_blocks)
            test_mask_np = np.isin(block_id, test_blocks)
            train_mask = torch.from_numpy(train_mask_np)
            val_mask = torch.from_numpy(val_mask_np)
            test_mask = torch.from_numpy(test_mask_np)
            train_idx = torch.where(train_mask)[0]
            val_idx = torch.where(val_mask)[0]
            test_idx = torch.where(test_mask)[0]
            fold_splits.append({
                "train_mask":train_mask,
                "val_mask":val_mask,
                "test_mask":test_mask,
                "train_idx":train_idx,
                "val_idx":val_idx,
                "test_idx":test_idx
            })
        return fold_splits
