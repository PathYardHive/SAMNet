# SPDX-License-Identifier: GPL-3.0-only
# Adapted from scDeepSort (https://github.com/ZJUFanLab/scDeepSort).
# Modified for the SAMNet comparison on 2026-12-27. See README.md and LICENSE
# in third_party/scdeepsort for the changes and full GPL-3.0 terms.

import json
import shutil
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import csr_matrix, save_npz


def build_common_assets(data_root: Path,
                       file_prefix: str,
                       common_out_dir: Path,
                       threshold: int = 0,
                       chunk_size: int = 100):
    """
    Build the input files shared by all folds once.

    Read large matrices in chunks to limit memory use. The output contains
    expr_matrix.npz, cell_labels.npy, gene2id.json and cell_gene_edges.npz.
    Use a chunk size of 100 genes for Skin.
    """
    common_out_dir.mkdir(exist_ok=True, parents=True)
    mat_csv = data_root / f"{file_prefix}_data.csv.gz"

    # Read the gene and cell names before collecting expression values.
    gene_names = []
    cell_names = None
    with pd.read_csv(mat_csv, compression="gzip", index_col=0, chunksize=chunk_size) as reader:
        for chunk in reader:
            gene_names.extend(chunk.index.tolist())
            if cell_names is None:
                cell_names = chunk.columns.tolist()
    num_genes = len(gene_names)
    n_cells = len(cell_names)
    print(f"num_genes:{num_genes}, n_cells:{n_cells}")

    # gene2id json
    gene2id = {g: i for i, g in enumerate(gene_names)}
    with open(common_out_dir / "gene2id.json", "w", encoding="utf-8") as f:
        json.dump(gene2id, f, ensure_ascii=False, indent=2)

    # Collect sparse triplets using local cell and gene indices.
    all_row = []
    all_col = []
    all_data = []
    with pd.read_csv(mat_csv, compression="gzip", index_col=0, chunksize=chunk_size) as reader:
        for chunk in reader:
            chunk_gene_ids = [gene2id[g] for g in chunk.index]
            arr_chunk = chunk.to_numpy()
            g_in_chunk, cell_idx = np.nonzero(arr_chunk > threshold)
            vals = arr_chunk[g_in_chunk, cell_idx]
            gene_idx = np.array([chunk_gene_ids[i] for i in g_in_chunk])

            all_row.append(cell_idx)
            all_col.append(gene_idx)
            all_data.append(vals)

    all_row = np.concatenate(all_row)
    all_col = np.concatenate(all_col)
    all_data = np.concatenate(all_data)

    # Store the expression matrix in cells-by-genes order.
    expr_csr = csr_matrix((all_data, (all_row, all_col)), shape=(n_cells, num_genes))
    save_npz(common_out_dir / "expr_matrix.npz", expr_csr)

    # -------- cell_labels.npy --------
    celltype_df = pd.read_csv(data_root / f"{file_prefix}_celltype.csv", index_col=0)
    celltype_df["Cell_type"] = celltype_df["Cell_type"].str.strip()
    cell_text_labels = celltype_df["Cell_type"].tolist()
    unique_cell_types = sorted(list(set(cell_text_labels)))
    label2id = {t: i for i, t in enumerate(unique_cell_types)}
    cell_labels = np.array([label2id[t] for t in cell_text_labels], dtype=np.int64)
    np.save(common_out_dir / "cell_labels.npy", cell_labels)

    # -------- cell‑gene edges.npz --------
    num_genes_val = num_genes
    cell_global_ids = (all_row + num_genes_val).astype(np.int64)
    gene_global_ids = all_col.astype(np.int64)
    np.savez_compressed(
        common_out_dir / "cell_gene_edges.npz",
        src=cell_global_ids,
        dst=gene_global_ids,
        weight=all_data
    )

    print(f"Saved shared files to {common_out_dir.resolve()}")
    for f in common_out_dir.iterdir():
        print(f"   - {f.name}")


def make_fold_split(common_asset_dir: Path,
                    split_npz_path: Path,
                    fold_out_dir: Path):
    """
    Copy the shared files and create train_val_test_split.npz for one fold.
    """
    fold_out_dir.mkdir(exist_ok=True, parents=True)
    common_files = [
        "expr_matrix.npz",
        "cell_labels.npy",
        "gene2id.json",
        "cell_gene_edges.npz"
    ]
    for fname in common_files:
        src = common_asset_dir / fname
        dst = fold_out_dir / fname
        shutil.copy2(src, dst)

    split_data = np.load(split_npz_path)
    train_ids = split_data["train_ids"]
    val_ids = split_data["val_ids"]
    test_ids = split_data["test_ids"]
    np.savez_compressed(
        fold_out_dir / "train_val_test_split.npz",
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids
    )
    print(f"📂 Fold split dir ready: {fold_out_dir.resolve()}")


