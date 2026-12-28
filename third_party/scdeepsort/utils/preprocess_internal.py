# SPDX-License-Identifier: GPL-3.0-only
# Adapted from scDeepSort (https://github.com/ZJUFanLab/scDeepSort).
# Modified for the SAMNet comparison on 2026-12-27. See README.md and LICENSE
# in third_party/scdeepsort for the changes and full GPL-3.0 terms.

# Load training and test data and prepare a cell–gene graph.
# The built-in loader uses the data under train/ and test/.
# Expression values define the edges of the bipartite graph.
# Gene PCA scores and expression-weighted cell features initialise the nodes.
# Map cell types to integer labels for training.

import argparse
import pandas as pd
import dgl
import torch
import torch.nn.functional as F
import collections
from scipy.sparse import csr_matrix, vstack, save_npz
from sklearn.decomposition import PCA
from pathlib import Path
import numpy as np
from pprint import pprint
from scipy.sparse import load_npz
import json

# Scale incoming weights so their sum equals the node in-degree.
def normalize_weight(graph: dgl.DGLGraph):
    # normalize weight & add self-loop
    in_degrees = graph.in_degrees()
    for i in range(graph.number_of_nodes()):
        src, dst, in_edge_id = graph.in_edges(i, form='all')
        if src.shape[0] == 0:
            continue
        edge_w = graph.edata['weight'][in_edge_id]
        # Scale each edge by the ratio of in-degree to total incoming weight.
        graph.edata['weight'][in_edge_id] = in_degrees[i] * edge_w / torch.sum(edge_w)

 
# Collect unique gene symbols in a consistent order across files.
def get_id_2_gene(species_data_path, species, tissue, filetype):
    data_path = species_data_path
    data_files = data_path.glob(f'{species}_{tissue}*_data.{filetype}')
    genes = None
    for file in data_files:
        if filetype == 'csv':
            data = pd.read_csv(file, dtype=str, header=0).values[:, 0]
        else:
            data = pd.read_csv(file, compression='gzip', header=0).values[:, 0]
        if genes is None:
            genes = set(data)
        else:
            genes = genes | set(data)
    id2gene = list(genes)
    id2gene.sort()
    return id2gene

# Collect cell type names and counts across all files.
def get_id_2_label_and_label_statistics(species_data_path, species, tissue):
    data_path = species_data_path
    cell_files = data_path.glob(f'{species}_{tissue}*_celltype.csv')
    cell_types = set()
    cell_type_list = list()
    for file in cell_files:
        df = pd.read_csv(file, dtype=str, header=0)
        df['Cell_type'] = df['Cell_type'].map(str.strip)
        cell_types = set(df.values[:, 2]) | cell_types
        cell_type_list.extend(df.values[:, 2].tolist())
    id2label = sorted(cell_types)
    label_statistics = dict(collections.Counter(cell_type_list))
    return id2label, label_statistics

# Save the gene and label order for model loading and evaluation.
def save_statistics(statistics_path, id2label, id2gene, tissue):
    gene_path = statistics_path / f'{tissue}_genes.txt'
    label_path = statistics_path / f'{tissue}_cell_type.txt'
    with open(gene_path, 'w', encoding='utf-8') as f:
        for gene in id2gene:
            f.write(gene + '\r\n')
    with open(label_path, 'w', encoding='utf-8') as f:
        for label in id2label:
            f.write(label + '\r\n')

# Prepare the graph, split indices and labels for the training loop.
def load_data_internal(params):

    random_seed = params.random_seed
    dense_dim = params.dense_dim
    species = params.species
    tissue = params.tissue
    device = torch.device('cpu' if params.gpu == -1 else f'cuda:{params.gpu}')
        # Resolve the graph and statistics directories for the selected species.
    proj_path = Path(__file__).parent.resolve().parent.resolve()

    if params.external_split_dir is not None and Path(params.external_split_dir).exists():
        split_dir = Path(params.external_split_dir)
        print(f"Using fixed splits from {split_dir}")
        # Read the exported expression, labels and graph arrays.
        # Sparse expression matrix with cells as rows and genes as columns.
        expr_mat = load_npz(split_dir / "expr_matrix.npz")

        cell_labels_np = np.load(split_dir / "cell_labels.npy")

        with open(split_dir / "gene2id.json", "r", encoding="utf-8") as f:
            gene2id = json.load(f)
        num_genes = len(gene2id)
        num_cells = expr_mat.shape[0]
        num_labels = int(np.max(cell_labels_np) + 1)
        # Edges use global node indices, from cells to genes.
        edge_info = np.load(split_dir / "cell_gene_edges.npz")
        src_np = edge_info["src"]
        dst_np = edge_info["dst"]
        edge_weight_np = edge_info["weight"]
        # The split file uses local cell indices in the range [0, num_cells).
        split_file = np.load(split_dir / "train_val_test_split.npz")
        train_cell_local = split_file["train_ids"]
        val_cell_local = split_file["val_ids"] 
        test_cell_local = split_file["test_ids"]

        # Build the DGL bipartite graph with gene nodes first.
        graph = dgl.graph(([], []), device=device)

        gene_ids = torch.arange(num_genes, dtype=torch.int64, device=device).unsqueeze(-1)
        graph.add_nodes(num_genes, {"id": gene_ids})
        # A node ID of -1 marks a cell in the GNN message function.
        cell_ids_fill = torch.tensor([-1] * num_cells, dtype=torch.int64, device=device).unsqueeze(-1)
        graph.add_nodes(num_cells, {"id": cell_ids_fill})
        # Use the same expression weight in both directions.
        src_tensor = torch.from_numpy(src_np).to(device)
        dst_tensor = torch.from_numpy(dst_np).to(device)
        w_tensor = torch.from_numpy(edge_weight_np).float().unsqueeze(1).to(device)
        graph.add_edges(src_tensor, dst_tensor, {"weight": w_tensor})
        graph.add_edges(dst_tensor, src_tensor, {"weight": w_tensor})

        # Compute gene PCA scores and expression-weighted cell features.
        sparse_feat = expr_mat.toarray()
        # Normalise each cell by its total expression.
        sparse_feat = sparse_feat / (np.sum(sparse_feat, axis=1, keepdims=True) + 1e-6)

        gene_pca = PCA(dense_dim, random_state=random_seed).fit(sparse_feat.T)
        gene_feat_np = gene_pca.transform(sparse_feat.T)
        cell_feat_np = sparse_feat.dot(gene_feat_np)
        gene_feat = torch.from_numpy(gene_feat_np).to(device)
        cell_feat = torch.from_numpy(cell_feat_np).to(device)
        graph.ndata["features"] = torch.cat([gene_feat, cell_feat], dim=0).float()

        # Only cells receive class labels. Gene nodes use -1.
        full_labels_np = np.full(num_genes + num_cells, -1, dtype=np.int64)
        full_labels_np[num_genes:] = cell_labels_np
        labels = torch.from_numpy(full_labels_np).to(device)

        # Offset local cell indices by the number of genes.
        train_ids = torch.tensor(train_cell_local + num_genes, device=device)
        val_ids = torch.tensor(val_cell_local + num_genes, device=device)
        test_ids = torch.tensor(test_cell_local + num_genes, device=device)

        # Normalise incoming weights, add self-loops and normalise again.
        normalize_weight(graph)
        graph.add_edges(graph.nodes(), graph.nodes(),
                        {"weight": torch.ones(graph.number_of_nodes(), dtype=torch.float, device=device).unsqueeze(1)})
        normalize_weight(graph)

        print(f"Loaded external data | Genes: {num_genes}, cells: {num_cells}, classes: {num_labels}")
        print(f"Training cells: {len(train_cell_local)}, validation cells: {len(val_cell_local)}, test cells: {len(test_cell_local)}")

        return num_cells, num_genes, num_labels, graph, train_ids, val_ids, test_ids, labels
    else:
        species_data_path = proj_path / 'train' / species/ f'{species}_cell_atlas'
        graph_path = proj_path / 'pretrained' / species / 'graphs'
        statistics_path = proj_path / 'pretrained' / species / 'statistics'

        if not species_data_path.exists():
            raise NotImplementedError

        if not statistics_path.exists():
            statistics_path.mkdir(parents=True)
        if not graph_path.exists():
            graph_path.mkdir(parents=True)

        # Build the gene and cell type vocabularies.
        id2gene = get_id_2_gene(species_data_path, species, tissue, filetype=params.filetype)
        id2label, label_statistics = get_id_2_label_and_label_statistics(species_data_path, species, tissue)
        # Filter labels below the minimum frequency threshold.
        total_cell = sum(label_statistics.values())
        for label, num in label_statistics.items():
            if num / total_cell <= params.exclude_rate:
                id2label.remove(label)  # remove exclusive labels

        gene2id = {gene: idx for idx, gene in enumerate(id2gene)}
        num_genes = len(id2gene)

        num_labels = len(id2label)
        label2id = {label: idx for idx, label in enumerate(id2label)}

        save_statistics(statistics_path, id2label, id2gene, tissue)
        print(f"The build graph contains {num_genes} genes with {num_labels} labels supported.")

        # Build the cell–gene graph for the built-in data.
        graph = dgl.graph(([], []), device=device)
        gene_ids = torch.arange(num_genes, dtype=torch.int64, device=device).unsqueeze(-1)
        graph.add_nodes(num_genes, {'id': gene_ids})

        all_labels = []
        matrices = []
        num_cells = 0

        # Load each matrix and extract nonzero expression values for the graph.
        data_path = species_data_path
        data_files = data_path.glob(f'{params.species}_{tissue}*_data.{params.filetype}')
        for data_file in data_files:
            # Match the expression file to its cell type annotations.
            number = ''.join(list(filter(str.isdigit, data_file.name)))
            type_file = species_data_path / f'{params.species}_{tissue}{number}_celltype.csv'

            # load celltype file then update labels accordingly
            cell2type = pd.read_csv(type_file, index_col=0)
            cell2type.columns = ['cell', 'type']
            cell2type['type'] = cell2type['type'].map(str.strip)
            cell2type['id'] = cell2type['type'].map(label2id)
            # filter out cells not in label-text
            filter_cell = np.where(pd.isnull(cell2type['id']) == False)[0]
            cell2type = cell2type.iloc[filter_cell]

            # Check that each retained cell maps to a valid class ID.
            assert not cell2type['id'].isnull().any(), 'something wrong about celltype file.'   
            all_labels += cell2type['id'].tolist()

            # load data file then update graph
            # Load the matrix in the requested input format.
            if params.filetype == 'csv':
                df = pd.read_csv(data_file, index_col=0)  # (gene, cell)
            elif params.filetype == 'gz':
                df = pd.read_csv(data_file, compression='gzip', index_col=0)
            else:
                print(f'Not supported type for {data_path}. Please verify your data file')
            # Transpose to cells by genes and retain the mapped rows and columns.
            df = df.transpose(copy=True)  # (cell, gene)
            # filter out cells not in label-text
            df = df.iloc[filter_cell]
            assert cell2type['cell'].tolist() == df.index.tolist()
            df = df.rename(columns=gene2id)
            # filter out useless columns if exists (when using gene intersection)
            col = [c for c in df.columns if c in gene2id.values()]
            df = df[col]


            print(
                f'{params.species}_{tissue}{num}_data.{params.filetype} -> Nonzero Ratio: {df.fillna(0).astype(bool).sum().sum() / df.size * 100:.2f}%')

            # maintain inter-datasets index for graph and RNA-seq values
            # Keep cell–gene edges above the expression threshold.
            arr = df.to_numpy()
            row_idx, col_idx = np.nonzero(arr > params.threshold)
            non_zeros = arr[(row_idx, col_idx)]
            cell_idx = row_idx + graph.number_of_nodes()
            gene_idx = df.columns[col_idx].astype(int).tolist()

            info_shape = (len(df), num_genes)
            info = csr_matrix((non_zeros, (row_idx, gene_idx)), shape=info_shape)
            matrices.append(info)

            # Add cells and matching edges in both directions.
            num_cells += len(df)

            ids = torch.tensor([-1] * len(df), dtype=torch.int64, device=device).unsqueeze(-1)
            graph.add_nodes(len(df), {'id': ids})

            graph.add_edges(cell_idx, gene_idx,
                            {'weight': torch.tensor(non_zeros, dtype=torch.float32, device=device).unsqueeze(1)})

            graph.add_edges(gene_idx, cell_idx,
                            {'weight': torch.tensor(non_zeros, dtype=torch.float32, device=device).unsqueeze(1)})

            print(f'Added {len(df)} nodes and {len(cell_idx)} edges.')
            print(f'#Nodes in Graph: {graph.number_of_nodes()}, #Edges: {graph.number_of_edges()}.')

        assert len(all_labels) == num_cells

        print("num_cells =", num_cells)
        print("num_genes =", num_genes)

        all_matrix = vstack(matrices)

        print(
            "saved matrix shape =",
            all_matrix.shape
        )

        save_npz(graph_path / f'{params.species}_{tissue}_data', all_matrix)

        # Compute node features from gene PCA scores and expression weights.
        sparse_feat = vstack(matrices).toarray()
        assert sparse_feat.shape[0] == num_cells
        # Fit PCA with genes as observations.
        gene_pca = PCA(dense_dim, random_state=random_seed).fit(sparse_feat.T)
        gene_feat = gene_pca.transform(sparse_feat.T)
        gene_evr = sum(gene_pca.explained_variance_ratio_) * 100
        print(f'[PCA] Gene EVR: {gene_evr:.2f} %.')


        print('------Train label statistics------') # 
        for i, label in enumerate(id2label, start=1):
            print(f"#{i} [{label}]: {label_statistics[label]}")

        # Use each cell’s normalised expression profile to weight the gene features.

        sparse_feat = sparse_feat / (np.sum(sparse_feat, axis=1, keepdims=True) + 1e-6)

        cell_feat = sparse_feat.dot(gene_feat)
        
        # Concatenate the gene and cell features in node order.
        gene_feat = torch.from_numpy(gene_feat)  # use shared storage
        cell_feat = torch.from_numpy(cell_feat)
        graph.ndata['features'] = torch.cat([gene_feat, cell_feat], dim=0).type(torch.float).to(device)


        labels = torch.tensor([-1] * num_genes + all_labels, dtype=torch.long, device=device)  # [gene_num+train_num]

        # Generate the built-in random split and finish the graph.
        per = np.random.permutation(range(num_genes, num_genes + num_cells))
        test_ids = torch.tensor(per[:int(num_cells // ((1 - params.test_rate) / params.test_rate + 1))]).to(device)
        train_ids = torch.tensor(per[int(num_cells // ((1 - params.test_rate) / params.test_rate + 1)):]).to(device)


        normalize_weight(graph)
        # add self-loop
        graph.add_edges(graph.nodes(), graph.nodes(),
                        {'weight': torch.ones(graph.number_of_nodes(), dtype=torch.float, device=device).unsqueeze(1)})
        normalize_weight(graph)
        
        return num_cells, num_genes, num_labels, graph, train_ids, test_ids, labels
