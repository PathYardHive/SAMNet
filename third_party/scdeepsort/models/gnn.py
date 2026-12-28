# SPDX-License-Identifier: GPL-3.0-only
# Adapted from scDeepSort (https://github.com/ZJUFanLab/scDeepSort).
# Modified for the SAMNet comparison on 2026-12-27. See README.md and LICENSE
# in third_party/scdeepsort for the changes and full GPL-3.0 terms.

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import dgl
import dgl.function as fn
from dgl import DGLGraph

# Update each node from the aggregated neighbour features.
class NodeUpdate(nn.Module):

    def __init__(self, in_feats, out_feats, activation=None, norm=None):
        super(NodeUpdate, self).__init__()

        self.fc_neigh = nn.Linear(in_features=in_feats, out_features=out_feats)
        self.activation = activation
        self.norm = norm
        # Use Xavier uniform initialisation with the ReLU gain.
        nn.init.xavier_uniform_(self.fc_neigh.weight, gain=nn.init.calculate_gain('relu'))


    def forward(self, h_neigh):
        h_neigh = self.fc_neigh(h_neigh)
        if self.activation is not None:
            h_neigh = self.activation(h_neigh)
        if self.norm is not None:
            h_neigh = self.norm(h_neigh)
        return h_neigh


class GNN(nn.Module):

    def __init__(self, in_feats, n_hidden, n_classes, n_layers, gene_num, activation=None, norm=None, dropout=0.0):
        super(GNN, self).__init__()
        self.n_layers = n_layers
        self.gene_num = gene_num
        if dropout != 0:
            self.dropout = nn.Dropout(p=dropout)
        else:
            self.dropout = None
        self.layers = nn.ModuleList()

        self.layers.append(NodeUpdate(in_feats=in_feats, out_feats=n_hidden, activation=activation, norm=norm))
        # for _ in range(n_layers - 1):
            # self.layers.append(NodeUpdate(in_feats=n_hidden, out_feats=n_hidden, activation=activation, norm=norm))

        # Learn distinct scaling factors for the different edge types.
        # The first gene_num entries correspond to individual genes.
        # The last two entries cover gene–gene edges and cell self-loops.
        self.alpha = nn.Parameter(torch.tensor([1] * (self.gene_num + 2), dtype=torch.float32).unsqueeze(-1))
        self.linear = nn.Linear(n_hidden, n_classes)

        nn.init.xavier_uniform_(self.linear.weight, gain=nn.init.calculate_gain('relu'))

    # Scale source features by the edge type and expression weight.

    def message_func(self, edges):
        number_of_edges = edges.src['h'].shape[0]
        # Start with the cell self-loop index.
        indices = np.expand_dims(np.array([self.gene_num + 1] * number_of_edges, dtype=np.int32), axis=1)

        src_id, dst_id = edges.src['id'].cpu().numpy(), edges.dst['id'].cpu().numpy()
        # For gene-to-cell edges, use the source gene ID.
        indices = np.where((src_id >= 0) & (dst_id < 0), src_id, indices)  # gene->cell
        # For cell-to-gene edges, use the destination gene ID.
        indices = np.where((dst_id >= 0) & (src_id < 0), dst_id, indices)  # cell->gene
        # Gene–gene edges share a single scaling factor.
        indices = np.where((dst_id >= 0) & (src_id >= 0), self.gene_num, indices)  # gene-gene
        h = edges.src['h'] * self.alpha[indices.squeeze()]
        # return {'m': h}
        return {'m': h * edges.data['weight']}

    # Each sampled DGL block supplies the neighbourhood for one layer.

    def forward(self, blocks):
        # The first block contains the initial gene and cell features.
        h = blocks[0].srcdata['features']
        for i, (layer, block) in enumerate(zip(self.layers, blocks)):
            block.srcdata['h'] = h
            # Average incoming messages before applying the node update.
            block.update_all(      
                self.message_func,
                fn.mean('m', 'neigh'),
                lambda node: {'activation': layer(node.data['neigh'])}
            )
            h = block.dstdata['activation']
            if self.dropout is not None:
                h = self.dropout(h)
        h = self.linear(h)
        return h 

    # Run evaluation without gradient tracking.
    def evaluate(self, blocks):
        self.eval()
        with torch.no_grad():
            h = blocks[0].srcdata['features']
            for i, (layer, block) in enumerate(zip(self.layers, blocks)):
                block.srcdata['h'] = h
                block.update_all(
                    self.message_func,
                    fn.mean('m', 'neigh'),
                    lambda node: {'activation': layer(node.data['neigh'])}
                )
                h = block.dstdata['activation']
            h = self.linear(h)
            return h
