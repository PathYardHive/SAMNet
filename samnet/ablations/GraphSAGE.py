import sys
from pathlib import Path
root = Path(__file__).parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from dgl.nn import SAGEConv

from models.sgmp.encoder import InputProjector
from models.classifier import CellClassifier
from config import *


class GraphSAGE_Expr(nn.Module):
    """
    GraphSAGE + expression-only baseline
    Fairness: reuses exactly the same KNN graph (g1), input features and classifier as SGMP
          only the message passing is replaced by official DGL GraphSAGE (mean aggregation), no geometry/spatial module
    """
    def __init__(self, in_dim, hidden_dim, n_classes, num_heads=None, dropout=DROPOUT):
        super().__init__()
        # 1. input projection: identical to SGMP so the initial feature space matches
        self.encoder = InputProjector(in_dim, hidden_dim)

        # 2. official DGL GraphSAGE layer (1 layer, aligned with SGMP depth)
        # aggregator_type: mean/gcn/pool/lstm; mean is the standard GraphSAGE setting
        self.sage_conv = SAGEConv(
            in_feats=hidden_dim,
            out_feats=hidden_dim,
            aggregator_type='mean',
            feat_drop=dropout,
            bias=True
        )

        # 3. output normalisation and activation: aligned with SGMP
        self.norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        # 4. classifier:
        self.classifier = CellClassifier(hidden_dim, n_classes, dropout)

    def forward(self, graph):
        g = graph.g1
        x = graph.node_feature

        # input projection
        enc_out = self.encoder(x)
        h = enc_out["H_0"]

        # GraphSAGE message passing
        h = self.sage_conv(g, h)

        # post-processing: same settings as SGMP
        h = self.norm(h)
        h = self.activation(h)
        h = self.dropout(h)

        # classification
        cls_out = self.classifier(h)

        return {
            "logits": cls_out["logits"],
            "node_emb": h
        }
