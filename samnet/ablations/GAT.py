import sys
from pathlib import Path
root = Path(__file__).parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from dgl.nn import GATConv

from models.sgmp.encoder import InputProjector
from models.classifier import CellClassifier
from config import *


class GAT_Expr(nn.Module):
    """
    Standard GAT + expression-only baseline
    Fairness: reuses exactly the same KNN graph, input projection and classifier as SGMP
          uses the official DGL GAT only, with no geometric gate and no spatial coordinates
    """
    def __init__(self, in_dim, hidden_dim, n_classes, num_heads=NUM_HEADS, dropout=DROPOUT):
        super().__init__()
        # 1. input projection: identical to SGMP so the initial feature space matches
        self.encoder = InputProjector(in_dim, hidden_dim)

        # 2. official DGL GAT layer (1 layer, aligned with SGMP depth)
        # concatenated heads give exactly hidden_dim so the shared classifier can be reused
        self.gat_conv = GATConv(
            in_feats=hidden_dim,
            out_feats=hidden_dim // num_heads,
            num_heads=num_heads,
            feat_drop=dropout,
            attn_drop=0.1,
            negative_slope=0.2,
            bias=True,
            allow_zero_in_degree=True
        )

        # 3. post-processing: same as SGMP, to keep the comparison controlled
        self.norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        # 4. classifier: all models share the same classification head
        self.classifier = CellClassifier(hidden_dim, n_classes, dropout)

    def forward(self, graph):
        g = graph.g1
        x = graph.node_feature

        # input projection
        h_in = self.encoder(x)["H_0"]

        # standard GAT message passing: attention weights computed from expression only
        h = self.gat_conv(g, h_in)  # output shape: (N, num_heads, out_feats)
        h = h.flatten(start_dim=1)  # concatenate heads -> (N, hidden_dim)

        # post-processing: aligned with the SGMP pipeline
        lambda_res = 1.0
        h = lambda_res * h + h_in
        h = self.norm(h)
        h = self.activation(h)
        h = self.dropout(h)

        # classification
        cls_out = self.classifier(h)

        return {
            "logits": cls_out["logits"],
            "node_emb": h
        }
