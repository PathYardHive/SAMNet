"""Controlled M-03 baselines using official DGL convolution operators.

MoNet receives the existing (dx, dy, distance) pseudo-coordinates, unchanged.
Standard GATv2 receives expression features and the same spatial graph only.
Both retain SAMNet's InputProjector and CellClassifier and the existing GAT
control's residual, LayerNorm, GELU and output-dropout wrapper.
"""
import torch.nn as nn
from dgl.nn import GATv2Conv, GMMConv

from models.sgmp.encoder import InputProjector
from models.classifier import CellClassifier


class GeometricBaseline(nn.Module):
    def __init__(self, in_dim, hidden_dim, n_classes, kind, num_heads=4,
                 dropout=0.3, n_kernels=4):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if kind not in {"monet", "gatv2"}:
            raise ValueError(f"Unknown convolution: {kind}")
        self.kind = kind
        self.encoder = InputProjector(in_dim, hidden_dim)
        if kind == "monet":
            self.feature_dropout = nn.Dropout(dropout)
            self.conv = GMMConv(hidden_dim, hidden_dim, dim=3,
                                n_kernels=n_kernels, aggregator_type="mean",
                                residual=False, bias=True,
                                allow_zero_in_degree=False)
        else:
            self.conv = GATv2Conv(
                hidden_dim, hidden_dim // num_heads, num_heads,
                feat_drop=dropout, attn_drop=0.1, negative_slope=0.2,
                residual=False, bias=True, share_weights=False,
                allow_zero_in_degree=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.classifier = CellClassifier(hidden_dim, n_classes, dropout)

    def forward(self, graph):
        h0 = self.encoder(graph.node_feature)["H_0"]
        if self.kind == "monet":
            geo = graph.g1.edata["geo"]
            if geo.ndim != 2 or geo.shape != (graph.g1.num_edges(), 3):
                raise ValueError("MoNet requires one (dx, dy, distance) row per edge")
            h = self.conv(graph.g1, self.feature_dropout(h0), geo)
        else:
            h = self.conv(graph.g1, h0).flatten(start_dim=1)
        h = self.dropout(self.activation(self.norm(h + h0)))
        return {"logits": self.classifier(h)["logits"], "node_emb": h}


class MoNet_Expr(GeometricBaseline):
    def __init__(self, in_dim, hidden_dim, n_classes, num_heads=4, dropout=0.3):
        super().__init__(in_dim, hidden_dim, n_classes, "monet", num_heads, dropout)


class GATv2_Expr(GeometricBaseline):
    def __init__(self, in_dim, hidden_dim, n_classes, num_heads=4, dropout=0.3):
        super().__init__(in_dim, hidden_dim, n_classes, "gatv2", num_heads, dropout)
