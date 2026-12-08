import sys
from pathlib import Path
root = Path(__file__).parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import torch
import torch.nn as nn
from models.sgmp.encoder import InputProjector
from models.sgmp.sgmp_gate import SGMPLayer
from models.classifier import CellClassifier
from config import *


class SAMNet(nn.Module):
    """
    SAMNet: Spatial Geometry-aware Message Passing network for cell type
    annotation in single-cell spatial transcriptomics.

    Overall architecture (paper):
        Gene Expression X (N×G) + Spatial Coordinates P (N×2)
            │
            ▼
        Input Projector ──► H⁰ (N×d)
            │
            ▼
        SGMP (Spatial Geometry-aware Message Passing)
            ├── Geometry Encoder   : edge-level geometry triple (Δx, Δy, d)
            ├── Dual Attention     : expression attention + spatial attention
            ├── Message Gating     : context-aware geometric message gate
            └── Residual + LayerNorm : preserve intrinsic transcriptomic signal
            │
            ▼
        Classification Head ──► cell type prediction (N×C)
    """

    def __init__(self, in_dim, hidden_dim=HIDDEN_DIM, n_classes=None,
                 num_heads=NUM_HEADS, dropout=DROPOUT):
        super().__init__()
        # Expression input projector
        self.encoder = InputProjector(in_dim, hidden_dim)
        # SGMP module (geometry encoder + dual attention + gate + residual)
        self.sgmp = SGMPLayer(in_dim=hidden_dim, hidden_dim=hidden_dim,
                              num_heads=num_heads, dropout=dropout)
        # Cell type classification head
        self.classifier = CellClassifier(hidden_dim, n_classes, dropout)

    def forward(self, graph):
        x = graph.node_feature
        g1 = graph.g1

        # 1. Input projection
        enc_out = self.encoder(x)
        h0 = enc_out["H_0"]

        # 2. Spatial geometry-aware message passing
        sgmp_out = self.sgmp(g1, h0)
        h_local = sgmp_out["H_L"]

        # 3. Classification
        cls_out = self.classifier(h_local)

        return {
            "logits": cls_out["logits"],
            "sgmp_emb": h_local,
            "attention": sgmp_out["attention"],
            "gate_values": sgmp_out["gate_val"],
        }
