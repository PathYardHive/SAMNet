import sys
from pathlib import Path
root = Path(__file__).parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import torch
import torch.nn as nn
from models.sgmp.encoder import InputProjector
from models.sgmp.sgmp_gate import SGMPLayer
from config import *
from models.classifier import CellClassifier

class SGMPNet_G(nn.Module):
    def __init__(self, in_dim, hidden_dim, n_classes, num_heads, dropout):
        super().__init__()
        # expression input projection
        self.encoder = InputProjector(in_dim, hidden_dim)
        self.sgmp_gate = SGMPLayer(in_dim=hidden_dim, hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout)
        # classification head
        self.classifier = CellClassifier(hidden_dim, n_classes, dropout)

    def forward(self, graph):
        x = graph.node_feature
        enc_out = self.encoder(x)
        h0 = enc_out["H_0"]

        sgmp_out = self.sgmp_gate(graph.g1, h0)
        h_local = sgmp_out["H_L"]

        cls_out = self.classifier(h_local)

        return {"logits": cls_out["logits"],
                "sgmp_emb": h_local,
                "attention": sgmp_out["attention"],
                "gate_values": sgmp_out["gate_val"]}
