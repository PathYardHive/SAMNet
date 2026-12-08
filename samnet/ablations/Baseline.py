import sys
from pathlib import Path
root = Path(__file__).parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import torch
import torch.nn as nn
from models.sgmp.encoder import InputProjector
from config import *
from models.classifier import CellClassifier

class BaselineNet(nn.Module):

    def __init__(self, in_dim, hidden_dim, n_classes, dropout):
        super(BaselineNet, self).__init__()
        self.encoder = InputProjector(in_dim,hidden_dim)
        self.classifier = CellClassifier(hidden_dim, n_classes, dropout)

    def forward(self,graph):
        x = graph.node_feature
        encoder_out = self.encoder(x)
        h0=encoder_out["H_0"]
        cls_ret=self.classifier(h0)

        return {"logits":cls_ret["logits"], "embedding":h0}
