import torch
import torch.nn as nn
from config import *

class CellClassifier(nn.Module):
    """
    Cell Type Classifier
    Input: h : (N, hidden_dim)
    Output: logits : (N, n_classes)
    """
    def __init__(self, hidden_dim=HIDDEN_DIM, n_classes=None, dropout=DROPOUT):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes))

        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, h):
        logits = self.classifier(h)
        return {"logits": logits}
