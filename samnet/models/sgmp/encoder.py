import sys
from pathlib import Path
# go two levels up from this file: the samnet package root
root = Path(__file__).parent.parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import torch
import torch.nn as nn
from config import *

class InputProjector(nn.Module):
    """
    Input Feature Projection
    expr_norm (N * G)-->Linear-->LayerNorm-->H0 (N 8 d)
    Purpose:
        1. map high-dimensional expression into a shared hidden space
        2. avoid complex expression learning
        3. provide the initial node representation H0 for SGMP
    """

    def __init__(self,in_dim: int,hidden_dim: int= HIDDEN_DIM):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden_dim),nn.LayerNorm(hidden_dim))
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        H0 = self.proj(x)
        return {"H_0": H0}
