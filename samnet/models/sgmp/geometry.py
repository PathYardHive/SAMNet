import sys
from pathlib import Path
root = Path(__file__).parent.parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import torch
import torch.nn as nn
from config import *

class GeometryEncoder(nn.Module):
    """
    Spatial Geometry Score
    Input: edge_geometry : (E,3),[dx,dy,d]
    Output:e_spa : (E,1)
    """

    def __init__(self, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(3, hidden_dim),nn.GELU(),nn.Linear(hidden_dim, hidden_dim),nn.GELU())
        self.reset_parameters()
    def reset_parameters(self):
        """Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self,edge_geometry):
        return self.encoder(edge_geometry)
