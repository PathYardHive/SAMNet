import sys
from pathlib import Path
root = Path(__file__).parent.parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import *

class ExpressionAttention(nn.Module):
    """
    Expression Attention
    e_exp = a^T [Wh_i || Wh_j]
    """

    def __init__(self, hidden_dim=HIDDEN_DIM, num_heads=NUM_HEADS):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.attn = nn.Linear(hidden_dim * 2,1,bias=False)
        self.reset_parameters()

    def reset_parameters(self):
            nn.init.xavier_uniform_(self.attn.weight)

    def forward(self,h_src,h_dst):
        edge_feat = torch.cat([h_src,h_dst],dim=-1)
        score = self.attn(edge_feat)
        e_exp = F.leaky_relu(score, negative_slope=0.2).squeeze(-1)

        return e_exp

class SpatialAttention(nn.Module):
    def __init__(self, hidden_dim=HIDDEN_DIM, num_heads=NUM_HEADS):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_heads)
        )

    def forward(self, geo_emb):
        score = self.attn(geo_emb)
        e_spa = F.leaky_relu(score, negative_slope=0.2)

        return e_spa
