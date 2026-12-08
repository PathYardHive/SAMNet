import sys
from pathlib import Path
root = Path(__file__).parent.parent.parent
current_dir = Path(__file__).parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.function as fn
from dgl.nn.functional import edge_softmax
from config import *
from geometry import GeometryEncoder
from attention import ExpressionAttention, SpatialAttention

class SGMPLayer(nn.Module):
    """
    Spatial Geometry-aware Message Passing
    Pipeline: Expression Feature-->Input Projection-->Geometry Encoding-->Message Construction-->
              Spatial-aware Attention-->Edge Softmax-->Neighborhood Aggregation-->Residual + LayerNorm-->Output Feature
    """

    def __init__(self,in_dim,hidden_dim=HIDDEN_DIM, num_heads=NUM_HEADS, dropout=DROPOUT):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim
        # Input Projection
        self.input_proj = nn.Linear(in_dim,hidden_dim * num_heads,bias=False)
        # Geometry Encoder
        self.geometry_encoder = GeometryEncoder(hidden_dim)
        # Expression Projection for Gate
        self.expr_gate = nn.Linear(hidden_dim * num_heads,hidden_dim * num_heads,bias=False)
        # Expression Attention
        self.expression_attention = ExpressionAttention(hidden_dim, num_heads)
        # Spatial Attention
        self.spatial_attention = SpatialAttention(hidden_dim,num_heads)
        # Geometry -> Message Projection
        self.geo_proj = nn.Linear(hidden_dim,hidden_dim * num_heads,bias=False)
        # Geometry Gate
        # Geometry Projection
        self.geo_gate = nn.Linear(hidden_dim,hidden_dim * num_heads,bias=False)

        # β: spatial attention weight
        self.beta = nn.Parameter(torch.ones(num_heads) * INIT_BETA)
        # η: spatial message weight
        self.eta = nn.Parameter(torch.tensor(INIT_ETA))
        self.lambda_res = nn.Parameter(torch.tensor(1.0))

        self.out_proj = nn.Linear(hidden_dim*num_heads, hidden_dim, bias=False)
        # Output
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
        self.attn_drop = nn.Dropout(0.1)

        # Edge Feature Cache
        # self.geo_emb = None
        self.reset_parameters()

    def reset_parameters(self):
        """
        Xavier Initialization
        """
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.xavier_uniform_(self.geo_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.xavier_uniform_(self.expr_gate.weight)
        nn.init.xavier_uniform_(self.geo_gate.weight)
        if isinstance(self.beta, nn.Parameter):
            nn.init.constant_(self.beta, 1.0)
        if isinstance(self.eta, nn.Parameter):
            nn.init.constant_(self.eta, 1.0)

    def edge_func(self, edges):
        # 1. Expression Attention
        h_src = edges.src["Wh"]
        h_dst = edges.dst["Wh"]
        e_exp = self.expression_attention(h_src, h_dst)

        # 2. Spatial Attention
        if SGMP_MODE=="no_spatial_attention":
            e = e_exp
        else:
            e_spa = self.spatial_attention(edges.data["geo_emb"])
            beta = torch.sigmoid(self.beta).view(1, -1)
            e = e_exp + beta * e_spa

        # 3. GEO message (fusion inside SAME function)
        if SGMP_MODE=="no_geo_gate":
            gate = torch.sigmoid(edges.src["expr_gate"])
        else:
            gate = torch.sigmoid(edges.data["geo_gate"] + edges.src["expr_gate"])

        msg = gate * h_src

        return {"e": e, "msg": msg, "gate_val": gate}

    def forward(self, graph, x):
        """
        Parameters: graph : DGLGraphx :(N,in_dim)
        Returns: h :(N,hidden_dim), alpha :edge attention, geo_emb :geometry embedding
        """
        with graph.local_scope():
            # 1 Input Projection
            Wh = self.input_proj(x).reshape(-1, self.num_heads, self.head_dim)
            graph.ndata["Wh"] = Wh
            expr_gate = self.expr_gate(graph.ndata["Wh"].reshape(-1,self.hidden_dim*self.num_heads))
            graph.ndata["expr_gate"] = expr_gate.reshape(-1,self.num_heads,self.head_dim)
            geo_emb = self.geometry_encoder(graph.edata["geo"]) # pre-compute the geometry encoding
            geo_gate = self.geo_gate(geo_emb)
            graph.edata["geo_gate"] = geo_gate.reshape(-1,self.num_heads,self.head_dim)
            graph.edata["geo_emb"] = geo_emb
            # Edge Attention
            graph.apply_edges(self.edge_func)

            gate_val_tensor = graph.edata["gate_val"]
            # Edge Softmax
            alpha_raw = edge_softmax(graph,graph.edata["e"])
            alpha = self.attn_drop(alpha_raw)
            graph.edata["alpha"] = alpha.unsqueeze(-1)
            # Message Construction
            graph.edata["msg"] = graph.edata["msg"] * graph.edata["alpha"]
            # Message Passing
            graph.update_all(fn.copy_e("msg", "m"), fn.sum("m", "agg"))
            # Aggregation
            HL = graph.ndata["agg"].reshape(-1, self.hidden_dim * self.num_heads)
            HL=self.out_proj(HL)
            # Residual
            if SGMP_MODE=="no_residual":
                HL = HL
            else:
                HL = self.lambda_res * HL + x
            # LayerNorm
            HL = self.norm(HL)
            # Activation
            HL = self.activation(HL)
            # Dropout
            HL = self.dropout(HL)


        return {
            "H_L": HL,
            "attention": alpha,
            "gate_val": gate_val_tensor}
