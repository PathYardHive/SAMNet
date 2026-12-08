import sys
import os
from pathlib import Path
# This script lives in samnet/uncertainty/, so samnet/ must be added to sys.path to import config / graph / ablations
root = Path(__file__).resolve().parent.parent
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import dgl.function as fn
import matplotlib.pyplot as plt
import seaborn as sns

from config import *
from preprocess import XeniumPreprocessor
from graph import SpatialGraphBuilder
from ablations.SGMPNet_Gate import SGMPNet_G

# global plot settings
sns.set_style("whitegrid")
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100

BOUNDARY_CSV_PATH = "./boundary/results/Lung/boundary_error_correction.csv"


def get_boundary_mask(graph, labels):
    """Boundary mask: a cell is a boundary cell when a neighbour has a different ground-truth label."""
    src, dst = graph.g1.edges()
    diff_label = labels[src] != labels[dst]
    boundary_mask = torch.zeros(graph.n_cells, dtype=torch.bool)
    boundary_mask[src[diff_label]] = True
    boundary_mask[dst[diff_label]] = True
    return boundary_mask


def edge_to_node_mean(g, edge_vals):
    """Aggregate edge features into node-level averages."""
    with g.local_scope():
        g.edata['val'] = edge_vals
        g.update_all(fn.copy_e('val', 'm'), fn.mean('m', 'node_val'))
        return g.ndata['node_val']


def main():
    device = DEVICE

    # ========== 1. load data and graph ==========
    print(">>> Loading dataset and graph...")
    dataset = XeniumPreprocessor().load_data()
    graph = SpatialGraphBuilder(dataset).build()

    g1 = graph.g1.to(device)
    labels = graph.labels.to(device)

    # use the raw physical coordinates so every spatial panel aligns
    coords_raw = dataset.cells_filtered[["x_centroid", "y_centroid"]].values
    n_cells = graph.n_cells

    # ========== 2. load the SGMP model and run inference ==========
    print(">>> Loading SGMP checkpoint...")
    gene_dim = dataset.expr_norm.shape[1]
    model = SGMPNet_G(
        in_dim=gene_dim,
        hidden_dim=HIDDEN_DIM,
        n_classes=graph.n_classes,
        num_heads=NUM_HEADS,
        dropout=DROPOUT
    ).to(device)

    if os.path.exists(SAVE_PATH):
        model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
        print(f"Loaded best model from {SAVE_PATH}")
    else:
        print("Warning: Checkpoint not found! Using random weights.")
    model.eval()

    with torch.no_grad():
        output = model(graph)
        logits = output["logits"]

        # 3.1 confidence + prediction
        probs = F.softmax(logits, dim=1)
        confidence, pred_sgmp = torch.max(probs, dim=1)
        confidence = confidence.cpu().numpy()

        # 3.2 normalised attention weights (after edge_softmax)
        attn_edge = output["attention"].mean(dim=1).cpu().numpy()

        # 3.3 gate values: edge level -> node level
        gate_edge = output["gate_values"].mean(dim=(1, 2)).cpu().numpy()
        gate_node = edge_to_node_mean(
            g1, torch.tensor(gate_edge, device=device)
        ).cpu().numpy()

        # 3.4 edge spatial distance
        edge_dist = g1.edata["geo"][:, 2].cpu().numpy()

    true_labels = labels.cpu().numpy()
    boundary_mask = get_boundary_mask(graph, labels).cpu().numpy()
    inner_mask = ~boundary_mask

    # ========== 3. read the boundary correction CSV ==========
    print(">>> Loading boundary correction results...")
    if os.path.exists(BOUNDARY_CSV_PATH):
        boundary_df = pd.read_csv(BOUNDARY_CSV_PATH)
        has_correction_data = True
    else:
        has_correction_data = False
        print("Warning: Boundary correction CSV not found.")

    # ========== 4. draw the 2x2 panels ==========
    print(">>> Plotting...")
    fig, axes = plt.subplots(2, 2, figsize=(18, 15))
    axes = axes.flatten()

    # ---- (a) spatial scatter of confidence over the whole section ----
    ax = axes[0]
    sc = ax.scatter(
        coords_raw[:, 0], coords_raw[:, 1],
        c=confidence,
        cmap='RdYlBu_r',
        vmin=0.5, vmax=1.0,  # clip the colour range to emphasise the confidence contrast
        s=1.2,
        alpha=0.85,
        edgecolors='none',
        rasterized=True
    )
    ax.set_title('(a) SGMP Prediction Confidence', fontsize=15, fontweight='bold', pad=12)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.invert_yaxis()  # match the spatial transcriptomics image coordinate system
    cbar = plt.colorbar(sc, ax=ax, shrink=0.75)
    cbar.set_label('Confidence', fontsize=12)

    # ---- (b) correction status of boundary cells (Fig.4(c) style) ----
    ax = axes[1]
    if has_correction_data:
        # background: all boundary cells (light grey, i.e. originally correct)
        ax.scatter(
            boundary_df["x_centroid"], boundary_df["y_centroid"],
            s=0.8, c="#d9d9d9", alpha=0.4,
            rasterized=True, label="Boundary (Original Correct)"
        )
        # corrected errors (red)
        corrected_df = boundary_df[boundary_df["corrected"]]
        ax.scatter(
            corrected_df["x_centroid"], corrected_df["y_centroid"],
            s=3, c="#d62728", alpha=0.9,
            rasterized=True, label="Corrected by SGMP"
        )
        # remaining errors (blue)
        remaining_df = boundary_df[boundary_df["remaining_error"]]
        ax.scatter(
            remaining_df["x_centroid"], remaining_df["y_centroid"],
            s=3, c="#1f77b4", alpha=0.9,
            rasterized=True, label="Remaining Error"
        )
        ax.legend(frameon=False, fontsize=10, loc="lower right")
    else:
        ax.text(
            0.5, 0.5, 'Boundary correction CSV not found',
            ha='center', va='center', transform=ax.transAxes,
            fontsize=13, color='#666'
        )
    ax.set_title('(b) Boundary Error Correction', fontsize=15, fontweight='bold', pad=12)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.invert_yaxis()  # keep the axis orientation consistent with (a)

    # ---- (c) histogram of the geometry gate ----
    ax = axes[2]
    sns.histplot(
        gate_node[inner_mask], bins=50, kde=True,
        color='#27ae60', label='Inner Cells', alpha=0.45,
        ax=ax, stat='density', linewidth=1.2
    )
    sns.histplot(
        gate_node[boundary_mask], bins=50, kde=True,
        color='#e67e22', label='Boundary Cells', alpha=0.45,
        ax=ax, stat='density', linewidth=1.2
    )
    ax.set_title('(c) Geometry Gate Distribution', fontsize=15, fontweight='bold', pad=12)
    ax.set_xlabel('Gate Value', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3, linestyle='--')

    # ---- (d) attention weight vs spatial distance ----
    ax = axes[3]
    n_sample = min(15000, len(edge_dist))
    idx = np.random.choice(len(edge_dist), n_sample, replace=False)

    ax.scatter(
        edge_dist[idx], attn_edge[idx],
        s=4, alpha=0.35, color='#2c3e50', edgecolors='none'
    )
    # trend line
    z = np.polyfit(edge_dist[idx], attn_edge[idx], 1)
    p = np.poly1d(z)
    x_line = np.linspace(edge_dist.min(), edge_dist.max(), 100)
    ax.plot(
        x_line, p(x_line), color='#c0392b', linewidth=2.5,
        label=f'Trend  slope={z[0]:.4f}'
    )
    ax.set_title('(d) Attention Weight vs Spatial Distance', fontsize=15, fontweight='bold', pad=12)
    ax.set_xlabel('Normalized Spatial Distance', fontsize=12)
    ax.set_ylabel('Attention Weight', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_ylim(bottom=0)  # normalised attention weights are non-negative

    # layout
    plt.tight_layout(pad=3.0)

    # save
    save_dir = Path("./figures")
    save_dir.mkdir(exist_ok=True)
    save_path = save_dir / "uncertainty_visualization_Lung.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.with_suffix('.pdf'), dpi=600, bbox_inches='tight')
    print(f"\nFigure saved to: {save_path.resolve()}")

    plt.show()


if __name__ == "__main__":
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    main()
