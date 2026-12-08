import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

# ---------------------- data ----------------------
datasets = ["Dataset 1(Breast)", "Dataset 2(Breast)", "Dataset 3(Lung)"]
ablation_names = [
    "Full SAMNet",
    "Edge Shuffle",
    "No_spatial_attention",
    "No_geo_gate",
    "No_residual"
]
acc_data = np.array([
    [0.9570, 0.9714, 0.9566],
    [0.9414, 0.9611, 0.9342],
    [0.9464, 0.9619, 0.9377],
    [0.9581, 0.9708, 0.9540],
    [0.9533, 0.9673, 0.9485]
])
macrof1_data = np.array([
    [0.9471, 0.9585, 0.9363],
    [0.9254, 0.9420, 0.9120],
    [0.9347, 0.9422, 0.9134],
    [0.9481, 0.9588, 0.9350],
    [0.9428, 0.9508, 0.9291]
])
weightedf1_data = np.array([
    [0.9575, 0.9714, 0.9575],
    [0.9423, 0.9613, 0.9358],
    [0.9470, 0.9621, 0.9389],
    [0.9586, 0.9708, 0.9550],
    [0.9538, 0.9674, 0.9498]
])

variant_names = [
    "Edge Shuffle",
    "No_spatial_attention",
    "No_geo_gate",
    "No_residual"
]
delta_acc = np.array([
    [-1.56, -1.03, -2.24],
    [-1.06, -0.95, -1.89],
    [+0.11, -0.06, -0.26],
    [-0.37, -0.41, -0.81]
])
delta_macro = np.array([
    [-2.17, -1.65, -2.43],
    [-1.24, -1.63, -2.29],
    [+0.10, +0.03, -0.13],
    [-0.43, -0.77, -0.72]
])
delta_weighted = np.array([
    [-1.52, -1.01, -2.17],
    [-1.05, -0.93, -1.86],
    [+0.11, -0.06, -0.25],
    [-0.37, -0.40, -0.77]
])

model_colors = ["#405E93", "#7398C6", "#B0B4B8", "#609966", "#c88060"]
ds_colors = ["#0072B2", "#E69F00", "#009E73"]

barh_w = 0.25
y_ablate = np.arange(len(ablation_names))
y_var = np.arange(len(variant_names))

fig, axes = plt.subplots(2, 3, figsize=(24, 12))
plt.subplots_adjust(bottom=0.18, hspace=0.35, wspace=0.38)

top_data = [acc_data, macrof1_data, weightedf1_data]
top_xlabel = ["ACC", "Macro‑F1", "Weighted‑F1"]
bottom_data = [delta_acc, delta_macro, delta_weighted]
bottom_xlabel = ["ACC change (%)", "Macro‑F1 change (%)", "Weighted‑F1 change (%)"]

# ========== top row: horizontal bars ==========
for col in range(3):
    ax = axes[0, col]
    mat = top_data[col]
    for d_idx in range(3):
        ypos = y_ablate + d_idx*barh_w
        bars = ax.barh(ypos, mat[:,d_idx], height=barh_w, color=ds_colors[d_idx])
        for bar in bars:
            val = bar.get_width()
            ax.text(val + 0.0008, bar.get_y()+barh_w/2,
                    f"{val:.4f}", va="center", ha="left", fontsize=7.5)
    ax.set_yticks(y_ablate + barh_w)
    ax.set_yticklabels(ablation_names, fontsize=9)
    ax.set_xlim(0.90, 1.00)
    ax.set_xlabel(top_xlabel[col], fontsize=11)
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.13, 1.03, f"({chr(97+col)})", transform=ax.transAxes, fontsize=14, weight='bold')

# ========== bottom row: relative reduction bars (unchanged) ==========
for col in range(3):
    ax = axes[1, col]
    delta_mat = bottom_data[col]
    for d_idx in range(3):
        y_pos = y_var + d_idx*barh_w
        bars = ax.barh(y_pos, delta_mat[:, d_idx], height=barh_w, color=ds_colors[d_idx])
        for idx, bar in enumerate(bars):
            w = bar.get_width()
            if w < 0:
                tx = w - 0.12
                ha = "right"
            else:
                tx = w + 0.12
                ha = "left"
            ax.text(tx, bar.get_y()+barh_w/2,
                    f"{w:.2f}%", va="center", ha=ha, fontsize=7.5)
    ax.set_yticks(y_var + barh_w)
    ax.set_yticklabels(variant_names, fontsize=9)
    ax.axvline(x=0, color="black", lw=1)
    ax.set_xlabel(bottom_xlabel[col], fontsize=11)
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.13, 1.03, f"({chr(100+col)})", transform=ax.transAxes, fontsize=14, weight='bold')

# legend
ds_handles = [Patch(color=ds_colors[i], label=datasets[i]) for i in range(3)]
leg = fig.legend(ds_handles, datasets, loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5,0.06))

plt.savefig("./figures/ablation_combined.png",dpi=300,bbox_inches="tight")
plt.savefig("./figures/ablation_combined.pdf",dpi=300,bbox_inches="tight")
plt.show()
