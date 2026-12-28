from pathlib import Path
import argparse
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description="Render Figure 7 from the reported component-ablation results.")
parser.add_argument("--output",type=Path,default=ROOT/"output/figures")
OUT=parser.parse_args().output
OUT.mkdir(parents=True,exist_ok=True)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

# ===================== full data for all 7 datasets =====================
model_names = [
    "Full SAMNet",
    "Edge_shuffle",
    "No_spatial_attention",
    "No_geometry_gate",
    "No_residual",
][::-1]

table=pd.read_csv(ROOT/"results/component_ablation/summary.csv")
all_data={}
for ds,rows in table.groupby("dataset",sort=False):
    rows=rows.set_index("model").loc[model_names[::-1]]
    all_data[ds]={}
    for label,metric in (("ACC","acc"),("MacroF1","macro_f1"),("WeightedF1","weighted_f1")):
        all_data[ds][label]=rows[metric+"_mean"].tolist()
        all_data[ds][label+"_err"]=rows[metric+"_std"].tolist()

dataset_list = list(all_data.keys())
# ========== single blue palette (journal style) ==========
base_color = "#2c4d80"
alphas = [1.0, 0.82, 0.68, 0.54, 0.42, 0.30, 0.20]
colors = [base_color]*7

n_datasets = len(dataset_list)
n_models = len(model_names)
bar_height = 0.12
y_pos = np.arange(n_models)

# global font: Arial (SCI standard)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 0.8

fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(22, 11), dpi=150)
axes = axes.flatten()
ax_a, ax_b, ax_c, ax_d, ax_e, ax_f = axes

# ===================== top row (a)(b)(c): absolute metrics =====================
# (a) ACC
for i_ds, ds_name in enumerate(dataset_list):
    offset = bar_height * (i_ds - (n_datasets - 1)/2)
    vals = np.array(all_data[ds_name]["ACC"])[::-1]
    errs = np.array(all_data[ds_name]["ACC_err"])[::-1]
    bars = ax_a.barh(y_pos + offset, vals, height=bar_height, xerr=errs,
                     color=colors[i_ds], alpha=alphas[i_ds], capsize=2)
    # value labels: placed outside the error bars to avoid overlap
    for bar, val, err in zip(bars, vals, errs):
        text_x = bar.get_width() + err + 0.002  # 0.002: horizontal offset, tune as needed
        ax_a.text(text_x, bar.get_y() + bar.get_height()/2,
                  f"{val:.4f}", va="center", fontsize=6)
ax_a.set_yticks(y_pos)
ax_a.set_yticklabels(model_names, fontsize=8)
ax_a.set_xlim(0.85, 1.025)  # leave more x space for the labels
ax_a.set_xlabel("ACC", fontsize=9)
ax_a.set_title("(a)", loc="left", fontsize=11, weight="bold")
ax_a.grid(axis="x", linestyle="--", alpha=0.3)

# (b) Macro-F1
for i_ds, ds_name in enumerate(dataset_list):
    offset = bar_height * (i_ds - (n_datasets - 1)/2)
    vals = np.array(all_data[ds_name]["MacroF1"])[::-1]
    errs = np.array(all_data[ds_name]["MacroF1_err"])[::-1]
    bars = ax_b.barh(y_pos + offset, vals, height=bar_height, xerr=errs,
                     color=colors[i_ds], alpha=alphas[i_ds], capsize=2)
    for bar, val, err in zip(bars, vals, errs):
        text_x = bar.get_width() + err + 0.002
        ax_b.text(text_x, bar.get_y() + bar.get_height()/2,
                  f"{val:.4f}", va="center", fontsize=6)
ax_b.set_yticks(y_pos)
ax_b.set_yticklabels(model_names, fontsize=8)
ax_b.set_xlim(0.80, 1.025)
ax_b.set_xlabel("Macro-F1", fontsize=9)
ax_b.set_title("(b)", loc="left", fontsize=11, weight="bold")
ax_b.grid(axis="x", linestyle="--", alpha=0.3)

# (c) Weighted-F1
for i_ds, ds_name in enumerate(dataset_list):
    offset = bar_height * (i_ds - (n_datasets - 1)/2)
    vals = np.array(all_data[ds_name]["WeightedF1"])[::-1]
    errs = np.array(all_data[ds_name]["WeightedF1_err"])[::-1]
    bars = ax_c.barh(y_pos + offset, vals, height=bar_height, xerr=errs,
                     color=colors[i_ds], alpha=alphas[i_ds], capsize=2)
    for bar, val, err in zip(bars, vals, errs):
        text_x = bar.get_width() + err + 0.002
        ax_c.text(text_x, bar.get_y() + bar.get_height()/2,
                  f"{val:.4f}", va="center", fontsize=6)
ax_c.set_yticks(y_pos)
ax_c.set_yticklabels(model_names, fontsize=8)
ax_c.set_xlim(0.85, 1.025)
ax_c.set_xlabel("Weighted-F1", fontsize=9)
ax_c.set_title("(c)", loc="left", fontsize=11, weight="bold")
ax_c.grid(axis="x", linestyle="--", alpha=0.3)

# ===================== relative change w.r.t. full SAMNet =====================
acc_change = {}
macro_change = {}
weighted_change = {}
for ds_name in dataset_list:
    base_acc = all_data[ds_name]["ACC"][0]
    base_macro = all_data[ds_name]["MacroF1"][0]
    base_weighted = all_data[ds_name]["WeightedF1"][0]
    acc_change[ds_name] = [(v-base_acc)*100 for v in all_data[ds_name]["ACC"]]
    macro_change[ds_name] = [(v-base_macro)*100 for v in all_data[ds_name]["MacroF1"]]
    weighted_change[ds_name] = [(v-base_weighted)*100 for v in all_data[ds_name]["WeightedF1"]]

# (d) Δ ACC (pp)
for i_ds, ds_name in enumerate(dataset_list):
    offset = bar_height * (i_ds - (n_datasets - 1)/2)
    vals = np.array(acc_change[ds_name])[::-1]
    bars = ax_d.barh(y_pos + offset, vals, height=bar_height, color=colors[i_ds], alpha=alphas[i_ds])
    for bar, val in zip(bars, vals):
        gap = 0.1  # gap between the bar and its label, tune as needed
        if val >= 0:
            tx = bar.get_width() + gap
            ha = "left"
        else:
            tx = bar.get_width() - gap
            ha = "right"
        ax_d.text(tx, bar.get_y() + bar.get_height()/2,
                  f"{val:.2f}", va="center", ha=ha, fontsize=6)
ax_d.set_yticks(y_pos)
ax_d.set_yticklabels(model_names, fontsize=8)
ax_d.set_xlabel("Δ ACC (pp)", fontsize=9)
ax_d.set_title("(d)", loc="left", fontsize=11, weight="bold")
ax_d.axvline(x=0, color="black", lw=1.0)
ax_d.grid(axis="x", linestyle="--", alpha=0.3)
ax_d.set_xlim(-4.5, 1.0)

# (e) Δ Macro F1 (pp)
for i_ds, ds_name in enumerate(dataset_list):
    offset = bar_height * (i_ds - (n_datasets - 1)/2)
    vals = np.array(macro_change[ds_name])[::-1]
    bars = ax_e.barh(y_pos + offset, vals, height=bar_height, color=colors[i_ds], alpha=alphas[i_ds])
    for bar, val in zip(bars, vals):
        gap = 0.1
        if val >= 0:
            tx = bar.get_width() + gap
            ha = "left"
        else:
            tx = bar.get_width() - gap
            ha = "right"
        ax_e.text(tx, bar.get_y() + bar.get_height()/2,
                  f"{val:.2f}", va="center", ha=ha, fontsize=6)
ax_e.set_yticks(y_pos)
ax_e.set_yticklabels(model_names, fontsize=8)
ax_e.set_xlabel("Δ Macro F1 (pp)", fontsize=9)
ax_e.set_title("(e)", loc="left", fontsize=11, weight="bold")
ax_e.axvline(x=0, color="black", lw=1.0)
ax_e.grid(axis="x", linestyle="--", alpha=0.3)
ax_e.set_xlim(-4.5, 1.0)

# (f) Δ Weighted F1 (pp)
for i_ds, ds_name in enumerate(dataset_list):
    offset = bar_height * (i_ds - (n_datasets - 1)/2)
    vals = np.array(weighted_change[ds_name])[::-1]
    bars = ax_f.barh(y_pos + offset, vals, height=bar_height, color=colors[i_ds], alpha=alphas[i_ds])
    for bar, val in zip(bars, vals):
        gap = 0.1
        if val >= 0:
            tx = bar.get_width() + gap
            ha = "left"
        else:
            tx = bar.get_width() - gap
            ha = "right"
        ax_f.text(tx, bar.get_y() + bar.get_height()/2,
                  f"{val:.2f}", va="center", ha=ha, fontsize=6)
ax_f.set_yticks(y_pos)
ax_f.set_yticklabels(model_names, fontsize=8)
ax_f.set_xlabel("Δ Weighted F1 (pp)", fontsize=9)
ax_f.set_title("(f)", loc="left", fontsize=11, weight="bold")
ax_f.axvline(x=0, color="black", lw=1.0)
ax_f.grid(axis="x", linestyle="--", alpha=0.3)
ax_f.set_xlim(-4.5, 1.0)

# legend
legend_handles = [Patch(color=base_color, alpha=alphas[i], label=dataset_list[i]) for i in range(n_datasets)]
fig.legend(handles=legend_handles, loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.01), fontsize=7.5)

plt.tight_layout(rect=[0, 0.04, 1, 0.97])

# save PNG+PDF
plt.savefig(OUT / "Figure7_component_ablation.png", dpi=220, bbox_inches="tight")
plt.savefig(OUT / "Figure7_component_ablation.pdf", bbox_inches="tight")
plt.close(fig)
