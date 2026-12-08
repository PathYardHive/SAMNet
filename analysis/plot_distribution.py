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

all_data = {
    "Breast_Rep1": {
        "ACC": [0.9567, 0.9420, 0.9421, 0.9570, 0.9535],
        "ACC_err": [0.0030, 0.0040, 0.0037, 0.0032, 0.0033],
        "MacroF1": [0.9439, 0.9270, 0.9276, 0.9441, 0.9408],
        "MacroF1_err": [0.0042, 0.0051, 0.0032, 0.0048, 0.0031],
        "WeightedF1": [0.9571, 0.9426, 0.9429, 0.9574, 0.9541],
        "WeightedF1_err": [0.0030, 0.0039, 0.0036, 0.0031, 0.0032],
    },
    "Breast_Sample2": {
        "ACC": [0.9694, 0.9591, 0.9600, 0.9677, 0.9666],
        "ACC_err": [0.0019, 0.0022, 0.0027, 0.0031, 0.0017],
        "MacroF1": [0.9532, 0.9382, 0.9389, 0.9502, 0.9483],
        "MacroF1_err": [0.0050, 0.0040, 0.0038, 0.0041, 0.0043],
        "WeightedF1": [0.9695, 0.9593, 0.9602, 0.9678, 0.9667],
        "WeightedF1_err": [0.0019, 0.0022, 0.0026, 0.0031, 0.0016],
    },
    "Lung": {
        "ACC": [0.9546, 0.9351, 0.9368, 0.9540, 0.9512],
        "ACC_err": [0.0032, 0.0021, 0.0022, 0.0033, 0.0041],
        "MacroF1": [0.9311, 0.9086, 0.9098, 0.9312, 0.9266],
        "MacroF1_err": [0.0062, 0.0062, 0.0054, 0.0059, 0.0061],
        "WeightedF1": [0.9555, 0.9365, 0.9381, 0.9548, 0.9523],
        "WeightedF1_err": [0.0029, 0.0020, 0.0025, 0.0030, 0.0038],
    },
    "Brain_Alzheimers": {
        "ACC": [0.9085, 0.8829, 0.8856, 0.9087, 0.9046],
        "ACC_err": [0.0040, 0.0056, 0.0080, 0.0036, 0.0062],
        "MacroF1": [0.8881, 0.8602, 0.8633, 0.8886, 0.8863],
        "MacroF1_err": [0.0034, 0.0025, 0.0043, 0.0016, 0.0060],
        "WeightedF1": [0.9093, 0.8843, 0.8868, 0.9094, 0.9057],
        "WeightedF1_err": [0.0041, 0.0061, 0.0082, 0.0039, 0.0062],
    },
    "Brain_Glioblastoma": {
        "ACC": [0.9619, 0.9529, 0.9538, 0.9615, 0.9573],
        "ACC_err": [0.0061, 0.0061, 0.0060, 0.0069, 0.0068],
        "MacroF1": [0.9597, 0.9504, 0.9502, 0.9594, 0.9536],
        "MacroF1_err": [0.0045, 0.0036, 0.0028, 0.0056, 0.0029],
        "WeightedF1": [0.9620, 0.9529, 0.9538, 0.9615, 0.9573],
        "WeightedF1_err": [0.0061, 0.0061, 0.0060, 0.0069, 0.0069],
    },
    "Kidney": {
        "ACC": [0.9237, 0.8905, 0.8934, 0.9220, 0.9198],
        "ACC_err": [0.0031, 0.0062, 0.0053, 0.0049, 0.0046],
        "MacroF1": [0.9081, 0.8788, 0.8807, 0.9067, 0.9031],
        "MacroF1_err": [0.0064, 0.0071, 0.0081, 0.0086, 0.0068],
        "WeightedF1": [0.9233, 0.8890, 0.8921, 0.9216, 0.9193],
        "WeightedF1_err": [0.0030, 0.0061, 0.0052, 0.0050, 0.0045],
    },
    "Pancreas": {
        "ACC": [0.9252, 0.8948, 0.8943, 0.9242, 0.9119],
        "ACC_err": [0.0051, 0.0064, 0.0068, 0.0062, 0.0082],
        "MacroF1": [0.9076, 0.8785, 0.8753, 0.9067, 0.8958],
        "MacroF1_err": [0.0056, 0.0043, 0.0040, 0.0066, 0.0070],
        "WeightedF1": [0.9258, 0.8957, 0.8953, 0.9247, 0.9124],
        "WeightedF1_err": [0.0051, 0.0065, 0.0068, 0.0062, 0.0082],
    },
}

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
plt.rcParams['font.family'] = 'Arial'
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
ax_b.set_xlim(0.85, 1.025)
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
    acc_change[ds_name] = [(v-base_acc)/base_acc*100 for v in all_data[ds_name]["ACC"]]
    macro_change[ds_name] = [(v-base_macro)/base_macro*100 for v in all_data[ds_name]["MacroF1"]]
    weighted_change[ds_name] = [(v-base_weighted)/base_weighted*100 for v in all_data[ds_name]["WeightedF1"]]

# (d) ACC change (%)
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
ax_d.set_xlabel("ACC change (%)", fontsize=9)
ax_d.set_title("(d)", loc="left", fontsize=11, weight="bold")
ax_d.axvline(x=0, color="black", lw=1.0)
ax_d.grid(axis="x", linestyle="--", alpha=0.3)
ax_d.set_xlim(-4.5, 1.0)

# (e) Macro-F1 change (%)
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
ax_e.set_xlabel("Macro-F1 change (%)", fontsize=9)
ax_e.set_title("(e)", loc="left", fontsize=11, weight="bold")
ax_e.axvline(x=0, color="black", lw=1.0)
ax_e.grid(axis="x", linestyle="--", alpha=0.3)
ax_e.set_xlim(-4.5, 1.0)

# (f) Weighted-F1 change (%)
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
ax_f.set_xlabel("Weighted-F1 change (%)", fontsize=9)
ax_f.set_title("(f)", loc="left", fontsize=11, weight="bold")
ax_f.axvline(x=0, color="black", lw=1.0)
ax_f.grid(axis="x", linestyle="--", alpha=0.3)
ax_f.set_xlim(-4.5, 1.0)

# legend
legend_handles = [Patch(color=base_color, alpha=alphas[i], label=dataset_list[i]) for i in range(n_datasets)]
fig.legend(handles=legend_handles, loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.01), fontsize=7.5)

plt.tight_layout(rect=[0, 0.04, 1, 0.97])

# save PNG+PDF
plt.savefig("ablation_all_datasets.png", dpi=300, bbox_inches="tight")
plt.savefig("ablation_all_datasets.pdf", bbox_inches="tight")
plt.show()
