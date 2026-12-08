import matplotlib.pyplot as plt
import numpy as np

# ===================== data: taken from the revised Table 1 =====================
datasets = ["Breast_Rep1", "Breast_Sample2", "Lung", "Brain_Alzheimers", "Brain_Glioblastoma", "Kidney", "Pancreas"]
models = ["Baseline", "SAMNet", "GraphSAGE", "GAT", "scDeepSort"]
colors = [
    "#002B5B",   # Baseline
    "#1F4E79",   # SAMNet
    "#4A6F8C",   # GraphSAGE
    "#7FA0B8",   # GAT
    "#B7C7D4"    # scDeepSort
]

# -------- ACC mean & std --------
acc_mean = np.array([
    [0.9395, 0.9567, 0.9259, 0.9298, 0.9459],
    [0.9616, 0.9694, 0.9550, 0.9556, 0.9662],
    [0.9380, 0.9546, 0.9175, 0.9225, 0.9505],
    [0.8967, 0.9085, 0.8859, 0.8913, 0.8483],
    [0.9551, 0.9619, 0.9483, 0.9509, 0.9592],
    [0.9010, 0.9237, 0.8756, 0.8809, 0.9166],
    [0.8954, 0.9252, 0.8704, 0.8768, 0.9149]
])
acc_err = np.array([
    [0.0039, 0.0030, 0.0036, 0.0038, 0.0025],
    [0.0031, 0.0019, 0.0023, 0.0028, 0.0041],
    [0.0040, 0.0032, 0.0059, 0.0042, 0.0036],
    [0.0060, 0.0040, 0.0051, 0.0067, 0.0105],
    [0.0065, 0.0061, 0.0083, 0.0073, 0.0032],
    [0.0107, 0.0031, 0.0173, 0.0116, 0.0067],
    [0.0052, 0.0051, 0.0088, 0.0085, 0.0041]
])

# -------- Macro-F1 mean & std --------
macro_mean = np.array([
    [0.9245, 0.9439, 0.9090, 0.9130, 0.9341],
    [0.9365, 0.9532, 0.9213, 0.9253, 0.9558],
    [0.9074, 0.9311, 0.8850, 0.8918, 0.9181],
    [0.8797, 0.8881, 0.8660, 0.8727, 0.8118],
    [0.9519, 0.9597, 0.9447, 0.9470, 0.9577],
    [0.8870, 0.9081, 0.8613, 0.8724, 0.9071],
    [0.8776, 0.9076, 0.8444, 0.8516, 0.8990]
])
macro_err = np.array([
    [0.0048, 0.0042, 0.0034, 0.0038, 0.0017],
    [0.0061, 0.0050, 0.0069, 0.0073, 0.0069],
    [0.0076, 0.0062, 0.0106, 0.0071, 0.0080],
    [0.0046, 0.0034, 0.0033, 0.0038, 0.0071],
    [0.0032, 0.0045, 0.0041, 0.0038, 0.0024],
    [0.0147, 0.0064, 0.0188, 0.0115, 0.0094],
    [0.0044, 0.0056, 0.0057, 0.0049, 0.0027]
])

# -------- Weighted-F1 mean & std --------
weighted_mean = np.array([
    [0.9406, 0.9571, 0.9275, 0.9312, 0.9459],
    [0.9619, 0.9695, 0.9556, 0.9562, 0.9662],
    [0.9403, 0.9555, 0.9210, 0.9254, 0.9497],
    [0.8982, 0.9093, 0.8878, 0.8928, 0.8427],
    [0.9552, 0.9620, 0.9483, 0.9509, 0.9592],
    [0.9002, 0.9233, 0.8720, 0.8775, 0.9166],
    [0.8964, 0.9258, 0.8718, 0.8780, 0.9148]
])
weighted_err = np.array([
    [0.0039, 0.0030, 0.0037, 0.0038, 0.0025],
    [0.0031, 0.0019, 0.0023, 0.0027, 0.0041],
    [0.0035, 0.0029, 0.0049, 0.0039, 0.0037],
    [0.0063, 0.0041, 0.0056, 0.0070, 0.0120],
    [0.0066, 0.0061, 0.0083, 0.0073, 0.0032],
    [0.0103, 0.0030, 0.0160, 0.0115, 0.0066],
    [0.0051, 0.0051, 0.0087, 0.0086, 0.0041]
])

# ===================== plot settings =====================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['font.size'] = 9

# widen the canvas to leave room for the labels above the bars
fig, axes = plt.subplots(1, 3, figsize=(27, 8.5), dpi=150)
ax_a, ax_b, ax_c = axes
subplot_titles = ["(a)", "(b)", "(c)"]
ylabel_names = ["ACC", "Macro F1", "Weighted F1"]
all_data_mean = [acc_mean, macro_mean, weighted_mean]
all_data_err = [acc_err, macro_err, weighted_err]

bar_width = 0.11  # narrower bars
x = np.arange(len(datasets))

# IMPORTANT: increase the vertical offset per model so the labels never overlap
text_y_offset = [0.003, 0.007, 0.011, 0.015, 0.019]

for idx, ax in enumerate([ax_a, ax_b, ax_c]):
    mean_data = all_data_mean[idx]
    err_data = all_data_err[idx]
    for m_idx, model in enumerate(models):
        offset = bar_width * (m_idx - 2)
        bars = ax.bar(x + offset, mean_data[:, m_idx], width=bar_width,
                      yerr=err_data[:, m_idx], color=colors[m_idx], capsize=3)
        # annotate all 5 models
        for i, bar in enumerate(bars):
            val = mean_data[i, m_idx]
            y_pos = bar.get_height() + err_data[i, m_idx] + text_y_offset[m_idx]
            ax.text(bar.get_x() + bar.get_width() / 2, y_pos,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=4.8)

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=30, fontsize=7)
    ax.set_ylim(0.65, 1.04)   # raise the y-limit to leave room for the labels above
    ax.set_ylabel(ylabel_names[idx], fontsize=9)
    ax.set_title(subplot_titles[idx], loc="left", fontsize=11, weight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

handles = [plt.Rectangle((0,0),1,1, color=colors[i]) for i in range(len(models))]
fig.legend(handles, models, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.01), fontsize=8)
plt.tight_layout(rect=[0, 0.07, 1, 0.96])

plt.savefig("Supp_Fig3_all_label.png", dpi=300, bbox_inches="tight")
plt.savefig("Supp_Fig3_all_label.pdf", bbox_inches="tight")
plt.show()
