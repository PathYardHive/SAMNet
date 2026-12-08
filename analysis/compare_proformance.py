import numpy as np
import matplotlib.pyplot as plt
# ===================== global journal figure settings =====================
plt.rcParams.update({
    "font.family": ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 10,
    "xtick.labelsize":7,
    "ytick.labelsize":7,
    "legend.fontsize":7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width":0.6,
    "ytick.major.width":0.6,
})
# model order
models_fig6 = ["SAMNet", "Baseline", "scDeepSort", "GraphSAGE", "GAT"]
# the main Fig.6 uses 7 datasets, the supplementary figure uses all 9
fig6_datasets = [
    "Breast_Rep1",
    "Breast_Sample2",
    "Lung",
    "Brain_Alzheime",
    "Brain_Glioblastoma",
    "Kidney",
    "Pancreas"
]
all_datasets = fig6_datasets + ["MERFISH_Lung Adenocarcinoma", "Skin"]
# ---------------------- 5-fold spatial-block CV results (mean, std)  ----------------------
# perf_5fold[dataset][model]["ACC","Macro_F1","Weighted_F1"] = (mean, std)
perf_5fold = {
"Breast_Rep1":{
    "Baseline":{"ACC":(0.9395,0.0039),"Macro_F1":(0.9245,0.0048),"Weighted_F1":(0.9406,0.0039)},
    "SAMNet":{"ACC":(0.9567,0.0030),"Macro_F1":(0.9439,0.0042),"Weighted_F1":(0.9571,0.0030)},
    "GraphSAGE":{"ACC":(0.9259,0.0036),"Macro_F1":(0.9090,0.0034),"Weighted_F1":(0.9275,0.0037)},
    "GAT":{"ACC":(0.9298,0.0038),"Macro_F1":(0.9130,0.0038),"Weighted_F1":(0.9312,0.0038)},
    "scDeepSort":{"ACC":(0.9459,0.0025),"Macro_F1":(0.9341,0.0017),"Weighted_F1":(0.9459,0.0025)},
},
"Breast_Sample2":{
    "Baseline":{"ACC":(0.9616,0.0031),"Macro_F1":(0.9365,0.0061),"Weighted_F1":(0.9619,0.0031)},
    "SAMNet":{"ACC":(0.9694,0.0019),"Macro_F1":(0.9532,0.0050),"Weighted_F1":(0.9695,0.0019)},
    "GraphSAGE":{"ACC":(0.9550,0.0023),"Macro_F1":(0.9213,0.0069),"Weighted_F1":(0.9556,0.0023)},
    "GAT":{"ACC":(0.9556,0.0028),"Macro_F1":(0.9253,0.0073),"Weighted_F1":(0.9562,0.0027)},
    "scDeepSort":{"ACC":(0.9662,0.0041),"Macro_F1":(0.9558,0.0069),"Weighted_F1":(0.9662,0.0041)},
},
"Lung":{
    "Baseline":{"ACC":(0.9380,0.0040),"Macro_F1":(0.9074,0.0076),"Weighted_F1":(0.9403,0.0035)},
    "SAMNet":{"ACC":(0.9546,0.0032),"Macro_F1":(0.9311,0.0062),"Weighted_F1":(0.9555,0.0029)},
    "GraphSAGE":{"ACC":(0.9175,0.0059),"Macro_F1":(0.8850,0.0106),"Weighted_F1":(0.9210,0.0049)},
    "GAT":{"ACC":(0.9225,0.0042),"Macro_F1":(0.8918,0.0071),"Weighted_F1":(0.9254,0.0039)},
    "scDeepSort":{"ACC":(0.9505,0.0036),"Macro_F1":(0.9181,0.0080),"Weighted_F1":(0.9497,0.0037)},
},
"Brain_Alzheime":{
    "Baseline":{"ACC":(0.8967,0.0060),"Macro_F1":(0.8797,0.0046),"Weighted_F1":(0.8982,0.0063)},
    "SAMNet":{"ACC":(0.9085,0.0040),"Macro_F1":(0.8881,0.0034),"Weighted_F1":(0.9093,0.0041)},
    "GraphSAGE":{"ACC":(0.8859,0.0051),"Macro_F1":(0.8660,0.0033),"Weighted_F1":(0.8878,0.0056)},
    "GAT":{"ACC":(0.8913,0.0067),"Macro_F1":(0.8727,0.0038),"Weighted_F1":(0.8928,0.0070)},
    "scDeepSort":{"ACC":(0.8483,0.0105),"Macro_F1":(0.8118,0.0071),"Weighted_F1":(0.8427,0.0120)},
},
"Brain_Glioblastoma":{
    "Baseline":{"ACC":(0.9551,0.0065),"Macro_F1":(0.9519,0.0032),"Weighted_F1":(0.9552,0.0066)},
    "SAMNet":{"ACC":(0.9619,0.0061),"Macro_F1":(0.9597,0.0045),"Weighted_F1":(0.9620,0.0061)},
    "GraphSAGE":{"ACC":(0.9483,0.0083),"Macro_F1":(0.9447,0.0041),"Weighted_F1":(0.9483,0.0083)},
    "GAT":{"ACC":(0.9509,0.0073),"Macro_F1":(0.9470,0.0038),"Weighted_F1":(0.9509,0.0073)},
    "scDeepSort":{"ACC":(0.9592,0.0032),"Macro_F1":(0.9577,0.0024),"Weighted_F1":(0.9592,0.0032)},
},
"Kidney":{
    "Baseline":{"ACC":(0.9010,0.0107),"Macro_F1":(0.8870,0.0147),"Weighted_F1":(0.9002,0.0103)},
    "SAMNet":{"ACC":(0.9237,0.0031),"Macro_F1":(0.9081,0.0064),"Weighted_F1":(0.9233,0.0030)},
    "GraphSAGE":{"ACC":(0.8756,0.0173),"Macro_F1":(0.8613,0.0188),"Weighted_F1":(0.8720,0.0160)},
    "GAT":{"ACC":(0.8809,0.0116),"Macro_F1":(0.8724,0.0115),"Weighted_F1":(0.8775,0.0115)},
    "scDeepSort":{"ACC":(0.9166,0.0067),"Macro_F1":(0.9071,0.0094),"Weighted_F1":(0.9166,0.0066)},
},
"Pancreas":{
    "Baseline":{"ACC":(0.8954,0.0052),"Macro_F1":(0.8776,0.0044),"Weighted_F1":(0.8964,0.0051)},
    "SAMNet":{"ACC":(0.9252,0.0051),"Macro_F1":(0.9076,0.0056),"Weighted_F1":(0.9258,0.0051)},
    "GraphSAGE":{"ACC":(0.8704,0.0088),"Macro_F1":(0.8444,0.0057),"Weighted_F1":(0.8718,0.0087)},
    "GAT":{"ACC":(0.8768,0.0085),"Macro_F1":(0.8516,0.0049),"Weighted_F1":(0.8780,0.0086)},
    "scDeepSort":{"ACC":(0.9149,0.0041),"Macro_F1":(0.8990,0.0027),"Weighted_F1":(0.9148,0.0041)},
},
"MERFISH_Lung Adenocarcinoma":{
    "Baseline":{"ACC":(0.8654,0.0185),"Macro_F1":(0.8245,0.0230),"Weighted_F1":(0.8677,0.0187)},
    "SAMNet":{"ACC":(0.8731,0.0176),"Macro_F1":(0.8294,0.0147),"Weighted_F1":(0.8744,0.0176)},
    "GraphSAGE":{"ACC":(0.8530,0.0123),"Macro_F1":(0.8134,0.0202),"Weighted_F1":(0.8555,0.0130)},
    "GAT":{"ACC":(0.8660,0.0154),"Macro_F1":(0.8314,0.0201),"Weighted_F1":(0.8680,0.0158)},
    "scDeepSort":{"ACC":(0.8689,0.0150),"Macro_F1":(0.8337,0.0140),"Weighted_F1":(0.8685,0.0152)},
},
"Skin":{
    "Baseline":{"ACC":(0.9424,0.0066),"Macro_F1":(0.8173,0.0876),"Weighted_F1":(0.9441,0.0070)},
    "SAMNet":{"ACC":(0.9506,0.0105),"Macro_F1":(0.8490,0.0663),"Weighted_F1":(0.9508,0.0107)},
    "GraphSAGE":{"ACC":(0.9442,0.0110),"Macro_F1":(0.8364,0.0708),"Weighted_F1":(0.9451,0.0111)},
    "GAT":{"ACC":(0.9463,0.0101),"Macro_F1":(0.8407,0.0625),"Weighted_F1":(0.9472,0.0102)},
    "scDeepSort":{"ACC":(0.9513,0.0129),"Macro_F1":(0.8529,0.0557),"Weighted_F1":(0.9498,0.0142)},
},
}


def _draw_heatmap_ax(ax):
    """Internal helper: draw the Fig.6 heatmap logic on the given axes."""
    n_row = len(models_fig6)
    n_col = len(fig6_datasets)
    mat_f1 = np.zeros((n_row, n_col))
    delta_list = []
    for i, mod in enumerate(models_fig6):
        row_delta = []
        for j, ds in enumerate(fig6_datasets):
            mean_f1,_ = perf_5fold[ds][mod]["Macro_F1"]
            mat_f1[i,j] = mean_f1
            base_mean,_ = perf_5fold[ds]["Baseline"]["Macro_F1"]
            row_delta.append(mean_f1 - base_mean)
        delta_list.append(np.mean(row_delta))

    im = ax.imshow(mat_f1, cmap="YlGnBu", vmin=0.68, vmax=0.98)
    for i in range(n_row):
        for j in range(n_col):
            ax.text(j, i, f"{mat_f1[i,j]:.4f}", ha="center", va="center", fontsize=7.2, fontweight="bold")
    ax.set_xticks(np.arange(n_col))
    ax.set_xticklabels(fig6_datasets, rotation=32, ha="right")
    ax.set_yticks(np.arange(n_row))
    ax.set_yticklabels(models_fig6)
    ax.set_title("5‑fold mean Macro‑F1 heatmap")
    # right panel: average gain of each model over Baseline
    for i, d in enumerate(delta_list):
        ax.text(n_col + 0.18, i, f"{d:.3f}", ha="left", va="center", fontsize=6.5)
    ax.text(n_col+0.18, -0.62, "Mean Δ\n(Model vs Baseline)", ha="left", va="bottom", fontsize=7)
    ax.set_xlim(-0.5, n_col+0.9)
    return im


def _draw_gainbar_ax(ax):
    """Internal helper: draw the Fig.7 gain bars on the given axes with value labels."""
    ds_full = fig6_datasets + ["MERFISH_Lung Adenocarcinoma","Skin"]
    gain_vals = []
    gain_std = []
    for ds in ds_full:
        sam_mean, sam_std = perf_5fold[ds]["SAMNet"]["Macro_F1"]
        base_mean, _ = perf_5fold[ds]["Baseline"]["Macro_F1"]
        delta = sam_mean - base_mean
        gain_vals.append(delta)
        gain_std.append(sam_std)
    x_arr = np.arange(len(ds_full))
    bar_color = "#EE7733"
    bar_w = 0.3
    bars = ax.bar(x_arr, gain_vals, color=bar_color, width=bar_w, edgecolor="black", linewidth=0.4)
    ax.errorbar(x_arr, gain_vals, yerr=gain_std, fmt="none", c="black", capsize=2, elinewidth=0.6)
    ax.axhline(y=0, linestyle="--", color="#333333", lw=0.7)

    offset = 0.006  # vertical offset of the label from the bar top
    for idx, bar in enumerate(bars):
        val = gain_vals[idx]
        # place the label above or below the bar depending on the sign
        va_pos = "bottom" if val >= 0 else "top"
        y_pos = val + offset if val >= 0 else val - offset
        ax.text(bar.get_x() + bar.get_width()/2., y_pos,
                f"{val:.3f}",
                ha="center", va=va_pos, fontsize=6.2)

    ax.set_xticks(x_arr)
    ax.set_xticklabels(ds_full, rotation=38, ha="right")
    ax.set_ylabel("Macro‑F1 Gain (SAMNet − Baseline)")
    ax.set_title("SAMNet gain across 5‑fold CV (error bar: std)")
    ax.grid(axis="y", alpha=0.22)


def plot_fig6_heatmap():
    """Original standalone Fig.6 heatmap, kept for backward compatibility."""
    fig, ax = plt.subplots(figsize=(8.2,3.4), constrained_layout=True)
    im = _draw_heatmap_ax(ax)
    cbar = fig.colorbar(im, ax=ax, shrink=0.9, pad = 0.0005)
    cbar.set_label("Macro‑F1 (5‑fold mean)", fontsize=7)
    plt.savefig("Fig6_5fold.png", dpi=600, bbox_inches="tight")
    plt.savefig("Fig6_5fold.pdf", bbox_inches="tight")
    plt.close()
    print("Fig6_5fold saved")


def plot_fig7_gain_bar():
    """Original standalone Fig.7 bar chart, kept for backward compatibility."""
    fig, ax = plt.subplots(figsize=(6.0,3.3), constrained_layout=True)
    _draw_gainbar_ax(ax)
    plt.savefig("Fig7_5fold.png", dpi=600, bbox_inches="tight")
    plt.savefig("Fig7_5fold.pdf", bbox_inches="tight")
    plt.close()
    print("Fig7_5fold saved")


def plot_fig6_fig7_combined():
    """Combined figure: (a) heatmap, (b) gain bars, 1 row x 2 columns."""
    fig, (ax_a, ax_b) = plt.subplots(nrows=1, ncols=2, figsize=(14.0, 4.2), constrained_layout=True)

    im = _draw_heatmap_ax(ax_a)
    cbar = fig.colorbar(im, ax=ax_a, shrink=0.85, pad=0.01)
    cbar.set_label("Macro‑F1 (5‑fold mean)", fontsize=7)
    ax_a.text(-0.12, 1.03, "(a)", transform=ax_a.transAxes, fontweight='bold', fontsize=11)

    _draw_gainbar_ax(ax_b)
    ax_b.text(-0.12, 1.03, "(b)", transform=ax_b.transAxes, fontweight='bold', fontsize=11)

    plt.savefig("Fig_combined_ab.png", dpi=600, bbox_inches="tight")
    plt.savefig("Fig_combined_ab.pdf", bbox_inches="tight")
    plt.close()
    print("Combined Figure (a)(b) saved as Fig_combined_ab")


def plot_supp_heatmap():
    """Supplementary figure: 5-fold mean macro-F1 heatmap over all 9 datasets."""
    models = ["SAMNet", "Baseline", "scDeepSort", "GraphSAGE", "GAT"]
    sup_ds = all_datasets
    n_row = len(models)
    n_col = len(sup_ds)
    mat_f1 = np.zeros((n_row, n_col))
    delta_list = []
    for i, mod in enumerate(models):
        row_delta = []
        for j, ds in enumerate(sup_ds):
            mean_f1,_ = perf_5fold[ds][mod]["Macro_F1"]
            mat_f1[i,j] = mean_f1
            base_mean,_ = perf_5fold[ds]["Baseline"]["Macro_F1"]
            row_delta.append(mean_f1 - base_mean)
        delta_list.append(np.mean(row_delta))
    fig, ax = plt.subplots(figsize=(10.4, 3.6), constrained_layout=True)
    im = ax.imshow(mat_f1, cmap="YlGnBu", vmin=0.68, vmax=0.98)
    for i in range(n_row):
        for j in range(n_col):
            ax.text(j, i, f"{mat_f1[i,j]:.3f}", ha="center", va="center", fontsize=7.0, fontweight="bold")
    ax.set_xticks(np.arange(n_col))
    ax.set_xticklabels(sup_ds, rotation=34, ha="right")
    ax.set_yticks(np.arange(n_row))
    ax.set_yticklabels(models)
    ax.set_title("All‑dataset 5‑fold mean Macro‑F1 heatmap")
    for i, d in enumerate(delta_list):
        ax.text(n_col + 0.18, i, f"{d:.3f}", ha="left", va="center", fontsize=6.2)
    ax.text(n_col+0.18, -0.65, "Mean Δ\n(Model vs Baseline)", ha="left", va="bottom", fontsize=6.5)
    ax.set_xlim(-0.5, n_col + 1.0)
    cbar = fig.colorbar(im, ax=ax, shrink=0.92, pad=0.0005)
    cbar.set_label("Macro‑F1 (5‑fold mean)", fontsize=6.5)
    plt.savefig("Supp_Fig_5fold_heatmap.png", dpi=600, bbox_inches="tight")
    plt.savefig("Supp_Fig_5fold_heatmap.pdf", bbox_inches="tight")
    plt.close()
    print("Supp_Fig_5fold_heatmap saved")


if __name__ == "__main__":
    # original standalone output
    # plot_fig6_heatmap()
    # plot_fig7_gain_bar()

    # generate the combined (a)(b) figure
    plot_fig6_fig7_combined()

    plot_supp_heatmap()
