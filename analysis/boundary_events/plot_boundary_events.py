"""Render Figure 6 and the matching supplementary boundary figures."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BLUE = "#176589"
RED = "#AB422B"
INK = "#202832"
SOFT = "#52606C"
GRID = "#DBE1E5"
LABELS = {
    "Adipocyte": "Adipocyte", "Alveolar_Epithelium": "Alveolar epithelium",
    "B_Cell": "B cell", "Basal_Secretory": "Basal secretory", "Basal_Tumor": "Basal tumor",
    "Bronchial_Epithelium": "Bronchial epithelium", "CAF": "CAF", "CD4_T": "CD4 T",
    "CD8_NK": "CD8/NK", "Dendritic_Cell": "Dendritic cell", "Endothelial": "Endothelial",
    "Luminal_Proliferating": "Luminal proliferating", "Luminal_Tumor": "Luminal tumor",
    "Lung_Adenocarcinoma": "Lung adenocarcinoma", "Lung_Cancer_Proliferating": "Prolif. lung cancer",
    "Macrophage": "Macrophage", "Mast_Cell": "Mast cell", "Pericyte": "Pericyte",
    "Plasma_Cell": "Plasma cell", "Treg": "Treg", "Vascular_Smooth_Muscle": "Vasc. smooth muscle",
}
SHORT = {
    **LABELS, "Basal_Secretory": "Basal secr.", "Luminal_Proliferating": "Luminal prolif.",
    "Endothelial": "Endoth.", "Macrophage": "Macroph.", "Plasma_Cell": "Plasma",
    "Alveolar_Epithelium": "Alveolar epith.", "Bronchial_Epithelium": "Bronchial epith.",
    "Dendritic_Cell": "Dendritic", "Lung_Adenocarcinoma": "Lung adeno.",
    "Lung_Cancer_Proliferating": "Lung prolif.", "Vascular_Smooth_Muscle": "Vasc. smooth m.",
}
FIGURES = {
    "Breast_Rep1": ("6", "Breast Rep1"),
    "Breast_Sample2": ("S8", "Breast Sample2"),
    "Lung": ("S9", "Lung"),
}
INTERFACES = ("Tumor-Immune", "Tumor-Stroma", "Immune-Stroma")


def panel(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", fontweight="bold", fontsize=11, pad=12)


def signed_bars(ax, data, labels, class_panel=False):
    y = np.arange(len(data))
    corrected = data.corrected.to_numpy()
    introduced = data.new_errors.to_numpy()
    ax.barh(y, corrected, height=0.58, color=BLUE, zorder=3)
    ax.barh(y, -introduced, height=0.58, color=RED, zorder=3)
    ax.axvline(0, color=SOFT, lw=0.8, zorder=4)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.invert_yaxis()
    spacing = max(max(corrected), max(introduced))
    ax.set_xlim(-max(introduced) - 0.23 * spacing, max(corrected) + 0.21 * spacing)
    ax.set_xlabel("Boundary cells", labelpad=5)
    ax.xaxis.set_major_locator(MaxNLocator(6 if class_panel else 5, integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{abs(value):,.0f}"))
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    if not class_panel:
        for i, (c, n) in enumerate(zip(corrected, introduced)):
            ax.annotate(f"{c:,}", (c, i), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=BLUE)
            ax.annotate(f"{n:,}", (-n, i), xytext=(-4, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8, color=RED)


def spatial_map(ax, cells):
    colors = {"both_correct": "#CFD6DA", "both_wrong": "#677782", "corrected": BLUE, "new_error": RED}
    styles = {
        "both_correct": (1.6, 0.45, "Both agree", "o"),
        "both_wrong": (3.0, 0.48, "Both disagree", "o"),
        "corrected": (5.6, 0.88, "Corrected", "o"),
        "new_error": (8.0, 0.94, "New error", "^"),
    }
    artists = {}
    for outcome, (size, alpha, name, marker) in styles.items():
        group = cells.loc[cells.event.eq(outcome)]
        artists[outcome] = ax.scatter(group.x_centroid, group.y_centroid, s=size, alpha=alpha, c=colors[outcome],
                                      marker=marker, linewidths=0, rasterized=True, label=name)
    xmin, xmax = cells.x_centroid.agg(["min", "max"])
    ymin, ymax = cells.y_centroid.agg(["min", "max"])
    width, height = xmax - xmin, ymax - ymin
    ax.set(xlim=(xmin - 0.025 * width, xmax + 0.025 * width),
           ylim=(ymax + 0.11 * height, ymin - 0.025 * height), aspect="equal", xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    x0, y0 = xmin + width * 0.04, ymax + height * 0.055
    ax.plot([x0, x0 + 1000], [y0, y0], lw=1.35, c=INK, solid_capstyle="butt")
    ax.text(x0 + 500, y0, "1 mm", ha="center", va="bottom", fontsize=7, color=INK)
    order = ("corrected", "new_error", "both_correct", "both_wrong")
    ax.legend([artists[event] for event in order], [styles[event][2] for event in order],
              loc="upper center", bbox_to_anchor=(0.5, -0.02), ncols=4, frameon=False,
              fontsize=7, markerscale=1.75, columnspacing=1.1, handletextpad=0.28)


def draw_transitions(ax, transitions, figure, order, corrected, new_errors):
    tables = {}
    for event in ("corrected", "new_error"):
        counts = transitions.loc[transitions.event.eq(event)].pivot_table(
            index="erroneous_label", columns="reference_label", values="cells", aggfunc="sum", fill_value=0,
        )
        tables[event] = counts.reindex(index=order, columns=order, fill_value=0).to_numpy(int)
    if (tables["corrected"].sum(), tables["new_error"].sum()) != (corrected, new_errors):
        raise ValueError("The transition matrix drops corrected or newly introduced errors")
    matrix = tables["corrected"] - tables["new_error"]
    limit = np.abs(matrix).max()
    cmap = LinearSegmentedColormap.from_list("error_changes", [RED, "#FFFFFF", BLUE])
    cmap.set_bad("#EDF0F2")
    masked = np.ma.array(matrix, mask=np.eye(len(matrix), dtype=bool))
    hm = ax.imshow(masked, cmap=cmap, norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), interpolation="nearest")
    positions = np.arange(len(order))
    ax.set_xticks(positions, [SHORT[label] for label in order], rotation=57, rotation_mode="anchor", ha="right")
    ax.set_yticks(positions, [SHORT[label] for label in order])
    ax.tick_params(axis="both", which="both", length=0, pad=2, labelsize=6.9)
    ax.set_xticks(np.arange(-0.5, len(order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
    ax.grid(which="minor", color="#E8ECEE", lw=0.5)
    for i, j in zip(*np.where(np.abs(matrix) >= 15)):
        value = matrix[i, j]
        ax.text(j, i, str(value), va="center", ha="center", fontsize=5.6,
                color="white" if abs(value) > 0.57 * limit else INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Reference cell type", labelpad=6)
    ax.set_ylabel("Erroneous model label", labelpad=7)
    bar = figure.colorbar(hm, ax=ax, shrink=0.89, pad=0.035, fraction=0.048)
    bar.locator = MaxNLocator(4, symmetric=True, integer=True)
    bar.update_ticks()
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=6.8, length=2)
    bar.set_label("Corrected minus new errors", fontsize=7.3, labelpad=6)


def render_boundary_figure(results, pdf, png, dataset):
    figure_number, section_name = FIGURES[dataset]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "text.color": INK, "pdf.fonttype": 42, "axes.unicode_minus": False,
    })
    section = pd.read_csv(results / "by_section.csv").query("dataset == @dataset").iloc[0]
    interfaces = pd.read_csv(results / "by_interface.csv").query("dataset == @dataset").set_index("interface")
    classes = pd.read_csv(results / "by_reference_label.csv").query("dataset == @dataset").sort_values(
        ["net_corrected", "n_boundary"], ascending=False,
    )
    transitions = pd.read_csv(results / "error_transitions.csv").query("dataset == @dataset")
    cells = pd.read_csv(results / "boundary_cells.csv.gz", dtype={"cell_id": str}).query("dataset == @dataset")
    expected = {"corrected": int(section.corrected), "new_error": int(section.new_errors),
                "both_wrong": int(section.both_wrong), "both_correct": int(section.both_correct)}
    if len(cells) != section.n_boundary or cells.event.value_counts().to_dict() != expected:
        raise ValueError(f"The Figure {figure_number} spatial map disagrees with the section totals")
    for grouping in (interfaces, classes):
        if (grouping.corrected.sum(), grouping.new_errors.sum()) != (section.corrected, section.new_errors):
            raise ValueError(f"The Figure {figure_number} bar chart disagrees with the section totals")
    interface_order = [name for name in INTERFACES if name in interfaces.index]
    interface_order += sorted(set(interfaces.index) - set(interface_order))
    rows = pd.concat([section.to_frame().T, interfaces.loc[interface_order]], ignore_index=True)
    label_set = set(classes.reference_label) | set(transitions.erroneous_label)
    if label_set - LABELS.keys():
        raise ValueError(f"Missing axis labels for {sorted(label_set - LABELS.keys())}")
    class_order = [label for label in LABELS if label in label_set]
    fig = plt.figure(figsize=(11.1, 8.0), facecolor="white")
    layout = fig.add_gridspec(2, 2, left=0.14, right=0.957, bottom=0.135, top=0.84,
                             hspace=0.43, wspace=0.53, height_ratios=(0.94, 1.06))
    a, b, c, d = (fig.add_subplot(layout[i, j]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    fig.text(0.035, 0.957, f"Boundary error changes in {section_name}", ha="left", va="top",
             fontsize=18, fontweight="bold")
    fig.text(0.035, 0.911, f"{section.n_boundary:,} boundary cells across five held-out folds"
             f"  |  {section.net_corrected:+,} net corrections  |  {section.net_correction_pct:.2f}% net correction",
             ha="left", va="top", fontsize=9.6, color=SOFT)
    fig.legend(handles=[Patch(facecolor=RED, label="New errors"), Patch(facecolor=BLUE, label="Corrected")],
               ncols=2, loc="upper right", bbox_to_anchor=(0.957, 0.920), frameon=False,
               fontsize=8, handlelength=1.1, columnspacing=1.3)
    panel(a, "a", "Bidirectional counts by interface")
    signed_bars(a, rows, ["All interfaces", *interface_order])
    panel(b, "b", "Counts by reference cell type")
    signed_bars(b, classes, classes.reference_label.map(LABELS), class_panel=True)
    panel(c, "c", "Spatial distribution of boundary outcomes")
    spatial_map(c, cells)
    if dataset != "Breast_Rep1":
        c.set_anchor("N")
    panel(d, "d", "Net changes by erroneous label")
    draw_transitions(d, transitions, fig, class_order, section.corrected, section.new_errors)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf, dpi=600)
    fig.savefig(png, dpi=250)
    plt.close(fig)


def figure6(results, pdf, png):
    render_boundary_figure(results, pdf, png, "Breast_Rep1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=FIGURES, default="Breast_Rep1")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--png", type=Path)
    args = parser.parse_args()
    number, _ = FIGURES[args.dataset]
    pdf = args.pdf or ROOT / "output" / "pdf" / f"Figure{number}_boundary_events.pdf"
    png = args.png or ROOT / "output/figures" / f"Figure{number}_{args.dataset}.png"
    render_boundary_figure(args.results, pdf, png, args.dataset)
