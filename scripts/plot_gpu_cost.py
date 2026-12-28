# -*- coding: utf-8 -*-
"""
GPU runtime / memory figure generator for the SAMNet manuscript.

Input  : results/gpu_cost/time_memory.xlsx (GPU summary and per-fold measurements worksheets)
Output : GPU_cost_bars.pdf  / GPU_cost_bars.png   -- 2x2 grouped bar chart
         GPU_cost_folds.pdf / GPU_cost_folds.png  -- per-fold line chart

Usage  :
    python plot_gpu_cost.py
    python plot_gpu_cost.py --xlsx "results/gpu_cost/time_memory.xlsx" --out-dir ./figs

Requires: matplotlib, numpy. openpyxl is optional (falls back to the embedded
values below, verified against the workbook on 2026-11-23). All figure text is
English and ready for the manuscript; PDF is vector, PNG is 300 dpi.

Measurement note (keep in the figure legend, not in the axes):
    NVIDIA GeForce RTX 3090 (24 GiB), FP32, K = 8, five spatial-block folds,
    100 epochs per fold. Timing = GPU-synchronised wall clock; memory = peak
    PyTorch CUDA reserved memory. See the measurement definitions worksheet.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")            # headless / no display needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------------
# Embedded fallback values (five-fold summary from GPU summary worksheet, A6:K13)
# ----------------------------------------------------------------------------
MODELS = ["Baseline", "GAT", "GraphSAGE", "SAMNet"]
DATASETS = ["Skin", "Breast_Rep1"]

SUMMARY_FALLBACK = {
    ("Skin", "Baseline"):   dict(epoch_ms=39.2696, epoch_sd=8.5101, train_s=5.9390,
                                 train_alloc=2.0315, train_reserved=2.0527,
                                 infer_ms=8.3907, infer_alloc=1.9632, infer_reserved=1.9980),
    ("Skin", "SAMNet"):     dict(epoch_ms=138.4353, epoch_sd=5.4038, train_s=20.5429,
                                 train_alloc=10.1641, train_reserved=12.7695,
                                 infer_ms=53.3660, infer_alloc=7.5321, infer_reserved=7.7656),
    ("Skin", "GAT"):        dict(epoch_ms=41.3655, epoch_sd=1.6672, train_s=6.3817,
                                 train_alloc=2.2285, train_reserved=2.2988,
                                 infer_ms=10.2618, infer_alloc=2.0455, infer_reserved=2.1250),
    ("Skin", "GraphSAGE"):  dict(epoch_ms=40.0028, epoch_sd=1.8607, train_s=6.2529,
                                 train_alloc=2.1849, train_reserved=2.2363,
                                 infer_ms=9.8979, infer_alloc=2.0390, infer_reserved=2.1035),
    ("Breast_Rep1", "Baseline"):  dict(epoch_ms=45.2338, epoch_sd=1.1391, train_s=6.2197,
                                       train_alloc=0.4526, train_reserved=0.4727,
                                       infer_ms=3.0108, infer_alloc=0.3431, infer_reserved=0.3691),
    ("Breast_Rep1", "SAMNet"):    dict(epoch_ms=201.4908, epoch_sd=1.1578, train_s=29.0564,
                                       train_alloc=13.4806, train_reserved=17.6465,
                                       infer_ms=72.2662, infer_alloc=9.2692, infer_reserved=9.9199),
    ("Breast_Rep1", "GAT"):       dict(epoch_ms=51.9163, epoch_sd=2.5889, train_s=7.0935,
                                       train_alloc=0.7650, train_reserved=0.8398,
                                       infer_ms=5.4586, infer_alloc=0.4749, infer_reserved=0.5703),
    ("Breast_Rep1", "GraphSAGE"): dict(epoch_ms=48.5794, epoch_sd=1.4121, train_s=6.7598,
                                       train_alloc=0.6966, train_reserved=0.7715,
                                       infer_ms=5.0185, infer_alloc=0.4664, infer_reserved=0.5371),
}

# Per-fold measurements (column I: per-epoch ms; column M: inference ms)
FOLDS_FALLBACK = {
    ("Skin", "Baseline"): dict(
        epoch=[56.2483, 34.1835, 35.7346, 34.5725, 35.6090],
        infer=[8.4055, 8.4545, 8.3015, 8.3181, 8.4737]),
    ("Skin", "SAMNet"): dict(
        epoch=[148.7906, 136.3765, 132.9066, 136.7908, 137.3121],
        infer=[51.8696, 53.8818, 55.4934, 52.4513, 53.1341]),
    ("Skin", "GAT"): dict(
        epoch=[44.2734, 39.5326, 41.9369, 40.0945, 40.9900],
        infer=[10.2063, 10.4634, 10.3748, 10.2362, 10.0283]),
    ("Skin", "GraphSAGE"): dict(
        epoch=[43.4154, 38.0835, 40.3804, 38.8565, 39.2782],
        infer=[10.0154, 9.8753, 9.8311, 9.9671, 9.8004]),
    ("Breast_Rep1", "Baseline"): dict(
        epoch=[46.7036, 43.5386, 44.7416, 46.2833, 44.9017],
        infer=[3.0156, 3.0045, 3.0358, 2.9939, 3.0040]),
    ("Breast_Rep1", "SAMNet"): dict(
        epoch=[202.8242, 199.9367, 200.8242, 202.8484, 201.0202],
        infer=[72.8850, 71.7760, 71.9432, 72.9393, 71.7874]),
    ("Breast_Rep1", "GAT"): dict(
        epoch=[51.0576, 47.7375, 51.4710, 54.4558, 54.8599],
        infer=[4.9430, 5.4316, 5.4830, 5.8698, 5.5656]),
    ("Breast_Rep1", "GraphSAGE"): dict(
        epoch=[50.7788, 46.7757, 47.3542, 49.1257, 48.8627],
        infer=[4.9950, 4.9926, 4.9668, 5.0718, 5.0661]),
}

COL_DS = {"Skin": "#4C72B0", "Breast_Rep1": "#DD8452"}
COL_MODEL = {"Baseline": "#7F7F7F", "GAT": "#55A868",
             "GraphSAGE": "#C44E52", "SAMNet": "#8172B3"}


# ----------------------------------------------------------------------------
# Data loading (xlsx first, embedded values as fallback)
# ----------------------------------------------------------------------------
def load_summary(xlsx_path):
    try:
        from openpyxl import load_workbook
        wb = load_workbook(xlsx_path, data_only=True, read_only=True)
        ws = wb["GPU Summary"]
        out = {}
        for r in range(6, 14):                       # rows 6-13 = 8 groups
            ds, m = ws.cell(r, 1).value, ws.cell(r, 2).value
            if not ds or not m:
                raise ValueError("missing label")
            f = lambda c: float(ws.cell(r, c).value)   # noqa: E731
            out[(ds, m)] = dict(
                epoch_ms=f(4), epoch_sd=f(5), train_s=f(6),
                train_alloc=f(7), train_reserved=f(8),
                infer_ms=f(9), infer_alloc=f(10), infer_reserved=f(11))
        wb.close()
        if len(out) != 8:
            raise ValueError("expected 8 rows")
        return out, "xlsx:'GPU Summary'"
    except Exception as e:
        print("[info] falling back to embedded summary values (%s)" % e)
        return SUMMARY_FALLBACK, "embedded fallback"


def load_folds(xlsx_path):
    try:
        from openpyxl import load_workbook
        wb = load_workbook(xlsx_path, data_only=True, read_only=True)
        ws = wb["Fold Measurements"]
        tmp = {}
        for r in range(2, 42):                        # rows 2-41 = 40 folds
            ds, m = ws.cell(r, 1).value, ws.cell(r, 2).value
            fold = int(ws.cell(r, 3).value)
            tmp.setdefault((ds, m), {})[fold] = (
                float(ws.cell(r, 9).value),           # I: per-epoch ms
                float(ws.cell(r, 13).value))          # M: inference ms
        wb.close()
        out = {}
        for k, v in tmp.items():
            fs = sorted(v)
            if len(fs) != 5:
                raise ValueError("expected 5 folds")
            out[k] = dict(epoch=[v[i][0] for i in fs],
                          infer=[v[i][1] for i in fs])
        if len(out) != 8:
            raise ValueError("expected 8 groups")
        return out, "xlsx:'Fold Measurements'"
    except Exception as e:
        print("[info] falling back to embedded per-fold values (%s)" % e)
        return FOLDS_FALLBACK, "embedded fallback"


# ----------------------------------------------------------------------------
# Plot 1: grouped bar chart (2 x 2 panels)
# ----------------------------------------------------------------------------
def plot_bars(S, out_dir):
    panels = [
        ("(a) Per-epoch training time (ms)", "epoch_ms", "epoch_sd", False),
        ("(b) Full-graph inference latency (ms)", "infer_ms", None, False),
        ("(c) Peak training GPU memory (GiB)", "train_reserved", None, True),
        ("(d) Peak inference GPU memory (GiB)", "infer_reserved", None, False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    x = np.arange(len(MODELS))
    w = 0.36

    for ax, (title, key, sd_key, mem_line) in zip(axes.ravel(), panels):
        top = 0.0
        for j, ds in enumerate(DATASETS):
            vals = np.array([S[(ds, m)][key] for m in MODELS], dtype=float)
            errs = (np.array([S[(ds, m)][sd_key] for m in MODELS], dtype=float)
                    if sd_key else None)
            pos = x + (j - 0.5) * w
            bars = ax.bar(pos, vals, w, label=ds, color=COL_DS[ds],
                          edgecolor="black", linewidth=0.5, zorder=3,
                          yerr=errs, capsize=3,
                          error_kw=dict(elinewidth=0.9, capthick=0.9, ecolor="#333333"))
            for i, (b, v) in enumerate(zip(bars, vals)):
                off = errs[i] if errs is not None else 0.0
                ax.text(b.get_x() + b.get_width() / 2, v + off, "%.1f" % v,
                        ha="center", va="bottom", fontsize=6.2, zorder=4)
            top = max(top, float(np.max(vals + (errs if errs is not None else 0))))
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.5)
        ax.set_ylim(0, max(top * 1.22, 27.0 if mem_line else 0.1))
        ax.grid(axis="y", ls=":", lw=0.7, color="#BBBBBB", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if mem_line:
            ax.axhline(24.0, ls="--", lw=1.0, color="#888888", zorder=2)
            ax.text(0.015, 0.93, "RTX 3090: 24 GiB", transform=ax.transAxes,
                    fontsize=7, color="#666666")

    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1.015))
    fig.suptitle("Computational cost at K = 8 (NVIDIA RTX 3090, FP32, five-fold mean)",
                 fontsize=11, fontweight="bold", y=0.965)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_both(fig, "GPU_cost_bars", out_dir)


# ----------------------------------------------------------------------------
# Plot 2: per-fold line chart (1 x 2 panels)
# ----------------------------------------------------------------------------
def plot_folds(F, out_dir):
    panels = [
        ("(a) Per-epoch training time (ms)", "epoch"),
        ("(b) Full-graph inference latency (ms)", "infer"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    folds = [1, 2, 3, 4, 5]

    for ax, (title, key) in zip(axes, panels):
        for m in MODELS:
            for ds in DATASETS:
                ax.plot(folds, F[(ds, m)][key], marker="o", ms=3.6, lw=1.4,
                        color=COL_MODEL[m], alpha=0.9,
                        ls="-" if ds == "Skin" else "--")
        ax.set_xticks(folds)
        ax.set_xlabel("Spatial-block fold")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.5)
        ax.grid(ls=":", lw=0.7, color="#BBBBBB")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles = [Line2D([0], [0], color=COL_MODEL[m], lw=2, label=m) for m in MODELS]
    handles += [Line2D([0], [0], color="black", lw=1.6, ls="-", label="Skin"),
                Line2D([0], [0], color="black", lw=1.6, ls="--", label="Breast_Rep1")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("Fold-to-fold stability of runtime at K = 8 (RTX 3090, FP32)",
                 fontsize=11, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    save_both(fig, "GPU_cost_folds", out_dir)


def save_both(fig, stem, out_dir):
    """Write the same figure as vector PDF and 300-dpi PNG."""
    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, "%s.%s" % (stem, ext))
        kw = dict(dpi=300) if ext == "png" else {}
        fig.savefig(path, format=ext, bbox_inches="tight", facecolor="white", **kw)
        print("  ->", path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xlsx", default=r"results/gpu_cost/time_memory.xlsx",
                    help="path to results/gpu_cost/time_memory.xlsx")
    ap.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)),
                    help="directory for the four output files")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "pdf.fonttype": 42,       # embed TrueType, avoid Type-3 font issues
        "ps.fonttype": 42,
        "axes.axisbelow": True,
    })

    S, s1 = load_summary(args.xlsx)
    F, s2 = load_folds(args.xlsx)
    print("summary source :", s1)
    print("per-fold source:", s2)
    print("output dir     :", args.out_dir)
    plot_bars(S, args.out_dir)
    plot_folds(F, args.out_dir)
    print("Done: 2 figures x 2 formats = 4 files.")


if __name__ == "__main__":
    main()
