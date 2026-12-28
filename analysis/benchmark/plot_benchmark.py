"""Regenerate Figure 8 and Figure S10 from the primary benchmark."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from inputs import ROOT, RESULTS

DATASETS=("Breast_Rep1","Breast_Sample2","Lung","Brain_Alzheimers","Brain_Glioblastoma",
          "Kidney","Pancreas","MERFISH_Lung","Skin")
TICKS=("Breast Rep1","Breast Sample2","Lung","Alzheimer's brain","Glioblastoma brain",
       "Kidney","Pancreas","MERFISH lung","Skin")
MODELS=("SAMNet","Baseline","scDeepSort","MoNet","GATv2","GraphSAGE","GAT")

def heat(ax, values, labels, cmap, norm, fmt, color_label):
    cm=plt.get_cmap(cmap)
    image=ax.imshow(values,cmap=cm,norm=norm,aspect="auto")
    ax.set_yticks(range(len(labels)),labels)
    ax.set_xticks(range(len(TICKS)),TICKS,rotation=30,ha="right")
    for i,j in np.ndindex(values.shape):
        color=cm(norm(values[i,j]))
        luminance=.299*color[0]+.587*color[1]+.114*color[2]
        ax.text(j,i,format(values[i,j],fmt),ha="center",va="center",
                color="white" if luminance<.48 else "black",fontsize=10)
    ax.figure.colorbar(image,ax=ax,pad=.012,label=color_label)
    for spine in ax.spines.values(): spine.set_visible(False)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"output/figures")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42})
    source=pd.read_csv(RESULTS/"benchmark/table1_summary.csv")
    mean=source.pivot(index="model",columns="dataset",values="macro_f1_mean").loc[list(MODELS),list(DATASETS)]
    rounded=mean.round(4)
    folds=pd.read_csv(RESULTS/"benchmark/paired_fold_metrics.csv")
    paired=folds.pivot(index=["dataset","fold"],columns="model",values="macro_f1")
    paired=100*(paired.SAMNet-paired.Baseline)
    grouped=paired.groupby("dataset")
    gain=grouped.mean().reindex(DATASETS)
    sd=grouped.std(ddof=0).reindex(DATASETS)
    fig,axes=plt.subplots(2,1,figsize=(13.7,10),gridspec_kw={"height_ratios":[1.2,1]})
    fig.subplots_adjust(left=.13,right=.92,top=.94,bottom=.15,hspace=.65)
    heat(axes[0],rounded.to_numpy(),MODELS,"YlGnBu",plt.Normalize(.80,.97),".4f","Five-fold mean Macro F1")
    axes[0].set_title("(a) Absolute Macro F1 across all nine datasets",loc="left",fontweight="bold")
    ax=axes[1]
    ax.errorbar(range(len(TICKS)),gain,yerr=sd,fmt="o",color="#008776",capsize=4)
    ax.axhline(0,color="#666666",linestyle="--");ax.grid(axis="y",alpha=.25)
    ax.set_xticks(range(len(TICKS)),TICKS,rotation=30,ha="right")
    ax.set_ylabel("Macro F1 gain (pp)")
    ax.set_title("(b) SAMNet minus expression-only Baseline",loc="left",fontweight="bold")
    ax.spines["top"].set_visible(False);ax.spines["right"].set_visible(False)
    for ext in ("png","pdf"):fig.savefig(args.output/f"Figure8_benchmark.{ext}",dpi=220,bbox_inches="tight")
    plt.close(fig)
    diff=100*(mean.drop(index="Baseline")-mean.loc["Baseline"])
    fig,ax=plt.subplots(figsize=(13.7,5.5))
    fig.subplots_adjust(left=.13,right=.92,bottom=.22)
    heat(ax,diff.to_numpy(),diff.index,"RdBu",TwoSlopeNorm(vmin=-8,vcenter=0,vmax=8),"+.2f","Difference (percentage points)")
    ax.set_title("Macro F1 difference from the expression-only Baseline",loc="left",fontweight="bold")
    for ext in ("png","pdf"):fig.savefig(args.output/f"FigureS10_relative_performance.{ext}",dpi=220,bbox_inches="tight")
    plt.close(fig)

    PRIMARY = DATASETS[:7]
    METRICS = ("acc","macro_f1","weighted_f1")
    summary = pd.read_csv(RESULTS/"benchmark/table1_summary.csv").set_index(["dataset","model"])
    models = ("Baseline","SAMNet","GraphSAGE","GAT","scDeepSort")
    labels = ("Breast Rep1","Breast Sample2","Lung","Alzheimer's brain","Glioblastoma brain","Kidney","Pancreas")
    palette = ("#08305a","#1c4c73","#446e88","#7d9bb1","#b2c5d4")
    fig, axes = plt.subplots(1,3,figsize=(17,5.5),layout="constrained")
    for ax, metric, title in zip(axes, METRICS, ("ACC","Macro F1","Weighted F1")):
        for index, model in enumerate(models):
            data = summary.loc[[(ds,model) for ds in PRIMARY]]
            values = data[metric+"_mean"].to_numpy()
            errors = data[metric+"_std"].to_numpy()
            ax.bar(np.arange(7)+(index-2)*.15,values,width=.15,yerr=errors,capsize=2,
                   color=palette[index],label=model,ecolor="#202832")
        ax.set_xticks(np.arange(7),labels,rotation=30,ha="right")
        ax.set_ylim(.65,1.02)
        ax.set_ylabel(title)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    handles,names = axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc="outside lower center",ncol=5)
    for fmt in ("png","pdf"):
        fig.savefig(args.output/f"FigureS3_primary_benchmark.{fmt}",dpi=220)
    plt.close(fig)

if __name__=="__main__":
    main()
