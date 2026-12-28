"""Replot fitted-model diagnostics from the per-cell and per-edge arrays."""
import argparse
import io
from zipfile import ZipFile
import json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize

palette={'both_correct':'#CFD6DA','both_wrong':'#677782','corrected':'#287DA1','new_error':'#C64C43'}
names={'both_correct':'Both agree','both_wrong':'Both disagree','corrected':'Corrected','new_error':'New error'}
titles={'Breast_Rep1':'Breast Rep1','Breast_Sample2':'Breast Sample2','Lung':'Lung'}
files={'Breast_Rep1':'Figure 3','Breast_Sample2':'Figure S4','Lung':'Figure S5'}

def plot(ds,df,dist,attn,idx,record):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(12,10.2))
    fig.subplots_adjust(left=.105,right=.97,top=.91,bottom=.085,hspace=.33,wspace=.34)
    ax=axes[0,0]
    sc=ax.scatter(df.x_centroid,df.y_centroid,c=df.confidence,cmap='RdYlBu_r',norm=Normalize(0,1),s=.7,lw=0,rasterized=True)
    ax.set_title('(a) Held-out prediction confidence',fontweight='bold')
    ax.invert_yaxis();ax.axis('off');ax.set_aspect('equal')
    cb=fig.colorbar(sc,ax=ax,shrink=.74,pad=.018,fraction=.045);cb.set_label('Maximum class probability')
    ax=axes[0,1]
    b=df[df.is_boundary]
    for outcome in ['both_correct','both_wrong','corrected','new_error']:
        group=b[b.event==outcome]
        ax.scatter(group.x_centroid,group.y_centroid,c=palette[outcome],s={'both_correct':1.4,'both_wrong':4,'corrected':5,'new_error':7}[outcome],marker='^' if outcome=='new_error' else 'o',alpha=.78,lw=0,rasterized=True,label=f'{names[outcome]} ({len(group):,})')
    ax.set_title('(b) Paired outcomes at boundaries',fontweight='bold')
    ax.axis('off');ax.invert_yaxis();ax.set_aspect('equal')
    handles=[Line2D([0],[0],marker='^' if k=='new_error' else 'o',markerfacecolor=palette[k],markeredgecolor='none',linestyle='None',markersize=6,label=f'{names[k]} ({record["paired_counts"][k]:,})') for k in ['both_correct','both_wrong','corrected','new_error']]
    ax.legend(handles=handles,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.035),ncol=2,fontsize=8.6,columnspacing=.9,handletextpad=.3)
    ax=axes[1,0]
    low=float(df.gate_mean.min()); high=float(df.gate_mean.max())
    bins=np.linspace(low,high,46)
    for is_b,label,color in [(False,'Non-boundary','#268867'),(True,'Boundary','#D98732')]:
        g=df.loc[df.is_boundary==is_b,'gate_mean']
        ax.hist(g,bins=bins,density=True,histtype='stepfilled',alpha=.35,color=color,label=f'{label} (n={len(g):,})')
        ax.hist(g,bins=bins,density=True,histtype='step',lw=1.5,color=color)
        ax.axvline(g.mean(),color=color,lw=1.4,ls='--')
    ax.set_title('(c) Fitted auxiliary message gate activation',fontweight='bold',fontsize=11.6)
    ax.set_xlabel('Mean incoming gate activation');ax.set_ylabel('Density')
    ax.legend(frameon=False,fontsize=9,loc='upper left');ax.grid(alpha=.2,axis='y')
    ax=axes[1,1]
    ax.scatter(dist[idx],attn[idx],s=3.5,alpha=.24,c='#2c5269',lw=0,rasterized=True)
    ax.set_title('(d) Attention versus spatial distance',fontweight='bold')
    ax.set_xlabel('Distance (standardised coordinates)');ax.set_ylabel('Mean attention across heads')
    ax.text(.98,.96,f'Spearman ρ = {record["rho"]:.3f}\nNon-self edges = {record["nonself_edges"]:,}\nShown = {record["plot_edges"]:,}',ha='right',va='top',transform=ax.transAxes,fontsize=9.1,bbox={'facecolor':'white','alpha':.9,'edgecolor':'#dddddd','pad':5})
    ax.grid(alpha=.2);ax.set_ylim(bottom=0);ax.set_xlim(left=0)
    fig.suptitle(titles[ds]+' — held-out fitted-model diagnostics',fontsize=17,fontweight='bold',y=.975)
    stem=files[ds]+' - '+titles[ds]+' diagnostics'
    fig.savefig(OUT/(stem+'.pdf'),dpi=300)
    fig.savefig(OUT/(stem+'.png'),dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=list(titles),nargs="+",default=list(titles))
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[2]/"output/diagnostics")
    args=parser.parse_args()
    OUT=args.output
    OUT.mkdir(parents=True,exist_ok=True)
    inputs=Path(__file__).resolve().parent/"inputs"
    for ds in args.dataset:
        archive=inputs.parents[2]/"release_assets/fitted_diagnostics.zip"
        if not archive.is_file():
            raise FileNotFoundError("Download fitted_diagnostics.zip into release_assets; see RELEASE_ASSETS.md.")
        with ZipFile(archive) as z:
            df=pd.read_csv(io.BytesIO(z.read(f"{ds}_diagnostics.csv.gz")),compression="gzip",dtype={"cell_id":str})
            edge_data=z.read(f"{ds}_nonself_attention.npz")
        record=json.loads((inputs/f"{ds}_diagnostics.json").read_text())
        with np.load(io.BytesIO(edge_data)) as data:
            plot(ds,df,data["distance"],data["attention"],data["plot_indices"],record)
