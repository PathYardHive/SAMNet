"""Export raw panel counts on the fixed cohort for external expression-reference scoring."""
import argparse
import sys
from pathlib import Path
import anndata as ad
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"benchmark"))
from inputs import ROOT, DATASETS, load_input

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=ROOT/"data")
    parser.add_argument("--output",type=Path,default=ROOT/"output/external_counts")
    parser.add_argument("--dataset",choices=DATASETS,nargs="+",default=[d for d in DATASETS if d!="Breast_Rep1"])
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for ds in args.dataset:
        d=load_input(ds,args.data_root,normalize=False)
        a=ad.AnnData(d.x,obs=pd.DataFrame(index=d.ids),var=pd.DataFrame(index=d.genes))
        a.obsm["spatial"]=d.coords
        a.write_h5ad(args.output/f"{ds}_raw_counts.h5ad",compression="gzip")

if __name__=="__main__":
    main()
