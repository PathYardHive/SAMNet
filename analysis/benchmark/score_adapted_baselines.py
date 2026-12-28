"""Re-score archived GraphST and STAGATE predictions. Their training weight policy is unknown."""
from pathlib import Path
import argparse
import re
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from inputs import ROOT, RESULTS, DATASETS

NAMES = dict(zip(DATASETS, ("Breast Rep1", "Breast Sample2", "Lung", "Alzheimer's brain",
                          "Glioblastoma brain", "Kidney", "Pancreas", "Skin", "MERFISH Lung")))

def compute():
    rows = []
    for ds in DATASETS[:7]:
        for fold in range(5):
            f = RESULTS/"adapted_spatial_baselines/predictions"/ds/f"fold{fold}.csv.gz"
            a = pd.read_csv(f, dtype={"cell_id":str})
            core = pd.read_csv(RESULTS/"predictions"/ds/f"fold{fold}.csv.gz",
                               dtype={"cell_id":str}, usecols=["row_id","cell_id","y_true"])
            pd.testing.assert_frame_equal(a[["row_id","cell_id","y_true"]],core[["row_id","cell_id","y_true"]])
            for model in ("GraphST", "STAGATE"):
                rows.append(dict(dataset=ds,fold=fold,model=model,n=len(a),
                    acc=accuracy_score(a.y_true,a[model]),
                    macro_f1=f1_score(a.y_true,a[model],average="macro",zero_division=0),
                    weighted_f1=f1_score(a.y_true,a[model],average="weighted",zero_division=0)))
    folds=pd.DataFrame(rows)
    summary=[]
    displayed=pd.read_csv(RESULTS/"displayed_tables/TableS9.csv")
    for (ds,model), group in folds.groupby(["dataset","model"],sort=False):
        assert len(group)==5
        row=dict(dataset=ds,model=model)
        ref=displayed[(displayed.Datasets==NAMES[ds]) & (displayed.Model==model)].iloc[0]
        for metric,col in zip(("acc","macro_f1","weighted_f1"),("ACC","Macro F1","Weighted F1")):
            values=(group[metric].mean(),group[metric].std(ddof=0))
            expected=tuple(map(float,re.findall(r"\d+\.\d+",ref[col])))
            np.testing.assert_allclose(values,expected,rtol=0,atol=0.000051)
            row[metric+"_mean"],row[metric+"_std"]=values
        summary.append(row)
    return folds,pd.DataFrame(summary)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"output/adapted_spatial_baselines")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    folds,summary=compute()
    folds.to_csv(args.output/"fold_metrics.csv",index=False)
    summary.to_csv(args.output/"summary.csv",index=False)
    print(f"{len(folds)} model-fold scores and {len(summary)} Table S9 rows match.")

if __name__=="__main__":
    main()
