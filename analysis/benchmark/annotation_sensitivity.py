"""Re-evaluate held-out annotations under the Table S12 reference-label filters."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from inputs import ROOT, RESULTS

SETS = {
    "Kidney": ("kidney_cell_type_annotation_high_confidence.csv.gz", "Excluding Mixed_Cell"),
    "Skin": ("skin_cell_type_annotation_high_confidence.csv.gz", "Excluding Mixed_Cell"),
    "MERFISH_Lung": ("GSM9049384_MERFISH_cell_annotation.csv.gz", "Excluding Unassigned",
                     "High confidence","Moderate confidence","Low confidence"),
}

def compute():
    report,fold_rows=[],[]
    for ds,(filename,*strata) in SETS.items():
        a=pd.read_csv(ROOT/"data/annotations"/filename,dtype={"cell_id":str})
        for stratum in ["All retained cells",*strata]:
            values=[]
            for fold in range(5):
                f=pd.read_csv(RESULTS/"predictions"/ds/f"fold{fold}.csv.gz",dtype={"cell_id":str})
                f=f.merge(a,on="cell_id",validate="one_to_one")
                if stratum.startswith("Excluding"):
                    f=f.loc[f.cell_type!=stratum.split(" ",1)[1]]
                elif stratum.endswith(" confidence"):
                    f=f.loc[f.annotation_confidence==stratum.split()[0]]
                classes=None if stratum=="All retained cells" else np.unique(f.y_true)
                scores={m:f1_score(f.y_true,f[m],labels=classes,average="macro",zero_division=0)
                        for m in ("Baseline","SAMNet")}
                row=dict(dataset=ds,subset=stratum,fold=fold,n=len(f),**scores)
                fold_rows.append(row);values.append(row)
            v=pd.DataFrame(values)
            report.append(dict(dataset=ds,subset=stratum,n=v.n.sum(),Baseline=v.Baseline.mean(),
                               SAMNet=v.SAMNet.mean(),delta_pp=100*(v.SAMNet-v.Baseline).mean()))
    result=pd.DataFrame(report)
    expected=pd.read_csv(RESULTS/"displayed_tables/TableS12.csv")
    np.testing.assert_array_equal(result.n,expected["Test N"].str.replace(",","").astype(int))
    for m in ("Baseline","SAMNet"):
        np.testing.assert_allclose(result[m],expected[m+" Macro F1"],atol=.000051,rtol=0)
    return result,pd.DataFrame(fold_rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"output/annotation_sensitivity")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    summary,folds=compute()
    summary.to_csv(args.output/"summary.csv",index=False)
    folds.to_csv(args.output/"fold_metrics.csv",index=False)
    print(f"All {len(summary)} Table S12 rows match.")

if __name__=="__main__":
    main()
