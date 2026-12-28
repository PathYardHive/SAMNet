"""Recompute the primary benchmark and paired statistics from supplied test predictions."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon, spearmanr
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DATASETS = ("Breast_Rep1", "Breast_Sample2", "Lung", "Brain_Alzheimers",
            "Brain_Glioblastoma", "Kidney", "Pancreas", "Skin", "MERFISH_Lung")
MODELS = ("Baseline", "SAMNet", "GraphSAGE", "GAT", "MoNet", "GATv2", "scDeepSort")
COMPARATORS = ("Baseline", "GAT", "GraphSAGE", "scDeepSort")
METRICS = ("acc", "macro_f1", "weighted_f1")
ANNOTATIONS = {
    "Breast_Sample2": "breast2_cell_type_annotation_high_confidence.csv.gz",
    "MERFISH_Lung": "GSM9049384_MERFISH_cell_annotation.csv.gz",
    "Skin": "skin_cell_type_annotation_high_confidence.csv.gz",
}

def metrics(y, prediction):
    return dict(acc=accuracy_score(y, prediction),
                macro_f1=f1_score(y, prediction, average="macro", zero_division=0),
                weighted_f1=f1_score(y, prediction, average="weighted", zero_division=0))

def label_mark(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "ns"

def compute():
    rows, mcnemar, wilcox, per_class, spearman = [], [], [], [], []
    for ds in DATASETS:
        folds = [pd.read_csv(RESULTS/"predictions"/ds/f"fold{f}.csv.gz", dtype={"cell_id": str})
                 for f in range(5)]
        full = pd.concat(folds, ignore_index=True)
        assert full.cell_id.is_unique and full.row_id.is_unique
        np.testing.assert_array_equal(np.sort(full.row_id), np.arange(len(full)))
        values = {model: [] for model in MODELS}
        if ds in ANNOTATIONS:
            ann = pd.read_csv(ROOT/"data/annotations"/ANNOTATIONS[ds], dtype={"cell_id": str})
            joined = full[["cell_id", "y_true"]].merge(ann[["cell_id", "cell_type"]], on="cell_id", validate="one_to_one")
            assert len(joined) == len(full)
            names = joined.groupby("y_true").cell_type.unique()
            assert all(len(x) == 1 for x in names)
            mapping = {int(k): v[0] for k,v in names.items()}
            classes = sorted(mapping)
        for f, frame in enumerate(folds):
            for model in MODELS:
                v = metrics(frame.y_true, frame[model])
                values[model].append(v)
                rows.append(dict(dataset=ds, fold=f, model=model, n=len(frame), **v))
            sam = frame.SAMNet.eq(frame.y_true)
            for model in COMPARATORS:
                other = frame[model].eq(frame.y_true)
                sam_only = int((sam & ~other).sum())
                other_only = int((~sam & other).sum())
                raw = binomtest(min(sam_only,other_only), sam_only+other_only, .5).pvalue if sam_only+other_only else 1.
                adjusted = min(1., raw*len(COMPARATORS))
                mcnemar.append(dict(dataset=ds,fold=f,comparator=model,n=len(frame),SAMNet_correct_only=sam_only,
                                    comparator_correct_only=other_only,p_raw=raw,p_bonferroni=adjusted,mark=label_mark(adjusted)))
            if ds in ANNOTATIONS:
                s = f1_score(frame.y_true, frame.SAMNet, labels=classes, average=None, zero_division=0)
                o = f1_score(frame.y_true, frame.scDeepSort, labels=classes, average=None, zero_division=0)
                for k,a,b in zip(classes,s,o):
                    per_class.append(dict(dataset=ds,fold=f,class_idx=k,cell_type=mapping[k],
                                          test_n=int(frame.y_true.eq(k).sum()),f1_samnet=a,f1_scdeepsort=b,delta_f1=b-a))
        for model in COMPARATORS:
            a=np.array([v["macro_f1"] for v in values["SAMNet"]])
            b=np.array([v["macro_f1"] for v in values[model]])
            result=1. if np.array_equal(a,b) else wilcoxon(a,b,alternative="two-sided",method="exact").pvalue
            wilcox.append(dict(dataset=ds,comparator=model,n_pairs=5,p_wilcoxon=result))
    paired = pd.DataFrame(rows)
    all_folds = pd.DataFrame(rows)
    summary=[]
    for (ds,model),group in all_folds.groupby(["dataset","model"],sort=False):
        assert len(group)==5
        row=dict(dataset=ds,model=model)
        for m in METRICS:row.update({m+"_mean":group[m].mean(),m+"_std":group[m].std(ddof=0)})
        summary.append(row)
    per_class=pd.DataFrame(per_class)
    classes=per_class.groupby(["dataset","class_idx","cell_type"],as_index=False).agg(
        test_n_mean=("test_n","mean"),f1_samnet=("f1_samnet","mean"),
        f1_scdeepsort=("f1_scdeepsort","mean"),delta_f1=("delta_f1","mean"))
    for ds,g in classes.groupby("dataset"):
        rho,p=spearmanr(g.test_n_mean,g.delta_f1)
        spearman.append(dict(dataset=ds,classes=len(g),spearman_rho=rho,p_value=p))
    return {"table1_summary.csv":pd.DataFrame(summary),"tableS6_mcnemar.csv":pd.DataFrame(mcnemar),
            "tableS7_wilcoxon.csv":pd.DataFrame(wilcox),"tableS8_per_class_fold.csv":per_class,
            "tableS8_per_class_summary.csv":classes,"tableS8_spearman.csv":pd.DataFrame(spearman),
            "paired_fold_metrics.csv":paired}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"output/benchmark")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for name,table in compute().items():table.to_csv(args.output/name,index=False)
    print(f"Wrote {args.output}")

if __name__ == "__main__":
    main()


