"""Run public main-grid weights on the exact input cohort; compare saved predictions."""
import argparse, io
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pandas as pd
import torch

from inputs import ROOT, RESULTS, DATASETS, load_input, graph, split, checkpoint_bytes

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset",choices=DATASETS,required=True)
    ap.add_argument("--data-root",type=Path,default=ROOT/"data")
    ap.add_argument("--model",choices=("SAMNet","Baseline"),default="SAMNet")
    ap.add_argument("--fold",type=int,choices=range(5),nargs="+",default=list(range(5)))
    ap.add_argument("--output",type=Path,default=ROOT/"output/inference")
    ap.add_argument("--threads",type=int,default=4)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    sys.path.insert(0,str(ROOT/"samnet"))
    from ablations.SGMPNet_Gate import SGMPNet_G
    from ablations.Baseline import BaselineNet
    d=load_input(args.dataset,args.data_root)
    features=torch.from_numpy(d.x)
    g=graph(d.coords_norm) if args.model!="Baseline" else None
    args.output.mkdir(parents=True,exist_ok=True)
    for fold in args.fold:
        if args.model=="SAMNet":
            model=SGMPNet_G(features.shape[1],64,int(d.y.max())+1,4,.3)
            cp=RESULTS/"checkpoints"/args.dataset/f"checkpoint_sgmp_G_fold{fold}.pth"
            col="SAMNet"
        else:
            model=BaselineNet(features.shape[1],64,int(d.y.max())+1,.3)
            cp=RESULTS/"checkpoints"/args.dataset/f"checkpoint_baseline_fold{fold}.pth"
            col="Baseline"
        source = io.BytesIO(checkpoint_bytes(args.dataset, "sgmp_G" if args.model=="SAMNet" else "baseline", fold))
        model.load_state_dict(torch.load(source,map_location="cpu",weights_only=True),strict=True)
        model.eval()
        idx=split(args.dataset,fold)["test"]
        saved=pd.read_csv(RESULTS/"predictions"/args.dataset/f"fold{fold}.csv.gz",dtype={"cell_id":str})
        np.testing.assert_array_equal(d.ids[idx],saved.cell_id)
        np.testing.assert_array_equal(d.y[idx],saved.y_true)
        with torch.no_grad():
            pred=model(SimpleNamespace(g1=g,node_feature=features))["logits"][idx].argmax(1).numpy()
        mismatch=int((pred!=saved[col]).sum())
        pd.DataFrame(dict(row_id=idx,cell_id=d.ids[idx],y_true=d.y[idx],prediction=pred)).to_csv(
            args.output/f"{args.dataset}_{col}_fold{fold}.csv.gz",index=False)
        print(f"{args.dataset} {col} fold {fold}: {mismatch}/{len(idx)} prediction disagreements.")
        if mismatch:raise RuntimeError("Predictions differ; check the raw data and environment.")
if __name__=="__main__":
    main()

