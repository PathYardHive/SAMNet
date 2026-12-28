"""Rebuild the four heterogeneity strata in Table 2 from archived masks and held-out predictions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from inputs import ROOT, RESULTS, DATASETS


def score():
    boundary = ROOT / "analysis/boundary_events"
    thresholds = pd.read_csv(boundary / "results/by_section.csv").set_index("dataset").threshold
    data = []
    for ds in DATASETS[:7]:
        for fold in range(5):
            path = boundary / "inputs" / ds / "boundary" / f"boundary_info_fold{fold}.csv.gz"
            mask = pd.read_csv(path, usecols=["cell_id", "heterogeneity"], dtype={"cell_id": str})
            pred = pd.read_csv(RESULTS / "predictions" / ds / f"fold{fold}.csv.gz", dtype={"cell_id": str})
            frame = pred.merge(mask, on="cell_id", validate="one_to_one")
            if len(frame) != len(pred) or len(mask) != len(frame):
                raise ValueError(f"Incomplete masks for {ds}, fold {fold}")
            h = frame.heterogeneity
            frame["stratum"] = np.select(
                [h == 0, h <= 0.375, h <= thresholds[ds]], ["Internal", "Weak", "Moderate"], default="Strong")
            for stratum, grp in frame.groupby("stratum"):
                for model in ("Baseline", "SAMNet"):
                    data.append(dict(dataset=ds, fold=fold, stratum=stratum, model=model, n=len(grp),
                                     acc=grp[model].eq(grp.y_true).mean(),
                                     macro_f1=f1_score(grp.y_true, grp[model], average="macro", zero_division=0)))
    return pd.DataFrame(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/strata.csv")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table = score()
    table.to_csv(args.output, index=False)
    print(f"{len(table)} fold-by-stratum rows written to {args.output}")
