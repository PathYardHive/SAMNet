"""Verify version-aligned publication results, partitions, source hashes and assets."""
from pathlib import Path
import argparse
import sys
import json
import hashlib
import gzip
from zipfile import ZipFile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results"
sys.path.insert(0,str(ROOT/"analysis/benchmark"))
from score_predictions import compute, DATASETS
from score_adapted_baselines import compute as adapted
from annotation_sensitivity import compute as sensitivity
from inputs import split,anchor
from verify_training import verify_training

def check_manifest(path, *, optional=False):
    for row in path.read_text(encoding="utf-8").splitlines():
        digest,name=row.split("  ",1)
        f=ROOT/name
        if optional and not f.exists():
            print(f"Optional release asset absent: {name}")
            continue
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Missing or changed asset {name}")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-assets",action="store_true")
    args=parser.parse_args()
    check_manifest(ROOT/"SHA256SUMS")
    check_manifest(ROOT/"RELEASE_ASSET_SHA256SUMS",optional=not args.require_assets)
    verify_training()
    for filename,actual in compute().items():
        expected=pd.read_csv(RESULTS/"benchmark"/filename)
        cols=list(actual.columns)
        keys=[k for k in ("dataset","fold","model","comparator","class_idx","cell_type") if k in cols]
        pd.testing.assert_frame_equal(expected[cols].sort_values(keys).reset_index(drop=True),
                                      actual[cols].sort_values(keys).reset_index(drop=True),
                                      check_dtype=False,atol=1e-10,rtol=0)
        print(f"{filename}: {len(actual)} rows agree")
    for ds in DATASETS:
        size=len(anchor(ds))
        for fold in range(5):
            ids=split(ds,fold)
            np.testing.assert_array_equal(np.sort(np.concatenate(tuple(ids.values()))),np.arange(size))
    path=ROOT/"release_assets/core_checkpoints.zip"
    if path.exists():
        with ZipFile(path) as z:
            assert len(z.namelist())==90 and z.testzip() is None
            for ds in DATASETS:
                for fold in range(5):
                    for model in ("baseline","sgmp_G"):
                        assert z.getinfo(f"{ds}/checkpoint_{model}_fold{fold}.pth").file_size>0
        print("90 core checkpoints are available in the release asset.")
    b=ROOT/"analysis/boundary_events"
    source=json.loads((b/"results/input_audit.json").read_text())
    for ds,data in source["datasets"].items():
        for item in data["source_inputs"]:
            fold=item["fold"]
            f=b/"inputs"/ds/"boundary"/f"boundary_info_fold{fold}.csv.gz"
            assert hashlib.sha256(gzip.decompress(f.read_bytes())).hexdigest()==item["boundary_sha256"]
    fold_scores,summary=adapted()
    pd.testing.assert_frame_equal(fold_scores,pd.read_csv(RESULTS/"adapted_spatial_baselines/fold_metrics.csv"),check_dtype=False,atol=1e-10,rtol=0)
    pd.testing.assert_frame_equal(summary,pd.read_csv(RESULTS/"adapted_spatial_baselines/summary.csv"),check_dtype=False,atol=1e-10,rtol=0)
    print("70 adapted comparator folds and 14 Table S9 model-section rows agree.")
    summary,folds=sensitivity()
    pd.testing.assert_frame_equal(summary,pd.read_csv(RESULTS/"annotation_sensitivity/summary.csv"),check_dtype=False,atol=1e-10,rtol=0)
    print(f"All {len(summary)} annotation-sensitivity rows agree.")
    assert len(list((RESULTS/"displayed_tables").glob("*.csv")))==34
    assert len(list((RESULTS/"figures").glob("*.png")))==19
    assert len(list((RESULTS/"figures").glob("*.pdf")))==19
    assert len(pd.read_csv(RESULTS/"benchmark/table2_strata.csv"))==280
    assert len(pd.read_csv(RESULTS/"grid/paired_folds.csv"))==135
    assert len(pd.read_csv(RESULTS/"k/paired_folds.csv"))==45
    assert len(pd.read_csv(RESULTS/"ablation/fold_metrics.csv"))==175
    print("Verified 45 complete partitions, 35 boundary files, 34 table panels and 19 figures.")

if __name__=="__main__":
    main()
