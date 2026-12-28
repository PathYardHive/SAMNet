"""Launch explicit SGMP component or edge-geometry sensitivity experiments.

New runs produce separate outputs. The historical geometry perturbation operation
has not been independently identified; choose the operator explicitly.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
MODES=("full","no_spatial_attention","no_geo_gate","no_residual","shuffle","noise","zero")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=MODES,nargs="+",required=True)
    parser.add_argument("--output",type=Path,default=ROOT/"output/component_ablation")
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    dataset=os.environ.get("SCST_TAG","Breast_Rep1")
    for mode in args.mode:
        geometry=mode if mode in ("shuffle","noise","zero") else "none"
        sgmp="full" if geometry!="none" else mode
        env=dict(os.environ,SCST_EXP_MODE="sgmp_G",SCST_SGMP_MODE=sgmp,SCST_K="8",
                 SCST_GEOMETRY_PERTURBATION=geometry,SCST_SAVE_PATH=str(args.output.resolve()/mode),
                 SCST_SPLIT_OUT=str(args.output.resolve()/mode/"splits"/dataset))
        cmd=[sys.executable,str(ROOT/"samnet/main.py"),"42","0,0","main"]
        print(dataset,mode,env["SCST_SAVE_PATH"],flush=True)
        if not args.dry_run: subprocess.run(cmd,cwd=ROOT,env=env,check=True)

if __name__=="__main__":
    main()
