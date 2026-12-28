# SPDX-License-Identifier: GPL-3.0-only
# Adapted from scDeepSort (https://github.com/ZJUFanLab/scDeepSort).
# Modified for the SAMNet comparison on 2026-12-27. See README.md and LICENSE
# in third_party/scdeepsort for the changes and full GPL-3.0 terms.

"""Reconstruct the original external-split scDeepSort inputs and run selected folds."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import numpy as np
from scipy.sparse import csr_matrix, save_npz
from data_transformer import build_common_assets, make_fold_split

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"analysis/benchmark"))
from inputs import load_input, split, DATASETS

def reconstruct(dataset, raw, output):
    d=load_input(dataset,raw)
    provenance=json.loads((HERE/"source_provenance.json").read_text())
    expected=list(provenance["datasets"][dataset]["gene2id"])
    assert d.genes.tolist()==expected, "Expression feature order differs from the original external interface."
    output.mkdir(parents=True,exist_ok=True)
    # Original data_transformer traversed the gene-by-cell CSV and retained values > 0.
    # Use the same gene-major edge order and the fixed original label/row coding.
    all_rows=[];all_cols=[];all_weights=[]
    for offset in range(0,len(expected),100):
        chunk=d.x[:,offset:offset+100].T
        gene,cell=np.nonzero(chunk>0)
        values=chunk[gene,cell]
        all_rows.append(cell);all_cols.append(gene+offset);all_weights.append(values.astype(np.float64))
    row=np.concatenate(all_rows);col=np.concatenate(all_cols);weight=np.concatenate(all_weights)
    save_npz(output/"expr_matrix.npz",csr_matrix((weight,(row,col)),shape=d.x.shape))
    np.save(output/"cell_labels.npy",d.y)
    (output/"gene2id.json").write_text(json.dumps({g:i for i,g in enumerate(expected)}))
    np.savez_compressed(output/"cell_gene_edges.npz",src=row.astype(np.int64)+len(expected),
                        dst=col.astype(np.int64),weight=weight)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=DATASETS,required=True)
    parser.add_argument("--data-root",type=Path,default=ROOT/"data")
    parser.add_argument("--source-csv-dir",type=Path,help="Optional original scDeepSort CSV exports for exact decimal inputs")
    parser.add_argument("--output",type=Path,default=ROOT/"output/scdeepsort")
    parser.add_argument("--fold",type=int,choices=range(5),nargs="+",default=list(range(5)))
    parser.add_argument("--gpu",type=int,default=-1)
    parser.add_argument("--num-workers",type=int,default=4)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--epochs",type=int,default=100)
    args=parser.parse_args()
    out=args.output.resolve()/args.dataset
    assets=out/"common_assets"
    if args.source_csv_dir:
        build_common_assets(args.source_csv_dir,"human_"+args.dataset.lower(),assets,threshold=0,chunk_size=100)
        expected=json.loads((HERE/"source_provenance.json").read_text())["datasets"][args.dataset]["gene2id"]
        assert json.loads((assets/"gene2id.json").read_text())==expected
        from inputs import anchor
        np.testing.assert_array_equal(np.load(assets/"cell_labels.npy"),anchor(args.dataset).y_true)
    else:
        reconstruct(args.dataset,args.data_root,assets)
    for fold in args.fold:
        split(args.dataset,fold)
        dd=out/f"split_fold{fold}"; target=out/f"result_fold{fold}"
        make_fold_split(assets,ROOT/"results/splits"/args.dataset/f"fixed_3way_split_fold{fold}.npz",dd)
        if not args.prepare_only:
            subprocess.run([sys.executable,str(HERE/"train.py"),"--species","human","--tissue",args.dataset,
                            "--gpu",str(args.gpu),"--external-split-dir",str(dd),
                            "--result-save-dir",str(target),"--n_epochs",str(args.epochs),
                            "--early-stop","--patience","50","--num-workers",str(args.num_workers)],
                           cwd=HERE,check=True)

if __name__=="__main__":
    main()
