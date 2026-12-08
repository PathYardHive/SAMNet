"""Read-only checks of the locally prepared paper source data.

This validates saved data and summaries; it does not certify public access,
retrain models, or replace the original checkpoint/prediction audits.
"""
from pathlib import Path
import argparse,csv,gzip,json,math,statistics

ROOT=Path(__file__).resolve().parents[1]
DATASETS={'Breast_Rep1':'breast','Breast_Sample2':'breast2','Lung':'lung','Brain_Alzheimers':'brain','Brain_Glioblastoma':'brain2','Kidney':'kidney','Pancreas':'pancreas','Skin':'skin','MERFISH_Lung':'GSM9049384_MERFISH_cell_annotation'}
EXPECTED_N={'Breast_Rep1':160047,'Breast_Sample2':116763,'Lung':161894,'Brain_Alzheimers':44955,'Brain_Glioblastoma':37134,'Kidney':56504,'Pancreas':140194,'Skin':99764,'MERFISH_Lung':58919}
METRICS=['acc','macro_f1','weighted_f1']
def folds(path):
    with path.open(newline='',encoding='utf-8-sig') as f:rs=list(csv.DictReader(f))
    assert len(rs)==5 and sorted(int(r['fold']) for r in rs)==list(range(5)),str(path)
    out={int(r['fold']):{m:float(r[m]) for m in METRICS} for r in rs}
    assert all(math.isfinite(v) and 0<=v<=1 for row in out.values() for v in row.values()),str(path)
    return out


def verify_graph_baselines():
    with (ROOT / 'results/monet_gatv2_fold_metrics.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    scores = {
        (row['dataset'], row['model'], row['metric'], int(row['fold'])): row
        for row in rows
    }
    models = ('monet', 'gatv2')
    expected = {
        (dataset, model, metric, fold)
        for dataset in DATASETS for model in models
        for metric in METRICS for fold in range(5)
    }
    assert len(rows) == len(scores) and scores.keys() == expected

    with (ROOT / 'results/monet_gatv2_summary.csv').open(newline='') as file:
        summaries = list(csv.DictReader(file))
    comparisons = {(row['dataset'], row['model']) for row in summaries}
    assert len(summaries) == len(comparisons)
    assert comparisons == {(dataset, model) for dataset in DATASETS for model in models}
    references = {
        dataset: folds(ROOT / 'results/robustness' / dataset / 'main/fold_metrics_sgmp_G.csv')
        for dataset in DATASETS
    }
    for summary in summaries:
        dataset, model = summary['dataset'], summary['model']
        for metric in METRICS:
            values, reference_values, deltas = [], [], []
            for fold in range(5):
                row = scores[dataset, model, metric, fold]
                value, reference = float(row['value']), float(row['samnet'])
                delta = 100 * (value - reference)
                assert 0 <= value <= 1, (dataset, model, metric, fold)
                assert math.isclose(reference, references[dataset][fold][metric], abs_tol=1e-12)
                assert math.isclose(delta, float(row['delta_vs_samnet_pp']), abs_tol=1e-10)
                values.append(value)
                reference_values.append(reference)
                deltas.append(delta)
            for suffix, value in (
                ('mean', statistics.fmean(values)),
                ('std', statistics.pstdev(values)),
                ('samnet_mean', statistics.fmean(reference_values)),
                ('delta_vs_samnet_pp', statistics.fmean(deltas)),
            ):
                assert math.isclose(value, float(summary[f'{metric}_{suffix}']), abs_tol=1e-10), (
                    dataset, model, metric, suffix
                )
    return len(scores) // len(METRICS)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--json',type=Path);args=ap.parse_args()
    required=['samnet/main.py','samnet/config.py','samnet/graph.py','samnet/robustness/run_robustness.py','samnet/ablations/run_k_ablation.py','scripts/plot_gpu_cost.py','results/gpu_cost/time_memory.xlsx','DATA_SOURCES.md','REPRODUCE.md']
    for rel in required:assert (ROOT/rel).is_file(),rel
    cohorts={};paired=[];main_scores=[]
    for ds,stem in DATASETS.items():
        name=stem+'.csv.gz' if ds=='MERFISH_Lung' else stem+'_cell_type_annotation_high_confidence.csv.gz'
        with gzip.open(ROOT/'data/annotations'/name,'rt',newline='') as f:
            rr=csv.DictReader(f);assert 'cell_id' in rr.fieldnames and 'cell_type' in rr.fieldnames
            ids=[r['cell_id'] for r in rr]
        assert len(ids)==len(set(ids))==EXPECTED_N[ds],ds
        cohorts[ds]=len(ids)
        for tag in ['main','off25','off50']:
            base=folds(ROOT/'results/robustness'/ds/tag/'fold_metrics_baseline.csv')
            sam=folds(ROOT/'results/robustness'/ds/tag/'fold_metrics_sgmp_G.csv')
            row=dict(dataset=ds,tag=tag,n_paired_folds=5)
            for m in METRICS:
                delta=[100*(sam[i][m]-base[i][m]) for i in range(5)]
                row[m+'_delta_mean_pp']=statistics.fmean(delta)
                row[m+'_positive_folds']=sum(v>0 for v in delta)
            paired.append(row)
            if tag=='main':
                for model,data in [('Baseline',base),('SAMNet',sam)]:
                    main_scores.append(dict(dataset=ds,model=model,**{m:dict(mean=statistics.fmean(r[m] for r in data.values()),std_population=statistics.pstdev(r[m] for r in data.values())) for m in METRICS}))
    with (ROOT/'results/k_ablation/summary_k_ablation.csv').open() as f:archived=list(csv.DictReader(f))
    assert len(archived)==9
    for row in archived:
        rs=folds(ROOT/'results/k_ablation'/row['dataset']/('K'+row['k'])/'fold_metrics_sgmp_G.csv')
        for m in METRICS:
            vals=[r[m] for r in rs.values()]
            assert abs(statistics.fmean(vals)-float(row[m+'_mean']))<=.000051
            assert abs(statistics.pstdev(vals)-float(row[m+'_std']))<=.000051
    graph_baseline_folds = verify_graph_baselines()
    report=dict(local_material_checks_passed=True,annotation_cohorts=cohorts,grid_configurations_verified=27,paired_robustness_folds=135,K_configurations_verified=9,K_folds_verified=45,table_1_monet_gatv2_folds_verified=graph_baseline_folds,main_grid_scores=main_scores,grid_effects=paired,public_release_verified=False,fresh_full_benchmark_retraining_performed=False,notes=['All checks above are local. Anonymously accessible repository and archive must be verified separately.','Core SAMNet/Baseline main-grid metrics are canonical; do not substitute legacy stat_5fold_out summary means without matching prediction versions.','Original raw matrices, historical checkpoints and complete per-method prediction versions are needed to reproduce every paper comparison from scratch.'])
    if args.json:
        args.json.parent.mkdir(parents=True,exist_ok=True);args.json.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'Local source checks passed: 9 annotation cohorts; 135 paired robustness folds; 45 K-sensitivity folds; {graph_baseline_folds} MoNet and GATv2 folds for Table 1.')
    print('Public release verification: pending. This command does not train models or modify result files.')
if __name__=='__main__':main()
