# Reproducing the SAMNet results

Run commands from the repository root in Linux/WSL. The repository supplies code, processed annotations and saved paper results. A full historical benchmark rerun also requires the archived inputs listed below.

## Environment and inputs

The MoNet and GATv2 runs for Table 1 used Python 3.10 and CPU. Figure S11 used an RTX 3090 with PyTorch/DGL 2.1.0+cu118. `requirements.txt` lists the project dependencies.

For a new CUDA 11.8 environment, the supplied setup recipe is:

```bash
ENV_NAME=samnet_repro bash scripts/install_env_wsl_cu118.sh
conda activate samnet_repro
python -c "import torch, dgl; print(torch.__version__, dgl.__version__, torch.cuda.is_available())"
```

Use a new environment name because the installer reinstalls packages in an existing environment of that name. The recipe has been reviewed. A fresh environment installation has yet to be verified.

Download the exact original releases in [DATA_SOURCES.md](DATA_SOURCES.md), following [data/README.md](data/README.md). The nine compressed annotation CSVs are included. Raw matrices, historical split `.npz` anchors and matching checkpoints/predictions must be obtained separately or regenerated. A permanent archive containing all those historical versions has not been verified.

## Check the saved source data without training

```bash
python scripts/verify_release.py --json /tmp/samnet_local_release_audit.json
```

This standard-library command checks nine annotation ID cohorts, 27 grid/model-pair configurations (135 paired folds), nine K configurations (45 folds), and the 90 MoNet and GATv2 fold scores supporting Table 1. It recomputes means, population SDs and paired gains from the saved fold metrics. With `--json` it writes a separate report.

## Model comparisons (Table 1)

```bash
python samnet/main.py 42 0,0 main
```

Configure `samnet/config.py` for the selected dataset and model. The shared `EXP_MODE` setting selects the graph baselines `gat`, `graphsage`, `monet` and `gatv2`. Xenium path/model overrides include `SCST_DATA_DIR`, `SCST_ANNO`, `SCST_TAG`, `SCST_EXP_MODE`, `SCST_SAVE_PATH` and `SCST_K`. For MERFISH, select the MERFISH loader in `samnet/main.py` and set `TAR_PATH`, `SAMPLE_PATH` and `ANNO_FILE`.

The default full-model mode is `samnet`; archived runs use the legacy `sgmp_G` implementation. To reproduce an archived comparison, retain its exact mode, inputs, split anchors and selected prediction version rather than treating current defaults as an interchangeable historical checkpoint. The supplied entry point trains one selected dataset/model and is not a complete external-baseline benchmark launcher. The scDeepSort comparison in this study uses random initialisation, **without HCL pretraining**.

The transductive protocol uses `grid_n=8`, seed 42 and K=8. It floors coordinate-derived block indices without clipping, shuffles the occupied encoded block IDs and uses `numpy.array_split` to assign five test groups. Boundary indices can produce additional encoded blocks; do not assume exactly 64 occupied blocks or fixed 13/13/13/13/12 group sizes. For fold f, remaining block IDs are shuffled with seed 42+f and `int(0.8/0.9 * n_remaining)` assigned to training, the rest to validation. Test labels are excluded from loss, while the graph and unlabelled node features remain available throughout training.

Current SAMNet and expression-only baseline core scores are in `results/robustness/<dataset>/main/`. The Table 1 MoNet and GATv2 summary and per-fold scores are in `results/monet_gatv2_summary.csv` and `results/monet_gatv2_fold_metrics.csv`. Some historical summaries under `results/stat_5fold_out/` use different prediction versions from the current Table 1. See the [paper results index](results/README.md) for the scope of the historical boundary exports and their relationship to Table S14.

## Grid placement sensitivity (Table S10)

```bash
python samnet/robustness/run_robustness.py
```

Select the dataset and model before each run. The runner invokes main/off25/off50 at seed 42, five folds each. Runtime outputs are under `samnet/results/robustness/<dataset>/<tag>/`; the frozen paper CSVs are under `results/robustness/`. Extra-seed runs are optional extensions and are not part of the reported 15-fold sensitivity result. `analyze_robustness.py` defaults to Breast_Rep1 and may include extra-seed folders: inspect its selected dataset and input tags before using it. Use the read-only checker above for the archived nine-dataset means and gains.

The 15 folds overlap in their underlying cells and are descriptive repeats. With five nonzero pairs, the minimum two-sided exact Wilcoxon p-value is 0.0625. Cell-level bootstrap and Bonferroni-corrected McNemar results are conditional on the saved fold and do not remove spatial dependence.

## Neighbourhood sensitivity (Table S11)

The following commands inspect exactly the reported K ranges without fitting:

```bash
python samnet/ablations/run_k_ablation.py --datasets Skin --ks 4 8 12 16 24 --dry-run
python samnet/ablations/run_k_ablation.py --datasets Breast_Rep1 --ks 4 8 12 16 --dry-run
```

Remove `--dry-run` to fit missing jobs. Input checks require the original raw-data layout. `verify_release.py` checks the saved paper CSVs. Table S11 reports full SAMNet (`sgmp_G`) performance at each K. `samnet/ablations/summarize_k_ablation.py` regenerates the summary and writes files.

## GPU cost source data (Figure S11)

```bash
python scripts/plot_gpu_cost.py --xlsx results/gpu_cost/time_memory.xlsx --out-dir /tmp/samnet_gpu_figures
```

This plots the saved workbook, not a fresh benchmark. Profiling used fixed 100 epochs, seeds 42–46, no early stopping, synchronised GPU wall-clock time and peak reserved GPU memory. It excludes data loading/preprocessing/graph construction and initial device transfer. Profiling Macro F1 is not an accuracy source for Table 1.

## Statistical scripts and large artefacts

The statistical entry point is `samnet/statistic/run_5fold_stat.py`, using `samnet/statistic/statistical_test.py`. It requires the matching historical checkpoints and external scDeepSort outputs and is not a standalone reconstruction from the small summary CSVs. Fixed seeds alone cannot resolve mismatched inputs, checkpoint selection or prediction versions. Preserve existing archived metrics until a version-aligned rerun is independently checked.
