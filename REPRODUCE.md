# Reproducing the SAMNet benchmark

Use the repository root and the Python 3.10 Linux or WSL2 environment in [requirements-tested.txt](requirements-tested.txt). See the [data layout](data/README.md) for provider files. The supplied predictions support scoring without raw matrices.

## Verification

```bash
python scripts/check_fold_weights.py
python scripts/verify_release.py
python scripts/verify_fold_metrics.py
python analysis/benchmark/score_predictions.py --output output/benchmark
python analysis/benchmark/score_strata.py --output output/strata.csv
python analysis/benchmark/score_adapted_baselines.py --output output/adapted
python analysis/benchmark/annotation_sensitivity.py --output output/annotation
python analysis/neighborhood_sensitivity/summarize_results.py --output output/k
```

`verify_release.py --require-assets` checks the two optional [binary archives](RELEASE_ASSETS.md). `scripts/verify_training.py` validates the 635 weighted training records, counts, weights, validation epochs and prediction scores.

## Main-grid training

Start with an empty output directory. `--use-recorded-settings` selects the recorded thread and batch settings and restores the saved initial state for each SAMNet fold.

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export CUDA_VISIBLE_DEVICES=""
for model in Baseline SAMNet; do
  python analysis/training/train_paired.py --package . --data-root data --model "$model" --use-recorded-settings
done
python analysis/training/train_additional_models.py --package . --data-root data --use-recorded-settings \
  --dataset Breast_Rep1 Breast_Sample2 Lung Brain_Alzheimers Brain_Glioblastoma Kidney Pancreas Skin MERFISH_Lung \
  --model GraphSAGE GAT MoNet GATv2
python analysis/training/train_additional_models.py --package . --data-root data --use-recorded-settings \
  --dataset Breast_Rep1 Breast_Sample2 Lung Brain_Alzheimers Brain_Glioblastoma Kidney Pancreas \
  --model No_spatial_attention No_geometry_gate No_residual Edge_shuffle
```

See the [training guide](analysis/training/README.md) for receiver batching and random states. Each weighted fit estimates class weights from its training fold. Validation Macro F1 selects the checkpoint. The main grid uses K = 8 and the assignments in `results/splits/`. The full-graph `samnet/main.py` trainer also computes weights from the active mask.

## Grid and K sensitivity

The offset runs verify the supplied partitions by reconstructing them from the grid settings. The K experiment uses the main-grid Baseline. Each K, including 8, has its own SAMNet fits.

```bash
for ds in Breast_Rep1 Breast_Sample2 Lung Brain_Alzheimers Brain_Glioblastoma Kidney Pancreas MERFISH_Lung Skin; do
  threads=3
  if [ "$ds" = Skin ]; then threads=6; fi
  for tag in off25 off50; do
    python analysis/training/strict_reuse/run_sensitivity.py --package . --data-root data --dataset "$ds" --tag "$tag" --threads "$threads"
  done
done
for ds in Skin Breast_Rep1; do
  settings="K4 K8 K12 K16"
  if [ "$ds" = Skin ]; then settings="$settings K24"; fi
  for tag in $settings; do
    python analysis/training/strict_reuse/run_sensitivity.py --package . --data-root data --dataset "$ds" --tag "$tag" --threads 6
  done
done
```

## Checkpoint inference and comparators

Place `core_checkpoints.zip` in `release_assets/` for inference. Use other dataset names and folds 0–4 for additional checks.

```bash
python analysis/benchmark/infer_core.py --dataset Breast_Rep1 --model Baseline --fold 0
python analysis/benchmark/infer_core.py --dataset Breast_Rep1 --model SAMNet --fold 0
python third_party/scdeepsort/run_folds.py --dataset Breast_Rep1 --fold 0 --prepare-only
python third_party/scdeepsort/run_folds.py --dataset Breast_Rep1 --fold 0 --gpu -1
```

scDeepSort uses unweighted cross-entropy and random initialisation without HCL pretraining. The [adapted comparison](results/adapted_spatial_baselines/README.md) uses the GraphST and STAGATE test predictions for the same cells and folds as SAMNet. The class-weight policies for these adaptations are unknown.

## Derived analyses and figures

```bash
python analysis/boundary_events/analyze_boundary_events.py --output output/boundary
python analysis/boundary_events/standardise_interfaces.py --output output/interface_standardisation.json
python analysis/spatial_context/analyze.py --output output/spatial_context
python analysis/abundance_headroom/analyze.py --output output/headroom
python analysis/external_reference_validation/score_external_references.py --output output/external_references
python analysis/breast_independent_donors/compare_sample2.py --output output/sample2_reference
python analysis/benchmark/plot_benchmark.py --output output/figures
python analysis/benchmark/plot_component_ablation.py --output output/figures
for ds in Breast_Rep1 Breast_Sample2 Lung; do
  python analysis/boundary_events/plot_boundary_events.py --dataset "$ds"
done
python analysis/fitted_diagnostics/plot_saved.py --output output/figures
```

The diagnostic plotting command uses `fitted_diagnostics.zip`. For a raw-data check use `python analysis/fitted_diagnostics/compute_from_checkpoints.py --dataset Breast_Rep1 --data-root data`. The complete set of figures is in `results/figures/`.

The external-reference evaluation uses the matched Sample2 lineage table supplied in the repository. To check it against a locally exported copy of the source annotations, follow the [external RNA reference guide](analysis/external_reference_validation/README.md) and pass `--published-labels`. The resulting table and boundary masks use the same target cohort in both modes.

## Cross-donor transfer and external gene-expression references

Rep1 to Sample2 uses 280 shared Ensembl features and source-fitted expression statistics, class weights and frozen target inference.

```bash
python analysis/breast_cross_section_transfer/run_transfer.py --data data --output output/rep1_sample2
```

The independent B1_2 to B4 transfer has instructions in [analysis/breast_independent_donors/README.md](analysis/breast_independent_donors/README.md). Its reference matrix can be reconstructed from GEO by the reference preparation utilities. Obtain the third-party per-cell expression panels from the public sources listed in [DATA_SOURCES.md](DATA_SOURCES.md) and consult their licence terms. The commands below illustrate the preparation steps.

```bash
python analysis/external_reference_inputs/prepare_query_counts.py --data-root data --dataset Breast_Sample2
python analysis/external_reference_inputs/build_reference_panels.py breast --raw-reference-dir /path/to/geo/reference/files
python analysis/external_reference_inputs/transfer_reference_labels.py --dataset Breast_Sample2
```

The independent donor run uses the reconstructed Breast_Sample2_GSE176078_6donors.npz from local_reference_data/panel_refs/. For more reference series see `build_reference_panels.py --help` and the metadata/links in [DATA_SOURCES.md](DATA_SOURCES.md). The supplied scores and exact neighbour sets support evaluation without downloading the reference expression matrices. Rebuilding the reference panels requires the provider matrices and the corresponding annotation files. The cross-donor and reference agreement analyses are conditional on the label-construction scheme.

## GPU profiling

```bash
python scripts/plot_gpu_cost.py --xlsx results/gpu_cost/time_memory.xlsx --out-dir output/gpu_cost
```

Figure S11 reports fixed 100-epoch profiling, seeds 42–46, synchronized GPU wall time and peak reserved memory on RTX 3090 hardware, excluding input/preprocessing and graph construction. The profiling F1 is separate from Table 1.


