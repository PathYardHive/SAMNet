# SAMNet — Spatial geometry-aware message passing for cell type annotation

This repository contains the model, analysis code, fixed spatial splits, held-out predictions, fit records, tables and figures. SAMNet combines expression with spatial displacement and distance to predict cell types from single-cell spatial transcriptomics.

## Evaluation protocol

Each weighted fit estimates inverse-frequency class weights from its training cells. Validation Macro F1 selects the checkpoint. The benchmark uses a transductive graph built from section-wide expression and coordinates. Boundary and external-reference analyses use held-out predictions after selection.

The nine main-grid datasets showed an equal-weight mean Macro F1 gain of 1.76 percentage points over the expression-only Baseline. All nine section means were positive. Seven primary sections retained positive differences across the three grid origins. Skin and MERFISH lung showed sign changes under grid translation.

## Quick start

Use Python 3.10 in the tested Linux or WSL2 CPU environment. Run these commands from the repository root.

```bash
conda create -n samnet python=3.10
conda activate samnet
bash scripts/install_cpu.sh
python examples/synthetic_demo.py
python scripts/check_fold_weights.py
python scripts/verify_release.py
```

The checker uses the packaged predictions and requires no raw expression matrices. [REPRODUCE.md](REPRODUCE.md) covers training, inference and figure generation.

## Files

- [Source tables and figures](results/README.md) cover 635 distinct weighted fits, 135 spatial partitions and 19 figures.
- [Training records](results/training_inventory.csv) link each fit to its training counts, class weights, validation history and prediction file.
- [Validation notes](VALIDATION.md) describe the checks and limits.
- [Data sources](DATA_SOURCES.md) and [data terms](DATA_LICENSES.md) document the input releases and derived fields.
- [Optional binary assets](RELEASE_ASSETS.md) contain 90 core checkpoints and fitted diagnostic arrays.
- [Evaluation protocol and experiments](RELEASE_NOTES.md) describe the training, scoring and sensitivity analyses.

The main comparison includes six models fitted with training-fold weights and scDeepSort, which uses unweighted cross-entropy. Table S9 compares SAMNet with supervised adaptations of GraphST and STAGATE on the same cells and folds. The class weights for these two adaptations are unknown.

The SAMNet software uses the [MIT licence](LICENSE). The separate [scDeepSort component](third_party/scdeepsort/README.md) uses [GPL-3.0](third_party/scdeepsort/LICENSE). See [licensing and attribution](DATA_LICENSES.md) for the data sources, applicable terms and processing steps.
