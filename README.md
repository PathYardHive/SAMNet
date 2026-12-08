# SAMNet: Spatial Geometry-aware Message Passing for Cell Type Annotation in Single-cell Spatial Transcriptomics

SAMNet is a **spatially aware cell type annotation framework** for single-cell resolution spatial transcriptomics. In heterogeneous tissues, neighbouring cells share highly overlapping expression profiles, so transcriptome features alone are often insufficient to resolve cell identity. The core module of SAMNet, **SGMP (Spatial Geometry-aware Message Passing)**, feeds the 2-D relative displacement and Euclidean distance between cells into graph message passing as explicit edge-level geometric inputs, adaptively fuses the two information sources through **dual attention** (expression attention + spatial attention), and includes an auxiliary message gate and residual update. The residual pathway retains the input representation; fitted gate patterns are descriptive diagnostics rather than evidence of a protective mechanism.

Paper: *SAMNet: spatial geometry-aware message passing for cell type annotation in single-cell spatial transcriptomics*

## Overall Architecture

SAMNet consists of three sequentially connected parts: **Input Projector → SGMP block → Cell Type Classification Head**.

```
Gene Expression X (N×G)  +  Spatial Coordinates P (N×2)
                    │
                    ▼
        Input Projector ──► H⁰ (N×d)
                    │
                    ▼
   SGMP (Spatial Geometry-aware Message Passing)
    ├── Geometry Encoder  : edge-level geometric triplet (Δx, Δy, d) → spatial embedding
    ├── Dual Attention    : expression attention + spatial attention (learnable β)
    ├── Message Gating    : auxiliary geometric and expression-dependent terms
    └── Residual + LayerNorm : retains the input representation
                    │
                    ▼
        Classification Head ──► Cell Type Prediction (N×C)
```

Unlike conventional spatial graph methods that rely only on graph topology (GCN, GraphST, etc.), SGMP lets continuous 2-D displacements and distances **enter the message function explicitly as independent variables**; the KNN graph supplies only adjacency topology, no distance weighting is applied there, and all spatial geometry is modelled explicitly inside the SGMP block.

## Paper Components ↔ Code Map

| Paper component | Code location |
|---|---|
| Input Projector | `samnet/models/sgmp/encoder.py` |
| Geometry Encoder | `samnet/models/sgmp/geometry.py` |
| Dual Attention (expression / spatial) | `samnet/models/sgmp/attention.py` |
| Full SGMP layer (gating + residual + ablation switches) | `samnet/models/sgmp/sgmp_gate.py` |
| Full SAMNet model | `samnet/models/SAMNet.py` |
| Classification Head | `samnet/models/classifier.py` |

## Repository Structure

```
SAMNet/
├── samnet/                    # Main framework
│   ├── main.py                # Training entry: 5-fold spatial-block CV
│   ├── config.py              # All hyperparameters and paths
│   ├── preprocess.py          # Xenium / MERFISH preprocessing (log1p + z-score + KNN graph)
│   ├── graph.py               # Spatial KNN graph + edge geometry + spatial-block K-fold split (grid offset supported)
│   ├── engine/                # Trainer / Loss / Evaluate
│   ├── models/
│   │   ├── SAMNet.py          # Full SAMNet (InputProjector + SGMP + classifier)
│   │   ├── classifier.py      # Classification head
│   │   └── sgmp/              # SGMP module (encoder / geometry / attention / sgmp_gate)
│   ├── ablations/             # Baselines and the K-neighbour ablation
│   │   ├── Baseline.py / GAT.py / GraphSAGE.py / GeometricBaselines.py / SGMPNet_Gate.py
│   │   ├── run_k_ablation.py        # K-neighbour sensitivity batch runner
│   │   └── summarize_k_ablation.py # mean+-std summary table
│   ├── statistic/             # Statistical significance testing
│   │   ├── statistical_test.py    # Bootstrap CI / McNemar / Bonferroni-FDR
│   │   ├── run_5fold_stat.py      # 5-fold statistics (incl. scDeepSort comparison)
│   │   └── infer_5fold_samnet.py  # 5-fold inference, exports predictions
│   ├── robustness/            # Robustness experiments
│   │   ├── run_robustness.py      # Multi-seed / multi-offset robustness runs
│   │   └── analyze_robustness.py  # Summary + pooled Wilcoxon test
│   └── uncertainty/
│       └── plot_uncertainty.py    # Uncertainty visualisation
├── analysis/                  # Paper figures and in-depth analyses
│   ├── scDeepSort_outperformance_analysis.py  # 5-fold per-class F1 / Spearman vs scDeepSort
│   ├── compare_proformance.py # Model comparison figures
│   ├── plot_column_proformance.py / plot_distribution.py / plot_distance.py
│   └── convert_samnet_kfold_to_adata.py  # Convert predictions to AnnData
├── boundary/                  # Tissue boundary error analysis (heterogeneity score, correction rate, 5-fold plots)
├── data/                      # Data directory (see data/README.md)
│   └── annotations/           # Cell type annotations per dataset (csv.gz)
├── results/                   # Key paper results (5-fold stats / boundary / robustness / K-neighbour ablation / GPU cost, see results/README.md)
├── scripts/                   # Release checks, environment setup and GPU-cost plotting
├── Per_F1_analysis/           # Example per-class F1 outputs (Spearman)
└── figures/                   # Figure output directory
```

## Installation

> **Verified platform**: Ubuntu (Linux, x86_64). All experiments were run and tested on Linux; Windows users are advised to run under [WSL2](https://learn.microsoft.com/windows/wsl/) to avoid DGL/CUDA compatibility issues.

```bash
# conda recommended
conda create -n samnet python=3.10
conda activate samnet

# Install DGL matching your CPU/CUDA setup: https://www.dgl.ai
# CPU version: pip install dgl

pip install -r requirements.txt
```

## Data Preparation

Experiments cover **9 tissue sections (8 Xenium + 1 MERFISH)**: breast (Rep1 and Sample 2), lung, brain (Alzheimer's disease), brain (glioblastoma), kidney, pancreas, skin and MERFISH lung cancer. All nine are included in the 5-fold evaluation and in the grid-offset robustness experiments; component ablations and historical boundary analyses cover the seven Xenium sections other than Skin. See Table S13 and [DATA_SOURCES.md](DATA_SOURCES.md) for the dataset releases and input versions.

1. **10x Genomics Xenium**: place each dataset's `outs/` directory (containing `cells.csv.gz` and `cell_feature_matrix.h5`) under `data/<dataset_name>/outs/`
2. **MERFISH (GEO: GSE299886)**: download `GSE299886_RAW.tar` into `data/`

Cell type annotation files are already included in `data/annotations/`. Download links and directory conventions are documented in [data/README.md](data/README.md). Select paths and dataset tags in `samnet/config.py`; MERFISH also requires selecting its loader in `samnet/main.py`. Follow [REPRODUCE.md](REPRODUCE.md) for the actual commands and historical-version requirements.

## Evaluation protocol

SAMNet uses transductive five-fold spatial-block cross-validation. The code floors coordinate-derived indices at `grid_n=8` without clipping, shuffles occupied encoded block IDs with seed 42 and assigns five test groups with `numpy.array_split`. It reshuffles the remaining IDs per fold with seed 42+fold and assigns `int(0.8/0.9 * n_remaining)` to training, the rest to validation. Do not assume exactly 64 occupied blocks or a fixed 7:1:2 allocation. Test labels are excluded from loss; full-graph unlabelled features and adjacency remain available in training.

Within-fold bootstrap and Bonferroni-corrected McNemar tests provide conditional summaries. Five-pair exact Wilcoxon tests cannot attain p<0.05 (minimum 0.0625). The three grid-origin repeats use the same cells and seed; pooled 15-fold tests are descriptive. The reported grid experiment does not establish extra-seed robustness.

## Usage

> All commands below are run from the **repository root**.

### 1. Train SAMNet (5-fold spatial-block CV)

```bash
# EXP_MODE = "samnet" in config.py (default)
python samnet/main.py
```

Optional arguments: `python samnet/main.py [seed] [offset_x,offset_y] [tag]`, e.g. `python samnet/main.py 42 0.25,0.25 off25` runs with a grid offset for robustness. Each fold saves its best checkpoint and `fold_metrics_<EXP_MODE>.csv` under `samnet/results/robustness/<DATASET_TAG>/<tag>/`.

### 2. Ablations and Baselines

Model-level ablation is selected via `EXP_MODE` in `samnet/config.py`:

| EXP_MODE | Description |
|----------|-------------|
| `samnet` | Full SAMNet (the proposed method) |
| `sgmp_G` | Legacy full-model implementation used by the archived robustness runs; retain the original mode for reproduction |
| `baseline` | Expression encoder + classifier only (expression-only baseline) |
| `gat` | GAT baseline |
| `graphsage` | GraphSAGE baseline |
| `monet` | MoNet baseline |
| `gatv2` | GATv2 baseline |

Module-level ablation inside SGMP is selected via `SGMP_MODE`:

| SGMP_MODE | Description |
|-----------|-------------|
| `full` | Full SGMP (dual attention + geometric gate + residual) |
| `no_spatial_attention` | Remove the spatial attention branch |
| `no_geo_gate` | Remove only the geometric gate term; retain the expression-dependent term |
| `no_residual` | Remove the residual connection |

Geometric-feature ablation (noisy / shuffled / zeroed edge geometry) is controlled by the `ABLATED_GEOMETRY` switch.

### 3. K-neighbour Ablation (spatial KNN size)

The number of nearest neighbours `K_NEIGHBOR` in the spatial KNN graph is swept while the
5-fold spatial-block split stays **fixed** (8x8 grid, SEED=42, offset=(0,0)), so the fold-level
metrics are paired across K values. Two datasets are included: Skin (K=4/8/12/16/24) and
Breast_Rep1 (K=4/8/12/16).

```bash
python samnet/ablations/run_k_ablation.py --datasets Skin --ks 4 8 12 16 24 --dry-run
python samnet/ablations/run_k_ablation.py --datasets Breast_Rep1 --ks 4 8 12 16 --dry-run
# Remove --dry-run to fit missing jobs in the reported scope.
python samnet/ablations/summarize_k_ablation.py         # rebuild results/k_ablation/summary_k_ablation.csv
```

The batch runner overrides `K_NEIGHBOR`, dataset paths and the output directory through optional
`SCST_*` environment variables (see `samnet/config.py`); with no variables set, `config.py` keeps
its defaults and a plain single run is unchanged. Runtime checkpoints are written to the
git-ignored `samnet/results/`; only the small per-fold CSVs are archived under `results/k_ablation/`.

### 4. Grid-origin sensitivity

```bash
python samnet/robustness/run_robustness.py                 # main config + 1/4 and 1/2 grid offsets
python samnet/robustness/run_robustness.py --extra-seeds   # optional extension, not reported Table S10
python samnet/robustness/analyze_robustness.py             # summary + pooled exact Wilcoxon test
                                                          # one dataset per run (edit the `ds` variable,
                                                          # default Breast_Rep1); pooled CSVs for all
                                                          # 9 datasets are provided in results/robustness/
```

### 5. Statistical Significance Testing

```bash
# Bootstrap CI / paired McNemar / Wilcoxon / Bonferroni-FDR on the 5-fold predictions
python samnet/statistic/run_5fold_stat.py
```

### 6. Boundary Error Analysis

A **neighbourhood heterogeneity score** based on KNN label mixing separates homogeneous interior cells from boundary cells of varying strength, and the **boundary error correction rate** quantifies how well the model fixes misclassified cells at tissue interfaces:

```bash
python boundary/gen_fold_boundary.py       # detect tissue boundaries using the K-fold split
python boundary/inference_boundary.py      # inference in boundary regions
python boundary/run_5fold_boundary_analysis.py
```

### 7. Per-class F1 Analysis (SAMNet vs scDeepSort)

```bash
python analysis/scDeepSort_outperformance_analysis.py       # 5-fold per-class F1 and Spearman correlation
python analysis/scDeepSort_outperformance_analysis_plot.py   # plots (results saved to Per_F1_analysis/)
```

> Note: scDeepSort is an external non-spatial baseline; its output directory is expected at `./external/scDeepSort/`. Clone its official repository there.

## Key Configuration (samnet/config.py)

- The split scheme is fixed to **5-fold spatial-block CV** (`graph.spatial_block_kfold_masks`): `SPLIT_GRID_N = 8` sets the grid granularity; one group of blocks serves as test each round, and the remaining blocks are split 8:1 into train/val
- `K_NEIGHBOR = 8`: number of nearest neighbours in the spatial KNN graph (swept by the K-neighbour ablation)
- `SCST_*` environment variables: optional overrides used only by the batch runners; all defaults are unchanged when they are unset
- `TRAIN_RATIO / VAL_RATIO / TEST_RATIO`: in-fold train/val split ratios
- `BOOTSTRAP_N / ALPHA / CORRECTION_METHOD`: statistical parameters (1000 resamples, α=0.05, Bonferroni/FDR)
- `SEED = 42`: global random seed (block shuffling seed + fold-specific seeds) for reproducibility

## Data availability

The nine spatial transcriptomic datasets analysed in this study (eight 10x Genomics Xenium sections and MERFISH sample GSM9049384) are available from their original providers. Download the raw expression matrices and original cell metadata from the sources listed in [DATA_SOURCES.md](DATA_SOURCES.md) and follow the layout in [data/README.md](data/README.md). The repository supplies processed annotation tables. The MERFISH annotation table also includes centroid coordinates and other cell-level metadata.

The release includes core SAMNet and expression-only baseline fold metrics, graph baseline comparison results, and source data for the boundary, sensitivity and GPU profiling analyses. See the [paper results index](results/README.md) for the corresponding tables and figures. Run `python scripts/verify_release.py` for local read-only checks.

See [REPRODUCE.md](REPRODUCE.md) for the checks that run on the repository files and the historical inputs needed for a full benchmark rerun. The historical split anchors, model checkpoints and complete external baseline predictions require a separate archive.

## Citation

If you use SAMNet in your research, please cite:

```bibtex
@article{samnet2026,
  title  = {SAMNet: spatial geometry-aware message passing for cell type annotation in single-cell spatial transcriptomics},
  year   = {2026},
  url    = {https://github.com/PathYardHive/SAMNet}
}
```

## License

The SAMNet software is released under the [MIT License](LICENSE). See [DATA_SOURCES.md](DATA_SOURCES.md) for third-party data attribution and applicable source terms.
