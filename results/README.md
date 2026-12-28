# Benchmark results and source data

| Location | Contents |
| --- | --- |
| `predictions/` | 45 main-grid tables with predictions from seven models, reference codes, cell identifiers and row indices |
| `splits/`, `shifted_splits/` | 45 main-grid and 90 translated-grid spatial partitions |
| `training_inventory.csv`, `fit_records/` | 635 training records with per-fold weights, validation curves, test scores and checkpoint digests |
| `benchmark/` | Table 1, Table 2, paired metrics, Tables S6–S8 and class-specific boundary contributions |
| `ablation/`, `component_ablation/` | Four ablations and the full model for Table S1 and Figure 7 |
| `grid/`, `k/` | Grid-origin and neighbourhood-size results for Tables S10, S11 and S20 |
| `annotation_sensitivity/` | Table S12, including subset definitions and fold scores |
| `adapted_spatial_baselines/` | Supervised GraphST and STAGATE comparisons for Table S9 |
| `displayed_tables/` | 34 table panels, including a text transcription of Table S2 |
| `figures/` | 19 figures in PNG and PDF formats |
| `robustness/`, `k_ablation/` | Fold metrics for the grid and neighbourhood analyses |
| `monet_gatv2_fold_metrics.csv`, `monet_gatv2_summary.csv` | MoNet and GATv2 scores by fold and dataset |
| [GPU measurements](gpu_cost/time_memory.xlsx) | Separate workload measurements for Figure S11 |

Fit paths use stage, configuration, dataset, model and fold. The main prediction tables join core and comparator predictions into columns. The inventory records the digest of each individual training prediction export. The checker validates the joined columns against held-out identifiers and scores. Other fits have separate prediction files.

For Tables S14 and S19 see [boundary analysis](../analysis/boundary_events/README.md). Tables S15, S17 and S18 use [external references](../analysis/external_reference_validation/README.md). Table S21 uses [class abundance](../analysis/abundance_headroom/README.md). Tables S16 and S22 use the [Rep1 to Sample2 transfer](../analysis/breast_cross_section_transfer/README.md) and [B1 section 2 to B4 transfer](../analysis/breast_independent_donors/README.md).

See the [reproduction guide](../REPRODUCE.md) for the analysis commands.
