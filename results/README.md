# Saved paper results

These source files support checking the paper's reported numbers. Some historical exports use distinct prediction versions, as noted below. `python scripts/verify_release.py` checks the saved fold metrics and the MoNet and GATv2 summary without modifying the results.

| Path | Scope and use |
| --- | --- |
| `robustness/<dataset>/main/` | Canonical current SAMNet (`sgmp_G`) and expression-only Baseline core fold metrics for all nine datasets. |
| `robustness/<dataset>/{main,off25,off50}/` | Table S10: seed 42, three grid origins, two models, five folds each; 135 paired fold differences across nine sections. The 15 repeats per section overlap and are descriptive. |
| `stat_5fold_out/<dataset>/5fold_summary_mean_std.csv` | Historical comparison summaries, including GAT, GraphSAGE and scDeepSort. Some means differ from current Table 1 core values. |
| `monet_gatv2_summary.csv`, `monet_gatv2_fold_metrics.csv` | MoNet and GATv2 (Table 1). Per-section averages and 90 fold-level scores with their paired SAMNet scores. |
| `boundary_analysis/<dataset>/` | Historical boundary summaries for seven Xenium sections. The correction CSVs contain original errors and corrected cases. The bidirectional analysis in Table S14 of the supplement also requires counts of newly introduced errors on the pooled held-out folds. |
| `k_ablation/` | Table S11: Skin K=4/8/12/16/24 and Breast_Rep1 K=4/8/12/16; nine configurations, 45 folds. Full model only, without a newly fitted Baseline at each K. |
| `gpu_cost/time_memory.xlsx` | Figure S11 profiling source: Skin and Breast Rep1, K=8, fixed 100 epochs, seeds 42–46, no early stopping. Timing-only runs are separate from accuracy runs. |

Code identifiers follow `DATASET_TAG`. The display-name mappings and dataset provenance for Table S13 are in [DATA_SOURCES.md](../DATA_SOURCES.md). All nine sections enter the overall benchmark equally; component ablations and historical boundary summaries cover seven Xenium sections. `K` is neighbourhood size, while `grid_n=8` specifies the nominal grid intervals. Occupied block counts need not equal 64 because the original floor/index encoding is unclipped.

Five-pair two-sided exact Wilcoxon tests have a minimum p-value of 0.0625. Cell bootstrap intervals and McNemar tests are conditional summaries, not independent-donor evidence. Complete reproduction also needs version-aligned raw inputs, split anchors and checkpoints/predictions; fixed seeds alone do not guarantee identical historical exports. See [REPRODUCE.md](../REPRODUCE.md).
