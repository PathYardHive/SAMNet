# Breast cross-donor transfer

## Results

On the reference-defined boundaries in Sample2, SAMNet improved Macro F1 by 0.73 percentage points across seven shared lineages. The paired spatial block bootstrap interval was +0.09 to +1.36 (95%). Overall lineage Macro F1 changed by −0.25 points (95% interval −0.77 to +0.43). Across ten shared fine cell types, boundary Macro F1 improved by 0.70 points (95% interval −0.05 to +1.46) and overall Macro F1 changed by −0.26 points.

| Label space | Stratum | Cells | Δ ACC (pp) | Δ Macro F1 (pp) | Δ Weighted F1 (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| Seven shared lineages | Overall | 116,423 | +0.36 | −0.25 | +0.19 |
| Seven shared lineages | Non-boundary | 93,649 | +0.23 | −0.51 | +0.10 |
| Seven shared lineages | Boundary | 22,774 | +0.92 | +0.73 | +0.58 |
| Ten shared cell types | Overall | 112,722 | −0.43 | −0.26 | −0.97 |
| Ten shared cell types | Non-boundary | 90,317 | −0.78 | −0.42 | −1.29 |
| Ten shared cell types | Boundary | 22,405 | +0.99 | +0.70 | +0.38 |

At lineage boundaries, SAMNet corrected 898 Baseline errors and introduced 688 new errors. The net reduction of 210 errors represents 3.40% of the Baseline boundary errors. At both label resolutions, net correction rates were higher at boundaries than in the interior. The overall Macro F1 point estimates decreased slightly.

## Data and labels

The source is Sample #1 Replicate 1 from Janesick et al. (GEO GSM7780153). The target is Sample #2 (GEO GSM7780155), from a different donor as documented in [Figure 6 of the original study](https://www.nature.com/articles/s41467-023-43458-x/figures/6). The count matrices, coordinates and repository labels were matched by cell ID within each section. [Rep1 GEO record](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7780153) · [Sample2 GEO record](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7780155)

Matching the 313 Rep1 genes and 288 Sample2 genes by Ensembl ID yielded 280 shared genes. All shared symbols agreed and all 280 genes were detected in both sections. Control probes and genes unique to one section were excluded. See `results/input_audit.json` for source SHA-256 digests and `results/gene_alignment.csv` for the gene mapping.

| Label space | Sample2 cells scored | Label rules |
| --- | ---: | --- |
| Shared lineages, primary analysis | 116,423 / 116,763 | B lineage, endothelial, epithelial, fibroblast, mast, myeloid and T/NK. Epithelial states, B and plasma cells, and T/NK/Treg cells are grouped within their respective lineages. Target dendritic cells are assigned to the myeloid lineage. The 340 adipocytes fall outside the shared lineages. |
| Shared cell types, sensitivity analysis | 112,722 / 116,763 | Ten identically named labels are retained. The 3,701 dendritic cells and 340 adipocytes fall outside this set. |

Both analyses use the same two 14-class Rep1 models. For lineage predictions, probabilities are summed over cell types in each lineage before selecting the most probable lineage. The source-only perivascular lineage remains a possible prediction. Predictions outside the shared label space count as errors for both analyses. The target reference is the annotation used for the main study.

## Training and scoring

- Both models use the same Rep1 spatial training and validation blocks with seed 42. Expression is transformed with `log1p`. Means, standard deviations and cross-entropy class weights are fitted on Rep1 training blocks. Coordinates are standardised and graphs constructed separately for each section. Rep1 validation blocks provide unlabelled neighbourhood information. Validation Macro F1 selects the checkpoint for each model.
- The repository implementations of SAMNet and the expression-only Baseline run for up to 100 epochs. On CPU, batches of receiving nodes retain all incoming one-hop edges. Gradients accumulate before one update per epoch. The batched and standard DGL forward passes were checked for numerical agreement using identical weights.
- Inference covers all 142,272 segmented Sample2 cells. Predictions are frozen by original cell ID before target annotations are read for scoring. Sample2 is excluded from weight estimation, fitting expression normalisation and checkpoint selection.
- The boundary analysis uses the eight nearest other cells by original coordinates among the 116,763 annotated Sample2 cells. The compartments are tumour, immune, stromal and adipose. A cell is on a boundary when at least five of eight neighbours belong to a different compartment. The four heterogeneity strata are interior, weak, moderate and strong. The moderate stratum contains H = 5/8 and therefore overlaps the binary boundary group.
- Differences are SAMNet minus Baseline. The paired bootstrap resamples the 8 × 8 Sample2 spatial blocks 2,000 times. The intervals describe variation within the target section. This transfer covers one direction and one independent target donor.

## Reproduction

Run the commands below from the repository root in WSL with the repository dependencies installed. Set `--data` to the directory containing both original Xenium outputs.


```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 python analysis/breast_cross_section_transfer/run_transfer.py \
  --data data --output output/rep1_sample2 --stage audit
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 python analysis/breast_cross_section_transfer/run_transfer.py \
  --data data --output output/rep1_sample2 --epochs 100 --patience 20
```

The [paired metrics](results/paired_metrics.csv) include both models, paired differences, intervals and error counts for each stratum. [Per-class metrics](results/per_class_metrics.csv) report individual cell types. The [frozen predictions](results/sample2_frozen_predictions.csv.gz) cover the entire section. The [scoring cohort](results/sample2_scoring_cells.csv.gz) includes the reference labels and boundary strata.
