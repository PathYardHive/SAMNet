# Breast B1-section-2 to B4 transfer

This experiment evaluates SAMNet and the expression-only Baseline on an independent pair of FFPE breast cancer donors from the Bilous et al. Xenium cohort. The source is B1 section 2, GSM9509173. The target is B4, GSM9509165. Both RNA matrices and coordinate files are from the [GSE311609 GEO series](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE311609). The GEO supplement lists the two sections together in the H&E and multiplex IHC files. This experiment evaluates transfer between donors within that cohort.

## Inputs and reference labels

| Role | Cells with matching coordinates and matrix barcodes | Accepted RNA-reference cells | 5-of-8 reference-defined boundary cells |
|---|---:|---:|---:|
| B1 section 2, training and source validation | 141,616 | 111,824 | 10,680 |
| B4, direct inference and scoring | 38,578 | 31,478 | 4,963 |

The two slices share all 280 expressed Ensembl-coded panel genes. The shared set equals the 280-gene input set for the Rep1-to-Sample2 transfer. The external reference validation label transfer uses 275 genes that also occur in its frozen six-donor GSE176078 reference. Counts, coordinates, gene-set comparisons, thresholds and SHA-256 checksums are documented in the [input audit](results/input_audit.json) and [gene alignment](results/gene_alignment.csv).

Both sections use the GSE176078 donor profiles to assign RNA-reference labels. It ranks each query cell’s expression against panel-normalised donor-by-lineage RNA profiles. A label requires a Spearman score of at least 0.20, a margin of at least 0.05 and ten detected shared genes. The strict centre sensitivity uses 0.30 and 0.10. Reference label assignment uses expression alone. The evaluation measures agreement with RNA-derived lineages.

A boundary requires a valid central label and at least five valid neighbours in a different compartment among the cell’s eight nearest segmented neighbours. The reference compartments are epithelial, immune and stromal. For the complete-neighbour sensitivity, all eight neighbour labels must be valid. The six-lineage evaluation is primary. Before viewing target predictions, a five-lineage sensitivity analysis was specified because B4 has only ten accepted B-lineage cells and only three on the primary boundary. Predictions outside the evaluation vocabulary count as disagreements in that sensitivity analysis.

## Model fitting and paired inference

Both models use the cross-section transfer implementations and the same B1 spatial training and validation partition. The split uses seed 42 and 15% of occupied source grid blocks for validation. The expression standardisation and loss weights use the source training cells. Each checkpoint is selected by B1 validation Macro-F1. The models infer all B4 cells from the frozen checkpoints, using an unlabelled B4 graph for SAMNet. The scoring program joins the target labels only after writing the frozen predictions.

The paired endpoints are accuracy, Macro-F1 and Weighted F1. Differences are SAMNet minus Baseline in percentage points. The primary endpoint is the boundary Macro-F1 difference. Overall and non-boundary outcomes are also reported. The boundary-minus-non-boundary contrast uses the same 2,000 resamples of occupied spatial blocks for both strata, so its interval accounts for the pairing within the B4 section. These intervals describe uncertainty conditional on the scored slices and frozen model predictions.

## Results

| Six-lineage B4 cohort | Cells | Δ accuracy (pp) | Δ Macro-F1 (pp), 95% interval | Δ Weighted F1 (pp) |
|---|---:|---:|---:|---:|
| Overall | 31,478 | +0.29 | +0.44 [−2.04, +2.99] | +0.29 |
| Non-boundary | 26,515 | +0.24 | +1.11 [−2.82, +5.17] | +0.23 |
| Boundary | 4,963 | +0.56 | −0.99 [−2.36, +1.05] | +0.57 |

At the boundary, SAMNet corrected 42 Baseline disagreements and introduced 14. The paired accuracy change was +0.56 points [ +0.27, +0.95 ], and the boundary-minus-non-boundary accuracy contrast was +0.33 points [ +0.10, +0.62 ]. The six-lineage Macro-F1 contrast was −2.10 points [−6.56, +3.25].

Among the three reference-labelled B-lineage boundary cells, each model identified two. The Baseline and SAMNet had one and two false-positive B-lineage calls, respectively. This lowered B-lineage F1 from 66.67% to 57.14%. Excluding this lineage in the specified sensitivity gave a boundary Macro-F1 difference of +0.72 points [+0.15, +1.31] and a boundary-minus-non-boundary contrast of +0.20 points [−0.42, +0.78]. The five-lineage complete-neighbour sensitivity gave +0.21 points [−0.84, +1.59] on 1,902 boundary cells.

For Rep1 to Sample2, the boundary Macro F1 difference is +0.73 percentage points [+0.09, +1.36] across seven shared lineages and 22,774 cells using the section annotations (Table S16). Scoring the same predictions against GSE176078 labels across six shared lineages and 4,399 boundary cells yields −0.14 points [−0.77, +0.43] (Table S22).

See the [B4 paired results](results/B4_paired_metrics.csv), [B4 lineage results](results/B4_per_lineage_metrics.csv), [boundary-minus-non-boundary contrasts](results/B4_boundary_contrast.csv) and [Sample2 comparator](results/sample2_external_reference_comparator.csv).

## Reproduction

Download the count matrix and compressed cell-metadata parquet from the GEO supplemental directories for [B1 section 2](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9509nnn/GSM9509173/suppl/) and [B4](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9509nnn/GSM9509165/suppl/). Store them in one directory as 'B1_2_cell_feature_matrix.h5', 'B1_2_cells.parquet.gz', 'B4_cell_feature_matrix.h5' and 'B4_cells.parquet.gz'. From the repository root, run the following commands in the environment used for cross-section transfer.

```bash
python analysis/breast_independent_donors/prepare_inputs.py --raw /path/to/public_geo_files
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
  python analysis/breast_independent_donors/run_replication.py --raw /path/to/public_geo_files
python analysis/breast_independent_donors/compare_sample2.py
```

Generate the reference panel from GEO or place it in `local_reference_data/panel_refs/` as described in [DATA_SOURCES.md](../../DATA_SOURCES.md). The script `compare_sample2.py` scores fixed Rep1-to-Sample2 predictions using GSE176078 labels and the corresponding boundary mask. Rep1 training uses fine cell-type labels. The Sample2 boundary uses eight neighbours among the retained cells. B1 training uses transferred lineage labels. The B4 boundary uses eight neighbours among all segmented cells.

