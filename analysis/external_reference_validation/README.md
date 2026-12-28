# External RNA reference validation

The nine sections use the main-grid predictions and fixed RNA references, vocabulary mappings and accepted-cell cohorts. An external boundary requires a valid central label and at least five valid neighbours in other compartments among the eight nearest cells. The complete-neighbour version provides a sensitivity analysis.

SAMNet increased overall agreement in five sections and boundary agreement in three. Each positive boundary interval includes zero. Agreement is conditional on the reference and accepted cells.

For the same 76,198 Breast Sample2 cells and six lineages, the Macro F1 differences were +0.39 points against the independent RNA transfer and −0.24 against the published same-section labels. The paired contrast was +0.63 points with a conditional 95% interval of +0.42 to +0.84.

Run `python analysis/external_reference_validation/score_external_references.py` for the nine-section comparison, matched-cell analysis and boundary sensitivity. The intervals use 2,000 paired spatial-block resamples. See [DATA_SOURCES.md](../../DATA_SOURCES.md) for input versions.

The Sample2 analysis uses the mapped lineages in [Breast_Sample2_published_scored_cells.csv.gz](../external_reference_inputs/other8/Breast_Sample2_published_scored_cells.csv.gz) and the [label mapping](../external_reference_inputs/other8/Sample2_published_ontology.json). The evaluation script checks the cell roster and recomputes the boundary masks from these lineages. For an independent check of the mapping, obtain the [10x Genomics workbook](https://zenodo.org/records/10076046) and export the Xenium Fig 6 unsupervised sheet as a local CSV with `Barcode` and `Cluster` columns. Supply its path using `--published-labels`. The script compares the mapped labels for all 116,763 target cells and records the source file hash. Keep the full source table outside Git. See [licensing and attribution](../../DATA_LICENSES.md).
