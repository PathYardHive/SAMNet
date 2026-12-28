# Local verification of the SAMNet benchmark

The checks cover 635 distinct weighted fits, all 135 fixed spatial partitions and the nine independently fitted K settings. They validate class counts against training indices, weights, test cell identifiers, reference codes, scores and selected validation epochs. All 90 core checkpoints are checked when the archive is present.

Table 1 reports 63 five-fold summaries for seven models across nine datasets. The 315 model-fold records in `results/benchmark/fold_metrics.csv` include 45 unweighted scDeepSort fits. Across the nine datasets, 876,174 distinct cells are held out once each. The seven primary sections contain 717,491 of these cells, including 155,945 boundary cells. Table 2 reports 28 summaries for four heterogeneity strata in each of the seven primary sections. The 280 records in `results/benchmark/table2_strata.csv` cover both models across five folds.

The masked-label test holds the training labels fixed and varies the held-out label frequencies. Both synthetic cases yield identical class weights, loss and training gradients. The selected true-class logit gradient is −0.250000 in both cases. Gradients for held-out cells are zero.

Local checks included the synthetic demo, SGMP receiver-batch equivalence, the first two epochs for both core models on Alzheimer's brain fold 0 and inference on its 8,806 test cells. Inference matched every saved prediction for both models in that fold. The analysis scripts regenerated the comparison, boundary, neighbourhood, abundance, external-reference and spatial-context summaries.

The paired tests describe agreement with the supplied reference labels. Spatial autocorrelation and overlapping grid repeats limit the interpretation of nominal p-values. Table S9 reports a secondary comparison based on 70 model-fold scores for GraphST and STAGATE. The supervised training scripts and class-weight settings for these adaptations are unavailable, which limits comparability. The RNA references share expression information with the target assay.

The donor transfers, annotation inputs and GPU profiling data are separate from the within-section weight experiment. Full regeneration from raw provider files requires the inputs and reference panels described in [DATA_SOURCES.md](DATA_SOURCES.md).
