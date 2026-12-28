# Supervised GraphST and STAGATE comparisons

The 35 tables in `predictions/` cover five folds in each of the seven primary sections. Each table contains `row_id`, `cell_id`, `y_true`, `GraphST` and `STAGATE`. The scoring script checks row indices, cell IDs and reference labels against the main benchmark. The 70 model-fold scores and 14 five-fold summaries are in `fold_metrics.csv` and `summary.csv`. The comparisons in `paired_folds.csv` and `paired_summary.csv` use SAMNet predictions from `../predictions/`.

Table S9 reports a secondary comparison. The supervised adaptation scripts and class-weight settings for [GraphST](https://github.com/JinmiaoChenLab/GraphST) and [STAGATE](https://github.com/zhanglabtools/STAGATE) are unavailable, which limits comparisons with SAMNet. The upstream projects use AGPL-3.0 and MIT licences, respectively.
