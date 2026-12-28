# Neighbourhood sensitivity

Skin uses K = 4, 8, 12, 16 and 24. Breast Rep1 uses K = 4, 8, 12 and 16. Each setting has five independently fitted SAMNet folds, including K = 8. All settings share the main-grid assignments, verified by cell identifier and reference label. The expression-only Baseline is reused at each K in a section.

Table S11 reports means and sample standard deviations. Differences use SAMNet minus Baseline in percentage points. `results/k_paired_folds.csv` and `results/k_paired_summary.csv` contain the sources. Use `python analysis/neighborhood_sensitivity/summarize_results.py` to regenerate the tables. [REPRODUCE.md](../../REPRODUCE.md) provides training commands.
