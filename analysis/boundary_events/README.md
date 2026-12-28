# Boundary error analysis

The seven primary cohorts contain 717,491 held-out cells, including 155,945 boundary cells. Each cell contributes once. The analysis checks reference-compartment mappings, raw centroid neighbourhoods and stored section-specific thresholds.

SAMNet corrected 6,487 Baseline errors and introduced 3,379 errors at boundaries. Net corrections totalled 3,108. Rates use Baseline errors as the denominator. Accuracy differences use all scored cells. The class-contribution table reports signed net counts relative to the net total for each section.

Four tumour-bearing sections provide eight focal contrasts. Paired spatial-block resampling uses 5,000 replicates and seed 20261214. `focus_interface_contrasts.csv` includes Bonferroni-adjusted intervals and sensitivity to tied dominant compartments. `tableS19_standardisation.json` gives the common-support standardisation and pointwise intervals.

Run `python analysis/boundary_events/analyze_boundary_events.py` and `python analysis/boundary_events/standardise_interfaces.py` from the repository root.
