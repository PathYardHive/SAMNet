# Abundance and boundary status

The seven primary sections contain 717,491 test cells. The main cut defines a rare type as less than 1% of retained cells in its section. Sensitivity analyses use 0.5% and 2% cuts and exclude ambiguous labels while holding abundance denominators and boundary masks fixed.

SAMNet made 3,108 fewer errors than the Baseline at boundaries and 9,210 fewer errors outside boundaries. These net reductions correspond to 1.99 and 1.64 fewer errors per 100 cells, respectively. The net reductions represent 20.80% and 26.03% of Baseline errors, respectively. The rare group has 91 Baseline errors and a net increase of 54 errors.

Use `python analysis/abundance_headroom/analyze.py` to regenerate counts.
