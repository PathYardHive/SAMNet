# SGMP ablations

Each ablation uses the same training cells, class weights and initial model state as full SAMNet. Edge_shuffle preserves the graph and permutes complete displacement and distance triples with a separate generator seeded at 42. One permutation is shared by all five folds of a section. Differences use unrounded five-fold means. See the [fold-level sources](../ablation/).
