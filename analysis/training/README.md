# Training the benchmark models

The CPU scripts use the cell roster and partitions in `results`. Obtain provider matrices using the layout in [data/README.md](../../data/README.md). The profiles in `fit_settings.csv` record batch size, thread count and receiver-projection options. The random states in `historical_rng/` initialise each SAMNet fold and its paired ablations.

Each training fold uses only its own labels for weighting. For one-layer SGMP, each receiver batch includes every incoming edge of its destinations. Gradients are accumulated before one AdamW update per epoch. Floating-point accumulation can vary with CPU and thread setting. `samnet/main.py` is the general full-graph entry point. The drivers here implement the manuscript runs.

The comparison and sensitivity drivers save progress every five epochs. Use a fresh `output/training/` tree to start a new run. The drivers recognise `summary.json` as a completed fold.
