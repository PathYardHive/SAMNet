# scDeepSort supervised comparison

**Modification notice — 27 December 2026.** The SAMNet authors modified the [scDeepSort](https://github.com/ZJUFanLab/scDeepSort) comparison component. This directory is distributed under the [GNU General Public License, version 3](LICENSE). The complete source of the adapted component is included here. The [MIT licence](../../LICENSE) covers the separate SAMNet software.

The adaptation is based on commit `93da572bf00aded958da4eb7baf0c96942a3bb7e`, as recorded in [source_provenance.json](source_provenance.json). It adds fixed external train, validation and test partitions, random initialisation, validation-based model selection, fold-specific checkpoint paths and held-out prediction exports. The runner prepares the expression graph and launches the training script as a separate process. The comparison uses all 45 scDeepSort test prediction files, matched to the benchmark cells and folds.

When reusing this component, retain its licence and attribution. Cite the [scDeepSort paper](https://doi.org/10.1093/nar/gkab775) and the upstream project. For data sources and terms see [DATA_LICENSES.md](../../DATA_LICENSES.md).

From the repository root, using the tested environment:

```bash
python third_party/scdeepsort/run_folds.py --dataset Breast_Rep1 --fold 0 --prepare-only
python third_party/scdeepsort/run_folds.py --dataset Breast_Rep1 --fold 0 --gpu -1
```

The script uses positive standardised expression values as cell–gene edge weights, fixed section-wide label codes, the benchmark train/validation/test indices, random seed 10086, Adam (0.005, weight decay 0.0001), width 64, one graph layer, dropout 0.3, batch size 500, 100 epochs, validation Macro F1 and patience 50. The model is randomly initialized for every fold. No HCL weights or cell atlas are loaded. The expression CSVs store decimal values for edge construction. For Breast Rep1 and MERFISH Lung, reconstruction from provider inputs matched the edge structure and reproduced the weights to within 3e-6. Use `--source-csv-dir` with the expression and label CSVs to retain their decimal representation. For a full five-fold run omit `--fold`. The synthetic one-epoch test covers training, validation-based checkpoint selection and held-out prediction export.
