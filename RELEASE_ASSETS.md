# Optional binary assets

The two optional archives are distributed separately as GitHub Release assets. The source tree includes their SHA-256 checksums in [RELEASE_ASSET_SHA256SUMS](RELEASE_ASSET_SHA256SUMS). To use the archives locally, download them to `release_assets/` without extracting them.

| Archive | Content |
| --- | --- |
| `core_checkpoints.zip` | 90 validation-selected main-grid SAMNet and Baseline checkpoints |
| `fitted_diagnostics.zip` | Per-cell confidence and gate activation plus non-self edge arrays for Breast Rep1, Breast Sample2 and Lung |

Use `python scripts/verify_release.py --require-assets` to verify both archives. The 545 additional fits have prediction and training records in the repository. Their checkpoints are retained in the separate experiment archive.
