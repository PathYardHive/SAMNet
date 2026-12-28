# Data preparation

Download the eight original Xenium releases and the one MERFISH sample identified in [DATA_SOURCES.md](../DATA_SOURCES.md). The manifest lists provider links, original analysis versions and retained cell counts. Table S13 provides the same lookup in the manuscript supplement. Obtain the raw expression matrices and original cell metadata files from the providers.

```text
data/
├── annotations/   # supplied gzip CSVs, readable directly with pandas
├── Xenium_FFPE_Human_Breast_Cancer_Rep1/outs/
├── Xenium_V1_FFPE_Preview_Human_Breast_Cancer_Sample_2_outs/
├── Xenium_V1_humanLung_Cancer_FFPE/outs/
├── Xenium_V1_FFPE_Human_Brain_Alzheimers_With_Addon/outs/
├── Xenium_V1_FFPE_Human_Brain_Glioblastoma_With_Addon_outs/
├── Xenium_V1_hKidney_cancer_section_outs/
├── Xenium_V1_human_Pancreas_FFPE_outs/
├── Xenium_Prime_Human_Skin_FFPE_outs/
└── GSE299886_RAW.tar
```

Each Xenium input directory contains `cells.csv.gz` and `cell_feature_matrix.h5`. Preserve `experiment.xenium`, `gene_panel.json` and `analysis_summary.html` for provenance. Kidney is the original multi-tissue/cancer preview, not an HD release; Lung and Pancreas use the specified multimodal-segmentation releases. Breast Sample2 is the preview archive in GSM7780155. Do not replace releases with newer segmentation outputs.

MERFISH uses only `GSM9049384_Lung_Adenocarcinoma_TMA1_MERFISH_cellpose` in GSE299886. Keep the tar in `data/`; the loader reads the selected expression and cell-metadata files inside it. Other samples and the source study's other platform series are not substitutes.

The supplied annotation CSVs have `cell_id` and `cell_type` columns. The MERFISH annotation table also includes `annotation_confidence` for Table S12. The loader reads coordinates and transcript counts from the provider metadata inside the local GEO archive. Filenames containing `high_confidence` can still contain Mixed/Unassigned entries. The main analysis measures agreement with these pseudolabels. See [data terms and attribution](../DATA_LICENSES.md) for the scope of each source licence.

The configuration supports environment overrides `SCST_DATA_DIR`, `SCST_ANNO`, `SCST_TAG`, `SCST_TAR_PATH`, `SCST_SAMPLE_PREFIX`, and `SCST_MERFISH_ANNO`. Set `SCST_TAG=MERFISH_Lung` to select the MERFISH loader. The released inference and reference-analysis utilities accept `--data-root`. See [REPRODUCE.md](../REPRODUCE.md).
