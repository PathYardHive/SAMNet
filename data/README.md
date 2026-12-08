# Data preparation

Download the eight original Xenium releases and the one MERFISH sample identified in [DATA_SOURCES.md](../DATA_SOURCES.md). The manifest lists provider links, original analysis versions and retained cell counts. Table S14 provides the same lookup in the manuscript supplement. Obtain the raw expression matrices and original cell metadata files from the providers.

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

The supplied annotation CSVs have `cell_id` and `cell_type` columns. The MERFISH table also includes `x_centroid`, `y_centroid` and other cell-level metadata. Filenames containing `high_confidence` can still contain Mixed/Unassigned entries; apply the sensitivity filters specified in Methods. The main analysis measures agreement with these pseudolabels.

For Xenium, select `DATA_DIR`, `ANNOTATION_PATH` and `DATASET_TAG` in `samnet/config.py`. MERFISH also requires switching the loader in `samnet/main.py` and setting `TAR_PATH`, `SAMPLE_PATH` and `ANNO_FILE`; editing paths alone does not switch the default Xenium loader. Follow [REPRODUCE.md](../REPRODUCE.md) for source-version requirements. scDeepSort results in this study use random initialisation without HCL pretraining; cloning its upstream repository alone does not recreate the historical outputs.
