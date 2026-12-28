# Licensing and attribution

## Software

The SAMNet authors license their software under the [MIT licence](LICENSE). The adapted [scDeepSort component](third_party/scdeepsort/README.md) has its own [GPL-3.0 licence](third_party/scdeepsort/LICENSE), dated modification notice and [source provenance](third_party/scdeepsort/source_provenance.json). Its runner launches a separate training process.

The [GraphST](https://github.com/JinmiaoChenLab/GraphST) and [STAGATE](https://github.com/zhanglabtools/STAGATE) projects use AGPL-3.0 and MIT, respectively. The [supplementary comparison](results/adapted_spatial_baselines/README.md) contains prediction tables and scoring code. The upstream software is obtained separately. The software licences apply to their respective code. For data and derived results, follow the source terms below.

## Source terms and attribution

The following records were checked on 27 December 2026. [DATA_SOURCES.md](DATA_SOURCES.md) lists the exact sample identifiers, analysis software, study citations and cell counts.

### Xenium datasets with an explicit CC BY 4.0 licence

10x Genomics identifies the six sections below as [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The licence permits sharing and adaptation with appropriate credit, a licence link and an indication of changes. Retain the attribution to 10x Genomics and the relevant dataset link when redistributing the derived materials.

| Source credited to 10x Genomics | Sections used |
| --- | --- |
| [Preview Data: FFPE Human Lung Cancer with Xenium Multimodal Cell Segmentation](https://www.10xgenomics.com/datasets/preview-data-ffpe-human-lung-cancer-with-xenium-multimodal-cell-segmentation-1-standard) | Lung |
| [Xenium Human Brain Preview Data](https://www.10xgenomics.com/datasets/xenium-human-brain-preview-data-1-standard) | Alzheimer's brain and glioblastoma brain, both with the add-on panel |
| [Human Kidney Preview Data (Xenium Human Multi-Tissue and Cancer Panel)](https://www.10xgenomics.com/datasets/human-kidney-preview-data-xenium-human-multi-tissue-and-cancer-panel-1-standard) | Kidney cancer |
| [FFPE Human Pancreas with Xenium Multimodal Cell Segmentation](https://www.10xgenomics.com/datasets/ffpe-human-pancreas-with-xenium-multimodal-cell-segmentation-1-standard) | Pancreas |
| [Preview Data: FFPE Human Skin Primary Dermal Melanoma with 5K Human Pan Tissue and Pathways Panel](https://www.10xgenomics.com/datasets/xenium-prime-ffpe-human-skin) | Skin |

SAMNet matched cell identifiers, selected annotated cells, assigned study-specific cell types, constructed spatial partitions and neighbourhoods, and calculated model predictions, boundary strata and aggregate scores. The resulting labels and analyses are study interpretations.

### Breast reference annotations

Credit 10x Genomics, [XeniumPreprintBreastCancerData](https://zenodo.org/records/10076046), and [Janesick et al.](https://doi.org/10.1038/s41467-023-43458-x). The [NLM Dataset Catalog entry](https://datasetcatalog.nlm.nih.gov/dataset?q=0002046631) lists CC BY 4.0 for that named dataset. The Zenodo record lists `Cell_Barcode_Type_Matrices.xlsx`. The study uses the Rep1 supervised and Sample2 unsupervised annotations as references. SAMNet matched barcodes, grouped labels into lineages, screened eligibility and calculated boundary status. The package provides the resulting evaluation fields. The full workbook and full Sample2 barcode-to-cluster export are obtained separately.

The catalogue entry concerns the named Zenodo dataset. The two Xenium preview sections used for the main comparison have separate GEO records, listed below. The Sample2 annotation is from the same tissue section and may share information with the primary reference.

### Public GEO records

[NCBI's GEO disclaimer](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html) places no NCBI restriction on use or distribution of GEO data. Submitters may retain rights or impose conditions. Public access alone does not establish a Creative Commons licence. The following series were identified as public in GEO. The review did not establish a separate blanket redistribution licence from each submitter. Follow any applicable source-specific terms and cite the original records.

| Public source | Use in this study |
| --- | --- |
| [GSE243168](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243168), [GSM7780153](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7780153) and [GSM7780155](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7780155), Janesick et al. | Breast Rep1 and Sample2 spatial sections, main evaluation and cross-donor transfer |
| [GSE299886](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE299886), [GSM9049384](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9049384), [Ozirmak Lermi et al.](https://doi.org/10.1038/s41467-025-63414-1) | MERFISH lung adenocarcinoma, cell-type annotation and confidence sensitivity |
| [GSE311609](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE311609), GSM9509173 and GSM9509165, Bilous et al. | Independent breast transfer from B1 section 2 to B4 |
| [GSE176078](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078), Wu et al. | Six-donor breast RNA reference |
| [GSE131907](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE131907), Kim et al. | RNA reference for Xenium and MERFISH lung |
| [GSE67835](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE67835), Darmanis et al. | Adult brain RNA reference |
| [GSE159115](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE159115) | Non-malignant kidney reference subset |
| [GSE84133](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133), Baron et al. | Human pancreas RNA reference |
| [GSE72056](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72056), Tirosh et al. | Melanoma RNA reference for the skin sensitivity analysis |

## Files supplied for reproducibility

- `data/annotations/` contains study annotations. The MERFISH annotation file retains the cell identifier, assigned type and confidence class used in the analyses. Raw expression matrices, provider metadata archives and per-reference-cell expression panels are obtained locally from the sources above.
- `results/` and `analysis/` contain study-generated predictions, spatial indices, training records, matched reference lineages, confidence scores and summaries. Some evaluation tables retain cell identifiers and coordinates to verify alignment, reconstruct neighbourhoods and resample spatial blocks. Reference labels and scores are research outputs and do not establish clinical ground truth.
- [External reference preparation](analysis/external_reference_inputs/) uses local source matrices and builds donor-by-lineage profiles. Keep those matrices and reference panels under the ignored `local_reference_data/` directory. Consult the source terms before redistribution.
- The optional [release assets](RELEASE_ASSETS.md) contain trained model parameters and fitted diagnostics. Retain the corresponding data attribution when sharing them.
