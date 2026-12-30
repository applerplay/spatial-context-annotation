# Data

No new primary data were generated. All cohorts are public:

| Cohort | Source | Expected location (default paths in the scripts) |
|---|---|---|
| Whole-body mouse atlas (Array-seq; 4 sections from 4 mice) | GEO GSE248904, file `GSE248904_All_Samples.h5ad.gz` (decompress) | `/mnt/e/whole_body/data/GSE248904_All_Samples.h5ad` |
| Human DLPFC (12 sections, 3 donors) | spatialLIBD (Maynard et al. 2021): per-section `filtered_feature_bc_matrix.h5`, `metadata.tsv` (layer annotations, `layer_guess_reordered`), `spatial/tissue_positions_list.csv` and the full-resolution H&E image `spatial/full_image.tif` | `/mnt/e/spatial_diff/dataset/DLPFC/<section>/` |
| Mouse spinal cord ST (Maniatis et al. 2019) | https://als-st.nygenome.org (`count_matrices/`, `annotations/`, `metadata/mouse_sample_names_sra.tsv`) | `/mnt/e/spatial_diff/dataset/als_st_mouse/` (or `ALS_DIR`) |
| Breast cancer Visium (Wu et al. 2021) | Zenodo 10.5281/zenodo.4739739 (`30_breast_download.py` downloads it) | `/mnt/e/spatial_diff/dataset/Wu2021_BreastCancer/` (pass it as `WU_DIR` to `31` and `38`) |
| Myocardial infarction Visium (Kuppe et al. 2022) | Zenodo 10.5281/zenodo.6578047 (`Visium_*.h5ad`) | `/mnt/e/spatial_diff/dataset/kuppe_heart/` |
| Healthy kidney (HEST-1k; NCBI568, 599, 709–714) | HEST-1k (Jaume et al. 2024), Hugging Face dataset `MahmoodLab/hest`, revision `7e8d5a0b0aace41d8c8ec0f6ecea80e4ad2a61ec` (`hf_hub_download(..., revision=...)` reproduces the files) | `/mnt/e/spatial_diff/dataset/HEST_kidney/` |
| Mouse hypothalamus MERFISH (Moffitt et al. 2018) | Dryad 10.5061/dryad.8t8s248, `Moffitt_and_Bambah-Mukku_et_al_merfish_all_cells.csv` | `/mnt/e/spatial_diff/dataset/MERFISH/` (`MERFISH_DIR`) |
| Human middle temporal gyrus MERFISH (SEA-AD; Gabitto et al. 2024) | Registry of Open Data on AWS, bucket `sea-ad-spatial-transcriptomics`, `middle-temporal-gyrus/all_donors-h5ad/SEAAD_MTG_MERFISH.2024-12-11.h5ad` (`two_annotations/code/download_seaad.py` downloads it) | `/mnt/e/spatial_diff/dataset/seaad_merfish/` |

Model weights (download separately; not redistributed):
- UNI2-h: Hugging Face `MahmoodLab/UNI2-h` (gated; accept the model terms). `12_dlpfc_features.py` downloads `pytorch_model.bin` into `UNI_DIR` (default `/mnt/e/whole_body/data/uni_weights/UNI2-h`); `uni_extract.py` (used by `14` and `31`) takes a local copy via `UNI_CKPT`.
- Novae: Hugging Face `MICS-Lab/novae-brain-0`.
- Nicheformer: checkpoint from the authors' repository (theislab/nicheformer, Mendeley Data); set `NF_CKPT`. The file used, `nicheformer.ckpt` (572,217,913 bytes), has SHA-256 `67fa5f65b1a17431182d6714fcc4b5d6af86a37b8ac49ea2fb80d95cc46df2d1`.

Checksums of the external files that were used (Nicheformer checkpoint; HEST-1k kidney sections NCBI568, NCBI599 and NCBI709–NCBI714, `st/*.h5ad` and `wsis/*.tif`, downloaded 16 June 2026 from the revision above, as recorded by `huggingface_hub` in the download cache) are listed in `results/106_external_input_checksums.csv`; NCBI599 and NCBI714 are byte-identical copies.

Intermediate files that the scripts create under `/mnt/e/whole_body/outputs/` (for example `06_splits.npz`, `preds/`, `kidney_uni/`, embeddings) are not included because of their size. Every result file used in the manuscript is included in `results/`.
