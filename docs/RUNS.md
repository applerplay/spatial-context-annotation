# Runs behind the results

Run from `analysis/`. The default paths point to the authors' machine (`/mnt/e/whole_body/outputs` for outputs, `/mnt/e/spatial_diff/dataset` for raw data); see `docs/DATA.md`. Environments are described in `environment/README.md`. Unless stated, a script is run once with its defaults in `spatial_diff`.

| Script | Environment | Runs (environment variables) | Main outputs |
|---|---|---|---|
| `01_wb_working_set.py` | spatial_diff | default | `06_splits.npz`, `hvg_genes.txt` |
| `02_wb_expression_cache.py` | spatial_diff | default | `cache_work_hvg.npz` |
| `03_wb_models.py` | spatial_diff | default (resumes from `12_results.csv`) | `12_results.csv`, `preds/` |
| `04_wb_liver_zonation.py` | spatial_diff | default | `10_liver_zonation.csv` |
| `05_wb_purity_subsampled.py` | spatial_diff | default | `82_wholebody_*.csv` |
| `06_wb_purity_fullsection.py` | spatial_diff | default (`CAND=all`) | `94_wb_purity_*` |
| `07_wb_purity_bins.py` | spatial_diff | default | `94b_wb_*.csv` |
| `08_wb_foldwise_hvg.py` | spatial_diff or spatial_diff_reconstruct (checked at start) | default | `95_wb_*.csv`, `preds_95/` |
| `09_heart_graph_controls.py` | spatial_diff | default | `67_kuppe_*.csv` |
| `10_heart_unified_control.py` | spatial_diff or spatial_diff_reconstruct (checked at start) | default | `96_heart_*.csv` |
| `11_heart_label_consistency.py` | spatial_diff | default | `68_heart_label_consistency.csv` |
| `12_dlpfc_features.py` | spatial_diff | default; optional check `SAMPLES=151507 VERIFY=1` | `dlpfc_uni/` |
| `13_dlpfc_graph_controls.py` | spatial_diff | default | `79_*.csv` |
| `14_dlpfc_multimodal_fusion.py` | spatial_diff | default | `80_*.csv` |
| `15_dlpfc_supervised_baselines.py` | spatial_diff | default | `42_baseline_supervised.csv` |
| `16_dlpfc_spagcn.py` | spagcn_env (SpaGCN 1.2.7) | default | `43_spagcn_baseline.csv` |
| `17_dlpfc_morphology_by_purity.py` | spatial_diff (GraphST 1.1.1) | default; GraphST results are printed to the log | `44_morph_diagnosis.csv`, log |
| `18_dlpfc_mechanism.py` … `22_dlpfc_multiscale_grid.py` | spatial_diff | default | `66b_*`, `69_*`, `72_*`, `73_*`, `74_*` |
| `23_dlpfc_label_transfer.py` | spatial_diff | default; STELLAR from `STELLAR_DIR` (github.com/snap-stanford/stellar, commit `13c81ad4`) | `76_*.csv` |
| `24_dlpfc_scanvi.py` | scvi_env | default | `76b_scanvi_persection.csv` |
| `25_dlpfc_significance.py`, `26_dlpfc_baseline_summary.py`, `27_dlpfc_donor_tables.py` | spatial_diff | default | `75_*`, `77_*`, `81_*` |
| `28_spinal_replication.py` | spatial_diff | main: default (`LABEL_SET=full COHORT=all K=8`); sensitivity: `LABEL_SET=coarse`; `COHORT=wt`; `K=4`; `K=15` | `85_sc_*_<tag>.csv` |
| `29_spinal_strict_within_section.py` | spatial_diff | default | `93_sc_*_full_all_k8.csv` |
| `30_breast_download.py` | spatial_diff | default (downloads to `/mnt/e/spatial_diff/dataset/Wu2021_BreastCancer`) | raw data |
| `31_breast_external.py` | spatial_diff | `WU_DIR=/mnt/e/spatial_diff/dataset/Wu2021_BreastCancer LABEL_MODE=mapB` (main) and `LABEL_MODE=raw` (the script defaults, `wu2021_breast` and `raw`, do not give the main result) | `78_breast_*_{mapB,raw}.csv` |
| `32_kidney_main.py`, `33_kidney_clean_rerun.py`, `34_kidney_with_outlier.py` | spatial_diff | default (see the kidney caveat in README) | `kidney_uni/`, `39_kidney_results.csv` |
| `35_context_vs_smoothing.py` | spatial_diff | default | `87_context_*.csv` |
| `36_gnn_architectures.py` | spatial_diff | spinal cord: default; DLPFC: `DATASET=dlpfc` | `89_gnn_*_{spinal_full_all_k8,dlpfc_k15}.csv` |
| `37_adjusted_homophily.py`, `38_label_informativeness.py` | spatial_diff | default (`38`: `WU_DIR` as for `31`) | `84_*`, `86_*` |
| `39_tissue_gain_label_stats.py` | spatial_diff or spatial_diff_reconstruct (checked at start) | default | `97_*.csv` |
| `40_merfish_graph_controls.py` | spatial_diff | `LABEL=class` (default) and `LABEL=neuron` | `90_merfish_*_{class,neuron}_k10.csv` |
| `41_merfish_nicheformer_embeddings.py` | nf_env | `NF_MAP=v2 NF_CKPT=<path to nicheformer.ckpt>` (one run writes both pooling variants); not `NF_SMOKE=1` | `91_fm_embeddings_NicheformerV2{,Tok}.npy`, `92_nf_gene_mapping_v2.csv` |
| `42_merfish_foundation_models.py` | fm_env | Novae: default and `TAG90=neuron_k10 FM_SAGE=0`; Nicheformer: `EMB_NAME=NicheformerV2 FM_SAGE=0`, `EMB_NAME=NicheformerV2Tok FM_SAGE=0`, each also with `TAG90=neuron_k10` | `91_fm_{summary,peranimal}_*.csv` |
| `45_spinal_edge_overlap.py` | any environment with numpy, pandas, scipy, scikit-learn | `ALS_DIR=<als_st_mouse>`; needs `29` and its `93_sc_diag_full_all_k8.csv` | `100_spinal_edge_overlap_*.csv`, log |
| `46_breast_label_audit.py` | any environment with pandas | `WU_DIR=<Wu2021_BreastCancer>` | `101_breast_label_audit.csv`, log |
| `47_dlpfc_rerun_current_common.py` | as the wrapped script (`23`, `25`, `26`: spatial_diff; `24`: scvi_env) | `python 47_dlpfc_rerun_current_common.py {76,76b,75,77}` in this order; second re-run of `75` with `RERUN_DIR=<outputs>/rerun_102b` | `rerun_102/`, `rerun_102b/` |
| `48_dlpfc_rerun_compare.py`, `49_dlpfc_rerun_variability.py` | any environment with pandas | default | `103_*`, `104_*` |
| `50_fig5_tissue_summary.py` | any environment with numpy and pandas | default | `105_fig5_tissue_summary.csv` |
| `51_external_input_checksums.py` | any Python 3 with pandas | `WB_ROOT`, `SD_DIR` | `106_external_input_checksums.csv` |
| `43_paper_statistics.py`, `44_data_checks.py` | any environment with numpy, pandas, scipy (`44`: h5py) | default | `98_*`, `99_*` |
| `52_figure_statistics.py` | any environment with numpy, pandas and scipy (h5py for Fig 1A) | `RES=<outputs> INTER=<outputs> H5AD=<GSE248904_All_Samples.h5ad>` for all items; without them, the items that need only `results/` | `107_figure_statistics.csv` |
