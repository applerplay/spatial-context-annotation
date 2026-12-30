# Scripts, result files and where they appear

The scripts in `analysis/` are numbered so that they can be run in that order: each script needs only outputs of scripts with smaller numbers. Scripts that do not depend on each other can also be run in any order. Result files are written to `OUT` (`/mnt/e/whole_body/outputs` by default), and the files used in the manuscript are copied to `results/`. "Fig" and "Table" refer to the manuscript; "S" items are Supporting Information. `docs/RUNS.md` lists the exact runs (environment variables and conda environment) behind the results.

**Original numbers.** In the authors' working directory the scripts had other numbers, and the result files still carry them as a prefix. For example, `13_dlpfc_graph_controls.py` writes `79_*.csv`. The column "Orig." gives that number. The same numbers appear in the script headers and log messages. `docs/MANIFEST.json` records the original file name of every script.

## Shared modules

| File | Role |
|---|---|
| `dlpfc_common.py` | Shared protocol, used for all cohorts despite its name. It covers DLPFC data loading, train-only preprocessing (HVG 2000 → scaling → PCA 100), per-section k-NN graphs (k = 15), graph controls, GraphSAGE / MLP training with early stopping, and paired statistics (exact Wilcoxon, sign-flip, two-level bootstrap CI, Holm). The graph controls are strictly degree-preserving double-edge swaps (10 swap attempts per edge; swaps that would create self-loops are rejected), out-degree-only rewiring, fully random (`e_rand`: 2nk directed edges with both endpoints drawn uniformly; not symmetrized, self-loops possible) and none. Class weights are computed from all training spots, including the 15% held out for early stopping. |
| `uni_extract.py` | UNI2-h feature extraction (timm ViT-giant, 224 × 224 input, 1536-d CLS) used by `14` and `31`. It was not used for the DLPFC feature files (see `12`). |

## Whole-body mouse atlas (GSE248904)

| Script | Orig. | What it does | Writes | Used in |
|---|---|---|---|---|
| `01_wb_working_set.py` | 06 | Draws the working set (100,000 random spots per section), selects 2,000 genes by variance of log-normalized expression on the pooled working set (expression only, before the folds are defined), defines leave-one-section-out splits; k-NN leakage baseline | `06_splits.npz`, `hvg_genes.txt`, `06_leakage_results.csv` | input to `02`–`04`, `06`, `08` |
| `02_wb_expression_cache.py` | 08 (lines 40–56) | Expression cache: counts of the 2,000 genes, renormalized to 10,000 per spot within these genes, log1p | `cache_work_hvg.npz` | input to `03`, `04` |
| `03_wb_models.py` | 12 | All whole-body models (kNN, MLP, MLP + coordinates, GCN, GAT, GraphSAGE, shuffled-graph GraphSAGE, gated GraphSAGE); ≤ 60,000 evaluable spots per section; scaler + PCA(50) fit per fold on the training sections; trainable models 4 folds × 3 seeds, kNN once per fold. The shuffled graph replaces the training and the test graph | `12_results.csv`, `preds/` | Fig 2F–G, S1 Table |
| `04_wb_liver_zonation.py` | 10 | Liver zonation score (pericentral/periportal) on its own random sample of CTRL_1 | `10_liver_zonation.csv` | S1 Fig A, C |
| `05_wb_purity_subsampled.py` | 82 | Error concentration and per-bin accuracy, with neighborhoods among the subsampled spots. Its class-composition output decodes all folds with the first fold's class list and is superseded by `07` | `82_wholebody_{bins,errorconc}.csv` | S10 Table (rows "neighbors among subsampled spots") |
| `06_wb_purity_fullsection.py` | 94 | Same evaluation spots and predictions; neighborhood purity with neighbors among all evaluable spots of the section (added analysis) | `94_wb_purity_fullres_{spots,errorconc,bins}_all.csv`, `94_wb_purity_all_<section>.npz` | Fig 1A, Fig 2C–F, S1 Fig B, S10 Table, Results (19.8% / 57.5%) |
| `07_wb_purity_bins.py` | 94b | Per-bin counts, accuracy, balanced accuracy and class composition under both neighborhood definitions | `94b_wb_bins_bacc.csv`, `94b_wb_composition.csv` | S10 Table (a) |
| `08_wb_foldwise_hvg.py` | 95 | Sensitivity analysis (added): genes selected within each training fold (normalization over all genes, 2,000 Seurat genes, 100 PCs fit on the training spots), with folds, spots, labels, seeds and shuffled graphs of `03`. Re-derives the gene set of `01` as a check. Models: MLP, GraphSAGE, shuffled graph as in `03`, and the fully random training graph with the real test graph (Fig 5 rule) | `95_wb_{results,eval,summary,paired,hvg_overlap}.csv`, `95_wb_hvg_<section>.txt`, `preds_95/` | S10 Table, Methods, Fig 5 / S14 (whole-body gain) |

## Myocardial infarction (Kuppe et al. 2022)

| Script | Orig. | What it does | Writes | Used in |
|---|---|---|---|---|
| `09_heart_graph_controls.py` | 67 | First graph control: real graph vs a random graph that replaces the training and the test graph (out-degree fixed) | `67_kuppe_{causal,paired}.csv` | input to `25`; Methods (earlier control, Δ = −0.005) |
| `10_heart_unified_control.py` | 96 | Same patients, features, model and seeds as `09`; training graph real vs fully random (`e_rand`), test graph real (added) | `96_heart_{runs,paired,summary}.csv` | Fig 5, S14 Table, Results (heart) |
| `11_heart_label_consistency.py` | 68 | Same-label neighbor fraction and consensus accuracy | `68_heart_label_consistency.csv` | Results (label consistency); input to `19` |

## Human DLPFC (spatialLIBD; 3 donors, 12 sections)

| Script | Orig. | What it does | Writes | Used in |
|---|---|---|---|---|
| `12_dlpfc_features.py` | — | Per-spot image features for the 12 sections: UNI2-h CLS features of 128-px H&E patches (resized to 224 × 224; spots whose patch crosses the image border are dropped) and 24-d RGB histograms. Consolidated from the extraction functions of the original scripts in `analysis/provenance/`; `VERIFY=1` compares a fresh extraction with existing files | `dlpfc_uni/<section>_{meta.csv,uni.npy,rgbhist.npy}` | input to `13`–`27`, `35`, `36` |
| `13_dlpfc_graph_controls.py` | 79 | Train-graph × test-graph controls (real, out-degree, strict, random, none), fixed-epoch variant, degree check, purity-threshold sensitivity | `79_*.csv` | Fig 3, S2 Table; DLPFC gain in Fig 5 / S14 |
| `14_dlpfc_multimodal_fusion.py` | 80 | UNI2-h fusion schemes (early, section-centered, late, two-branch); donor predictability; field of view | `80_*.csv` | Fig 4, S11 Table |
| `15_dlpfc_supervised_baselines.py` | 42b | Supervised baselines under the same protocol (expression + graph, RGB + graph, multimodal MLP, concat-GCN) | `42_baseline_supervised.csv` | Fig 4A (formerly Table 1) |
| `16_dlpfc_spagcn.py` (spagcn_env) | 43 | SpaGCN (± histology), one run per section (seed 0), Hungarian matching | `43_spagcn_baseline.csv` | Fig 4A (formerly Table 1) |
| `17_dlpfc_morphology_by_purity.py` | 44b | Per-purity-bin accuracy, expression vs expression + UNI; also the GraphST baseline (one run per section, printed to the log) | `44_morph_diagnosis.csv`; GraphST: `44_graphst_persection_from_log.csv` (extracted from the run log `44_morphology_value_diagnosis.log`) | S5 Table, Fig 4 (GraphST in Fig 4A) |
| `18_dlpfc_mechanism.py` | 66b | Label consistency, class separability and cross-individual transfer of aggregated features | `66b_*.csv` | S6 Table |
| `19_dlpfc_label_consistency.py` | 69 | Same-label neighbor fraction and consensus accuracy (also prints a comparison with `11`'s heart table if that file exists) | `69_dlpfc_label_consistency.csv` | Results (label consistency) |
| `20_dlpfc_boundary_weighted_loss.py` | 72 | Boundary-weighted loss | `72_*.csv` | S7 Table |
| `21_dlpfc_multiscale_gated.py` | 73 | Multi-scale and homophily-gated aggregation | `73_methods23.csv` | S7 Table |
| `22_dlpfc_multiscale_grid.py` | 74 | 36-configuration multi-scale grid | `74_multiscale_grid.csv` | S7 Table |
| `23_dlpfc_label_transfer.py` | 76 | Logistic, kNN, Harmony-kNN, STELLAR, with and without post hoc spatial smoothing | `76_*.csv` | S8 Table |
| `24_dlpfc_scanvi.py` (scvi_env) | 76b | scANVI under the same protocol | `76b_scanvi_persection.csv` | S8 Table |
| `25_dlpfc_significance.py` | 75 | Paired tests and per-section table for DLPFC; whole-body and heart real − shuffled (first controls); consistency vs gain (needs `03`, `09`) | `75_*.csv` | S2, S9 Tables; input to `26`, `27`, `37`, `39` |
| `26_dlpfc_baseline_summary.py` | 77 | Summary of `23`–`25` | `77_*.csv` | S8 Table |
| `27_dlpfc_donor_tables.py` | 81 | Per-donor effects, de-individualization (donor-wise centering) table, S7 Table assembly (needs `20`–`22`, `25`) | `81_*.csv` | Fig 3E, S2, S7, S9 Tables |

## Mouse spinal cord (Maniatis et al.; 67 mice, 345 array samples)

| Script | Orig. | What it does | Writes | Used in |
|---|---|---|---|---|
| `28_spinal_replication.py` | 85 | Pre-specified replication (primary comparisons and H2 in the header); main setting `LABEL_SET=full COHORT=all K=8`; sensitivity runs `coarse`, `wt`, `K=4`, `K=15` | `85_sc_{summary,permouse,persection,homophily}_<tag>.csv` | Fig 6, S13 Table (p-values from `43`) |
| `29_spinal_strict_within_section.py` | 93 | Added control: degree-preserving swaps confined to single tissue sections within an array sample | `93_sc_{summary,permouse,diag}_full_all_k8.csv` | Fig 6F, S13 Table, Results |

## Breast cancer and kidney

| Script | Orig. | What it does | Writes | Used in |
|---|---|---|---|---|
| `30_breast_download.py` | 30 | Downloads Wu et al. 2021 (Zenodo) into `/mnt/e/spatial_diff/dataset/Wu2021_BreastCancer` | data | input to `31`, `39` |
| `31_breast_external.py` | 78 | Breast cancer, leave-one-patient-out; `LABEL_MODE=mapB` (main, pre-specified three classes) and `LABEL_MODE=raw`; set `WU_DIR` to the download folder | `78_breast_*_{mapB,raw}.csv` | Fig 5, S12 Table |
| `32_kidney_main.py` | 39 | HEST-1k kidney sections: marker-derived cortico-medullary gradient (S3 Fig); also an early expression / UNI regression | `kidney_uni/<sample>_data.npz`, `39_kidney_results.csv` | S3 Fig |
| `33_kidney_clean_rerun.py`, `34_kidney_with_outlier.py` | 40, 40b | Sample screening (NCBI599 duplicates NCBI714: identical coordinates, expression and UNI arrays; outlier NCBI568) and expression / UNI regressions (see the caveat in README) | printed tables | S3 Fig (sample screening) |

## Across tissues

| Script | Orig. | What it does | Writes | Used in |
|---|---|---|---|---|
| `35_context_vs_smoothing.py` | 87 | Linear probes: self, smooth, neighbor mean, context (DLPFC and spinal cord) | `87_context_*.csv` | Fig 6G, S14 Table (b) |
| `36_gnn_architectures.py` | 89 | Graph controls for GCN and GAT (pre-specified; DLPFC and spinal cord, needs `28`) | `89_gnn_*_{dlpfc_k15,spinal_full_all_k8}.csv` | S4 Fig, S15 Table (spinal p-values from `43`) |
| `37_adjusted_homophily.py` | 84 | Same-label neighbor fraction and class-adjusted form per section (needs `25`) | `84_adjusted_homophily.csv` | earlier version of S14 statistics |
| `38_label_informativeness.py` | 86 | Label informativeness and cross-tissue correlations, first version (gains from `25`; spinal statistics without the count filter of `28`). Superseded by `39` | `86_*.csv` | — |
| `39_tissue_gain_label_stats.py` | 97 | Gain defined in all five tissues as real minus fully random training graph, both tested on the real graph (DLPFC from `13`, heart `10`, whole-body `08`, breast `31`, spinal cord `28`); spinal label statistics on the spots used by the models (77,654); tissue means, bootstrap CIs, correlations over 23 sections and 96 units with permutation tests (added) | `97_{label_stats,tissue_summary,correlations}.csv` | Fig 5, S14 Table (a), Results |

## Single-cell MERFISH and spatial foundation models

| Script | Orig. | What it does | Writes | Used in |
|---|---|---|---|---|
| `40_merfish_graph_controls.py` | 90 | Graph controls and probes at single-cell resolution (36 mice; `LABEL=class` and `LABEL=neuron`; pre-specified comparisons in the header) | `90_merfish_*_{class,neuron}_k10.csv` | S5 Fig, S16 Table |
| `41_merfish_nicheformer_embeddings.py` (nf_env) | 92 | Zero-shot Nicheformer embeddings; mouse → human ortholog mapping via Ensembl release 116 (`NF_MAP=v2`, 153 of 155 genes) | `91_fm_embeddings_NicheformerV2{,Tok}.npy`, `92_nf_gene_mapping_v2.csv` | S16 Table |
| `42_merfish_foundation_models.py` (fm_env) | 91 | Novae embeddings and linear-probe evaluation of frozen embeddings on the folds of `40` (Nicheformer rows need `41`) | `91_fm_{summary,peranimal}_<model>[_neuron_k10].csv` | S5 Fig, S16 Table |

## Paper statistics and data checks

| Script | Orig. | What it does | Writes | Used in |
|---|---|---|---|---|
| `43_paper_statistics.py` | 98 | Reads results only. (A) The test reported for the pre-specified spinal-cord comparisons: per-mouse paired two-sided Wilcoxon signed-rank test, normal approximation without continuity correction, Holm within S13 (three comparisons) and S15 (two); the summary tables of `28` and `36` instead hold the shared function's default test, whose p underflows to 0 at n = 67. (B) 23-section correlation with the DLPFC gain taken as real minus strictly degree-preserving. (D) Random-permutation p values re-expressed as (b + 1)/(N + 1) from the stored p values of `39` and of (B) (`98_perm_p_plus1.csv`). (C) Completeness checks (the original-protocol model set of `08` is fixed, and the Nicheformer metadata must report 153 genes): every section × model (or graph) × seed key of `08` and `10` occurs exactly once and the grid is complete; the five tissues of `39` have 12 / 67 / 4 / 6 / 7 units and the spinal cord 345 array samples with 77,654 spots; each spinal comparison has 67 paired mice; the metadata of the two Nicheformer v2 embeddings used in the paper (`91_fm_embeddings_NicheformerV2{,Tok}_meta.json`, released in `results/`) must exist, parse and record `smoke: false`. Stops if any check fails | `98_spinal_paper_tests.csv`, `98_rho_strict_sensitivity.csv`, `98_perm_p_plus1.csv`, `98_checks.txt` | S13, S15 Tables; Statistical analysis |
| `44_data_checks.py` | 99 | Kidney: NCBI599 and NCBI714 compared array by array (coordinates, gradient, expression, UNI features; all identical). Heart: the provided `.X` is normalized to 10,000 counts per spot and log1p-transformed (expm1 row sums 10,000) | `99_kidney_duplicate_check.csv`, `99_heart_input_scale.csv` | Materials and methods (kidney, heart) |
| `45_spinal_edge_overlap.py` | 100 | Builds only the graphs of `29` (seed 0; no training), reproduces its stored overlap ratios sample by sample, and reports how much of the real graph the two strictly degree-preserving controls keep: distinct neighbor pairs (0.241 within tissue sections, 0.092 within array samples) and parallel-edge-weighted overlap. The ratio stored by `29` divides de-duplicated directed pairs by all edge entries and is not used in the paper | `100_spinal_edge_overlap_{persample,summary}.csv`, log | Replication cohort (Methods) |
| `46_breast_label_audit.py` | 101 | Lists every raw pathology annotation of the six breast-cancer sections (spots in tissue with counts), its patient and spot count, and the three-class assignment of `31` (keyword priority: tumor terms, then lymphocyte/TLS terms, then stromal or normal-tissue terms). Necrosis, artefact and uncertain occur only as stand-alone annotations (843 spots) and are excluded | `101_breast_label_audit.csv`, log | Methods (External validation cohort) |
| `47_dlpfc_rerun_current_common.py` | 102 | Runs `23`–`26` unchanged with the released `dlpfc_common.py`, redirecting their result files to `rerun_102/` (or `RERUN_DIR`) so that the original outputs are neither overwritten nor read | `rerun_102/`, `rerun_102b/` (75 only) | Methods (Software and implementation) |
| `48_dlpfc_rerun_compare.py` | 103 | Row-by-row comparison of the re-run with the original outputs of `23`–`26`, including the quantities quoted in the manuscript | `103_v8_rerun_*.csv`, log | Methods (Software and implementation) |
| `49_dlpfc_rerun_variability.py` | 104 | Original versus re-run 1 versus re-run 2 of `25`: per-condition means and largest differences, and the eight DLPFC comparisons | `104_dlpfc_rerun_variability_*.csv`, log | Methods (Software and implementation) |
| `50_fig5_tissue_summary.py` | 105 | Fig 5A/C means and 95% intervals with the units shown in the figure (DLPFC: two-level bootstrap over donors and sections; checks 0.2036 [0.1674, 0.2439]) | `105_fig5_tissue_summary.csv` | Fig 5 |
| `51_external_input_checksums.py` | 106 | File size, date and SHA-256 of the Nicheformer checkpoint and the eight HEST-1k kidney sections (expression and whole-slide image) that were used | `106_external_input_checksums.csv` | Data availability |
| `52_figure_statistics.py` | — | Computes the statistics printed in the figures and their captions, without drawing: means, bootstrap intervals, counts, Spearman correlations, Moran's I of the liver and kidney marker scores, overlap of the liver zones, and error shares of section CTRL_1 | `107_figure_statistics.csv` | Figs 1A and 2–7, S1–S5 Figs |

The scripts that only draw the figures are not included. Fig 4 shows values of `42_baseline_supervised.csv`, `43_spagcn_baseline.csv`, `77_baselines_final.csv`, `80_multimodal_*.csv`, `44_morph_diagnosis.csv` and, for GraphST (0.410 ± 0.061, population s.d. over the 12 sections), `44_graphst_persection_from_log.csv`. The Fig 5 intervals for the DLPFC resample donors and then sections within donors, whereas `97_tissue_summary.csv` (from `39`) resamples the 12 sections independently; the means and the other tissues are identical in the two tables.
