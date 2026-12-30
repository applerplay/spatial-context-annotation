# Graph controls for cross-individual spatial annotation

Code and per-sample results for the manuscript

> **Graph controls reveal when spatial context improves cross-individual annotation in spatial transcriptomics**
> Xin Zou, Xiujuan Lei.

The analyses ask when a spatial graph actually helps annotation transfer to unseen individuals. In every cohort with graph models, each graph model is compared with the same model trained on a fully random graph of equal edge count (with the real graph at test time, the control unified across five tissues) and with models that use no graph. In human cortex, mouse spinal cord, breast cancer and MERFISH it is also compared with a strictly degree-preserving rewired graph (Maslov–Sneppen double-edge swaps) and with graphs swapped or removed at test time; in the whole-body atlas and heart, the earlier controls use a shuffled graph instead. The kidney sections are used for a marker-defined gradient only. Context-versus-smoothing probes and label-field statistics complement these controls, across ten cohorts:
- a whole-body mouse atlas;
- human DLPFC;
- mouse spinal cord (67 mice);
- breast cancer;
- myocardial infarction;
- kidney;
- MERFISH hypothalamus;
- HER2-positive breast tumors and colorectal cancer (`gain_precheck/`);
- human middle temporal gyrus MERFISH, annotated by layer and by cell subclass (`two_annotations/`).

## Start here: which kind of rerun?

| Goal | Command (from the repository root) | Needs |
|---|---|---|
| **Archive replay**: check the frozen checksums and rebuild reported numbers from the files in this repository | `python release/replay_all.py` | Python 3.8+, NumPy, pandas; about a minute |
| **Rerun from raw data**: pre-check and graph controls of `gain_precheck/` and `two_annotations/` | `python release/rerun.py list`, then `check`, `precheck`, `graph`, `score` | the public datasets, the `spatial_diff` environment; a GPU for `graph` |
| **Rerun of the main analyses** (`analysis/01`–`52`) | `docs/RUNS.md`, `docs/SCRIPTS.md` | the public datasets, several environments, a GPU, and intermediate files that earlier scripts write |
| **Development record** (not meant to be rerun as is) | `gain_precheck/code/dev_*.py`, `test_sim.py` | local caches of the authors (see `release/README.md`) |

`release/README.md` lists the external datasets and the intermediate files that are not included, and says which published numbers can be replayed and which need a rerun.

## Applying the graph controls to your own data

The graph controls are plain functions in `analysis/dlpfc_common.py` that need only NumPy and scikit-learn. They act on the spot coordinates of one section (or array sample) at a time: build the graphs section by section, so that no edge joins two sections, and offset the indices when you stack sections. Edges are returned as a 2 × E integer array (source, target), the format used by PyTorch Geometric.

```python
import sys; sys.path.insert(0, "analysis")
import numpy as np
import dlpfc_common as dc

xy = ...                                         # (n_spots, 2) coordinates of one section
k = 15                                           # 15 for Visium in the paper; 8 for the spinal cord ST arrays
real   = dc.e_real(xy, k=k)                      # symmetrized k-nearest-neighbor graph
strict = dc.e_strict_degpres(xy, k=k, seed=0)    # strictly degree-preserving rewiring (Maslov-Sneppen swaps)
rand   = dc.e_rand(xy, k=k, seed=0)              # fully random graph with the same number of edges
none   = np.zeros((2, 0), dtype=np.int64)        # no neighbors
n = len(xy)
assert (np.bincount(real[1], minlength=n) == np.bincount(strict[1], minlength=n)).all()
```

To test whether the spatial neighborhood helps a task:

1. Train the same model, with the same features and training protocol, once on the real training graphs and once on the degree-preserving training graphs. Use several seeds for the rewiring.
2. Evaluate both models on the real graphs of held-out individuals.
3. Report the paired difference per individual (or per section nested in individuals), for example with `dc.paired_summary(d)`, which gives the mean difference, a bootstrap interval, the number of positive differences and a Wilcoxon p-value.
4. Optionally, also swap or remove the graph at test time to see whether the model uses the neighborhood at inference.

For the linear context and smoothing probes, fit a logistic regression on a spot's own principal components, on their neighborhood average with the spot itself (`dc.aggregate`, smoothing), and on the own components concatenated with the neighbor mean (context); see `analysis/35_context_vs_smoothing.py`. `analysis/28_spinal_replication.py` and `analysis/29_spinal_strict_within_section.py` show the controls on a multi-section cohort, including swaps confined to tissue sections.

## Repository layout

| Folder | Contents |
|---|---|
| `analysis/` | Analysis scripts `01`–`52`, numbered in run order and grouped by cohort (`wb` whole-body, `heart`, `dlpfc`, `spinal`, `breast`, `kidney`, cross-tissue, `merfish`). `dlpfc_common.py` holds the shared protocol used by all cohorts (data loading, train-only preprocessing, graph construction, graph controls, training loop, paired statistics); `uni_extract.py` is the UNI2-h encoder used by `14` and `31`. `provenance/` keeps the original scripts that wrote the DLPFC image features. |
| `results/` | Per-section, per-individual and summary results behind the figures and tables (CSV), plus the whole-body evaluation spot IDs and neighborhood purities (`94_wb_purity_all_<section>.npz`). File names start with the script's original number (see below). |
| `docs/SCRIPTS.md` | Which script produces which result file, its original number, and where each result appears in the manuscript. |
| `docs/RUNS.md` | The exact runs behind the results: environment variables, conda environment and expected outputs for every script. |
| `docs/DATA.md` | Public data sources and the directory layout the scripts expect. |
| `docs/MANIFEST.json` | md5 checksums of the files of the main release; `spinal_probes/` has its own checksum list (`spinal_probes/MANIFEST.md5`, with files not included listed in `spinal_probes/EXCLUDED.md5`). |
| `environment/` | Software environments and versions. |
| `spinal_probes/` | Spinal cord additions: post hoc spatial-autocorrelation flags (Fig 6E; S17 Table, panel A) and penalty-matched linear probes (S17 Table, panels B and C), with code, fold lists, archived outputs and a quick check (`spinal_probes/README.md`). |
| `release/` | Entry points for replaying and rerunning, path map of the frozen checksum lists, table builder for S18 and S19 Tables, errata. Start with `release/README.md`. |
| `gain_precheck/` | Two tumor cohorts and the pre-check of spatial gain (S18 Table), with an English summary of the frozen protocol, locked calls and a replay script; see its README and `gain_precheck/MANIFEST.md5` |
| `two_annotations/` | Layer and subclass annotation of the same cells in human cortex (Fig 7; S19 Table), with the frozen protocol, locked calls, results and a replay script; see its README and `two_annotations/MANIFEST.md5` |

**Script numbers and result-file names.** In the authors' working directory the scripts had other numbers, and their result files carry those numbers as a prefix: for example, `13_dlpfc_graph_controls.py` writes `79_graph_controls_persection.csv`. The scripts were renamed for this release. Their calculations were not changed; some comments and printed messages were edited for clarity. The original numbers still appear in result-file names, script headers and log messages. `docs/SCRIPTS.md` lists both numbers for every script.

Comments in the scripts are partly in Chinese; function names, outputs and the statistics they print are documented in `docs/SCRIPTS.md`. Files covered by a recorded checksum were left as they ran, including their comments. Two of them (`23` and `25`) print notes from the exploratory analysis; use the saved per-unit results and the documented aggregation rules to check the reported estimates.

## Re-running the DLPFC baselines with the released code

The outputs of `23`–`26` (original numbers 76, 76b, 75, 77) were produced in September 2026 with an earlier version of `dlpfc_common.py` that was later overwritten. With the released `dlpfc_common.py` (md5 `7fc77eb7`) on the same GPU, `47_dlpfc_rerun_current_common.py` re-ran all four scripts once (`results/rerun_102/`) and the paired-comparison script `25` a second time (`results/rerun_102b/`), without touching the original files; `48` compares each table with the original and `49` compares the three runs of `25`.

- The per-section metrics of logistic regression, PCA-kNN, Harmony-kNN (each with and without smoothing), the aggregated-feature logistic regression and scANVI agreed exactly with the original on all matched records (the re-run tables also contain a new `acc` column).
- GraphSAGE and STELLAR are not bit-wise reproducible on the GPU even with fixed seeds (neighbor aggregation uses atomic additions). Across the eight conditions of the paired analysis, mean balanced accuracy differed by at most 0.004 between any two runs; the largest difference for a single section and seed was 0.035; the two re-runs differed from each other by as much as each differed from the original (`104_dlpfc_rerun_variability_*.csv`).
- The eight pre-specified DLPFC contrasts kept their effect directions and their significance classifications after Holm correction in all three runs. Counts close to the boundary varied: training-donor centering was better in 8, 7 and 7 of 12 sections, held-out-donor centering worse in 12, 12 and 11. For C3 (out-degree-fixed minus fully random, not reported in the manuscript) the unadjusted Wilcoxon p was 0.034, 0.064 and 0.052 and the Holm-adjusted p exceeded 0.05 in all three runs. Two smoothing effects that are essentially zero changed sign or p value without changing their interpretation (STELLAR +0.0002 to −0.0001; expr-SAGE +0.0001, p = 0.91, to +0.0005, p = 0.52).

The manuscript reports the original run. The 47 script recorded here differs from the one that ran (md5 `12076497`) only in its header comment and in also accepting the release file names and the reconstruction environment name.

## Running

1. **Data.** Download the public datasets listed in `docs/DATA.md`. The scripts use fixed default paths from the authors' machine (`/mnt/e/whole_body/...` for this project and `/mnt/e/spatial_diff/dataset/...` for raw data). Either place the data there, or create those two folders as symbolic links to your own locations. Several scripts also accept environment variables (for example `ALS_DIR`, `WU_DIR`, `MERFISH_DIR`, `OUT_DIR`, `WB_OUT`, `SD_DIR`), as noted in their headers; `docs/RUNS.md` gives the settings used for the results, including runs whose settings differ from the script defaults (for example `WU_DIR` and `LABEL_MODE` for breast cancer, `LABEL=neuron` for MERFISH, `NF_MAP=v2` for Nicheformer).
2. **Environment.** See `environment/README.md`, which also has the exported conda environments (`*.yml`). Most analyses run in one Python 3.10 environment (`spatial_diff`: PyTorch 2.4 + PyTorch Geometric 2.7). SpaGCN, scANVI, Novae and Nicheformer ran in separate environments. Use the listed environment: numbers depend on package versions (for example, the whole-body sampling in `08` reads the obs table, and package versions that read missing labels differently draw different spots).
3. **Order.** Running `analysis/01`–`46` in numeric order satisfies every dependency. A cohort can also be run on its own; `docs/SCRIPTS.md` lists the cross-cohort inputs. The main chains are:
   - whole-body: `01 → 02 → 03 → 04–07 → 08` (`08` needs the predictions of `03` and the purities of `06`);
   - heart: `09, 10, 11`;
   - DLPFC: `12` (per-spot image features) `→ 13–24 → 25` (also needs `03` and `09`) `→ 26, 27`; re-runs of `23`–`26`: `47 → 48`, `49`;
   - spinal cord: `28 → 29 → 45` (`45` rebuilds the graphs of `29` without training and reports how many real neighbor pairs the rewired graphs keep);
   - breast: `30 → 31`, and `46` (reads only the annotation tables) lists every pathology annotation with its spot count and its three-class assignment;
   - kidney: `32 → 33, 34`;
   - across tissues: `35`, `36` (needs `28`), `37`, `38` and `39` (needs `08`, `10`, `13`, `25`, `28`, `31`);
   - MERFISH: `40 → 41 → 42`;
   - paper statistics and data checks: `43` (needs `08`, `10`, `13`, `28`, `36`, `39`), `44` (needs `32`) and `52` (statistics printed in the figures).
4. **Figure statistics.** `python analysis/52_figure_statistics.py` prints the means, intervals, counts and correlations shown in the figures and their captions. Everything that follows from `results/` is computed without raw data; items that need intermediate files (listed in its header) are skipped with a message. The scripts that only draw the figures are not part of this repository.

**Spinal cord additions.** `python spinal_probes/code/replay_s17.py` (run from the repository root) rebuilds S17 Table from the archived outputs in seconds, without raw data or training; `spinal_probes/README.md` describes the full rerun.

**Tumor cohorts, pre-check and two label sets.** `python release/replay_all.py` runs the three replay scripts (S17, S18 and S19 Tables), rebuilds every cell of S18 and S19 Tables from unrounded values, and recomputes the per-layer recall and the seven-cohort rank correlations. `python release/rerun.py` reruns the pre-check or the graph controls in a new directory.

**Quick check from `results/` alone.** Without any raw data, the figure statistics and the paper statistics can be recomputed:

```bash
python analysis/52_figure_statistics.py
cd analysis && OUT_DIR=$PWD/../results python -X utf8 43_paper_statistics.py   # writes time-stamped copies next to the released 98_* files
```

Two safeguards were added to `41` and `42` after the published runs, without changing any computation: `41` with `NF_SMOKE=1` now writes to separate file names (suffix `_SMOKE`), and `42` records in the Novae metadata the model that was actually loaded (the published run log, `results/91_fm_log_Novae.txt`, shows that `MICS-Lab/novae-brain-0` loaded at the first attempt). An external embedding passed to `42` through `EMB_FILE` can be given with a table of the cell ID of each row (`EMB_IDS`, a .csv with a `Cell_ID` column); `42` then aligns the rows by cell ID and stops if any cell is missing. Without `EMB_IDS`, only the number of rows is checked, so the rows must follow the order of the cell table of `40` (this option was added after the published runs and does not change them). `43` checks that the released Nicheformer embeddings come from the real run. For the neuronal-subtype task, `42` reuses the Novae embeddings computed on all cell classes and selects neurons by cell ID, so their spatial context includes non-neuronal cells.

Some later scripts (for example `06`, `07`, `29`, `36`) refuse to overwrite existing output files, and `08`, `10`, `39` save a time-stamped copy instead; earlier scripts overwrite their own result files, so re-run them on a copy of the outputs folder.

## Notes on reproducibility

- **Randomness.** Models were trained with seeds 0, 1 and 2. PCA used `random_state` 0 in the whole-body model scripts (`03`, `08`), the model seed in the heart scripts (`09`, `10`), and 42 elsewhere. GPU training (RTX 4090) is not bit-for-bit deterministic, so reruns can differ in the third decimal.
- **Whole-body features.** The 2,000 genes were selected once, by variance on the pooled working set of the four sections (`01`, expression only, before the folds were defined), and the cache of `02` normalizes counts within these genes; scaler and PCA (50 components) are fit per fold on the training sections in `03`. `08` repeats the main models with genes, normalization and 100 PCs fit within each training fold (manuscript S10 Table).
- **Graph controls across tissues.** The shuffled-graph controls of `03` (whole-body) and `09` (heart) randomize the training and the test graph. Fig 5 and S14 Table compare all five tissues with the fully random training graph and the real test graph, from `08` and `10` for these two cohorts.
- **Earlier version of `dlpfc_common.py`.** The outputs of `23`–`26` (original 76, 76b, 75, 77; dated 2026-09-30) were produced with an earlier version of this module, which has since been overwritten. Their numbers were checked against the manuscript, but the code that produced them may differ in minor details from the version released here.
- **DLPFC features.** The per-spot DLPFC feature files (`outputs/dlpfc_uni/<section>_meta.csv`, `_uni.npy`, `_rgbhist.npy`) were written in June 2026 by the extraction functions of three working scripts and the first version of `15_dlpfc_supervised_baselines.py`. Those three scripts are kept unchanged, under their original names, in `analysis/provenance/`, with a table of which script wrote which section. `analysis/12_dlpfc_features.py` copies the same extraction code for all 12 sections; with `VERIFY=1` it writes to a separate folder and compares the result with existing feature files. These features were not made with `analysis/uni_extract.py`, which `14` and `31` use; it is a separate implementation with PIL crops, white padding at the border and float16 inference.
- **Pre-specified versus added analyses.** The pre-specified analyses (spinal-cord replication `28`, architecture controls `36`, MERFISH `40`) state their hypotheses in the script headers, written before the runs. Analyses added later, such as `29` (rewiring within tissue sections), `06` / `07` (full-section neighborhoods), `08` (fold-wise preprocessing), `10` and `39` (unified cross-tissue control), are marked as such in their headers and in the manuscript.
- **Baselines.** SpaGCN (`16`) and GraphST (`17`) were run once per section; GraphST's per-section results are printed in the run log, from which `results/44_graphst_persection_from_log.csv` was extracted (the log is included). STELLAR (`23`) used the authors' repository at commit `13c81ad4`.
- **Kidney.** `32`–`34` select 2,000 highly variable genes separately in each section and do not save the gene names, and `33` / `34` stack the sections' expression matrices by column position, so their expression-based regressions compare different genes across sections. The manuscript uses the kidney data only for the marker-defined gradient (S3 Fig, computed from named marker genes) and the sample screening (the duplicate is documented array by array by `44`); the expression regressions printed by these scripts should not be used.
- **Smoke-test modes.** With `NF_SMOKE=1`, `41` uses a randomly initialized model and a test gene mapping and writes embeddings to files with the `_SMOKE` suffix (the accompanying JSON is marked `smoke`). `08` with `SMOKE=1` writes to `OUT_DIR/_smoke95/`.

## Citation

If you use this code, please cite the manuscript above.

## License

MIT (see `LICENSE`). The datasets are subject to the licenses of their original providers.

## Contact

Xin Zou (zoux@snnu.edu.cn).
