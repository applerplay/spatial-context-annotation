# Spinal cord additions: post hoc spatial-autocorrelation assessment and penalty-matched linear probes

This folder holds two analyses of the mouse spinal cord cohort (Maniatis et al. 2019) that were added to the
main analyses of this repository. They are described in S1 Text ("Post hoc assessment of spatial autocorrelation"
and "Penalty-matched linear probes") and reported in S17 Table and Fig 6E. Both are post hoc or exploratory
analyses of the same development cohort. No file of the main analyses (`analysis/`, `results/`) was changed.

| Analysis | What it does | Training? |
|---|---|---|
| Spatial-autocorrelation flags | Moran's I of log total counts and of a myelin score (Mbp, Plp1, Mobp) in each of the 345 array samples; a sample is flagged when both are below 0.10 (rule chosen after inspecting the low-scoring mice). 30 samples from 11 mice are flagged. | No |
| S17 Table, panel A | Re-evaluates the archived held-out predictions of the main analysis (results `85`, `87`, `93`) on the 56 mice with no flagged samples and on the 315 unflagged samples | No (archived predictions) |
| S17 Table, panels B and C | Four multinomial logistic probes (C_arr, C_match, D, D_plus) under the original mouse folds (M), after refitting without flagged samples (Q), rescoring M on the unflagged samples (M\|Q), and with mice that share capture areas or libraries grouped (G) | Yes (CPU only, scikit-learn and SciPy) |

## Folder contents

| Path | Contents |
|---|---|
| `code/replay_s17.py` | **Quick check.** Rebuilds S17 Table panels A–C from the archived outputs in this repository: no raw data, no training and no log-probability files |
| `code/qc_raw_v4.py` | Spatial-autocorrelation statistics per array sample, from the raw count matrices |
| `code/make_splits_v4a.py` | Builds the fold and inner-group lists of M, Q and G (needs the QC table, the portal metadata and the original fold assignment; the lists are shipped in `splits/`) |
| `code/spinal_cv_v4a2.py`, `code/solver_v4a2.py` | Penalty-matched probes: L-BFGS initial fit, float64 trust-region refinement, acceptance checks |
| `code/summarize_v4a2.py` | Point-level rescoring, paired contrasts, bootstrap over mice (M, Q) or groups (G), fixed-C curves |
| `code/spinal_cv_v4a.py`, `code/spinal_cv_v2.py`, `code/spinal_devfold.py`, `code/spcorr.py` | Modules imported by the scripts above (data loading, HVG selection, features, graph) |
| `code/run_round4a2.sh` | **Full rerun** of M, Q and G and their summaries, writing to new `results/rerun_*` folders |
| `code/check_v45_posthoc.py` | Panel A computation (called by `replay_s17.py` on a temporary copy, because it writes next to itself) |
| `code/test_*.py`, `code/selftest_fold0_v4a2.py` | Unit, algebra and leakage tests used before the formal run |
| `code/run_round4a2_formal.sh`, `code/run_round4a2_selftest.sh` | **Record of the run.** The exact scripts of the formal run and its self-test. They check an internal freeze record and read files of the authors' working directory (`../docs/`, round-3 outputs), so they do not run from this repository; they are kept unchanged as the record of what ran. Use `run_round4a2.sh` instead |
| `configs/spinal_cv_v4a2.json` | Configuration of the formal run |
| `splits/` | Lists for M, Q and G (`sections.csv` holds both Moran's I values and the flag per array sample; `folds.csv` holds the scheme fold `fold`, the original fold `fold_M` and the group `group_G`), point keys with SHA-256, split checks |
| `results/M`, `results/Q`, `results/G` | Archived outputs of the formal run: summaries, per-mouse differences, inner scores, point-level hard predictions, fit records with acceptance checks |
| `results/posthoc_v45/` | Panel A outputs |
| `results/spinal_qc_flags.csv` | Flag per array sample; read by `analysis/52_figure_statistics.py` (Fig 6E) |
| `docs/` | `frozen_fingerprints.md5` (MD5 of the frozen code, configuration and lists as recorded before the formal run; the internal protocol document it also lists is not part of this release), `env_versions_development_vm.txt` (environment of an earlier development machine, not of the formal run) |
| `MANIFEST.md5` | MD5 of every file in this folder except itself and `EXCLUDED.md5` |
| `EXCLUDED.md5` | MD5 of the 30 out-of-fold log-probability files (`results/*/logprobs_fold*.npz`, 603 MiB in total) that are not included because of their size. Nothing in the manuscript or in `replay_s17.py` reads them |

## Data

Download the spinal cord data from the authors' portal (https://als-st.nygenome.org) and keep this layout:

```
<ALS_DIR>/count_matrices/<sample_name>_stdata_aligned_counts_IDs.txt
<ALS_DIR>/annotations/<capture-area ID>.tsv.annotations.tsv
<ALS_DIR>/metadata/mouse_sample_names_sra.tsv
```

There is one count matrix for each of the 345 retained mouse-specific array samples. They map to 334 capture-area
identifiers: for the 11 identifiers shared by two mice (e.g. `CN51_C2_1`, mouse 765, and `CN51_C2_2`, mouse 794),
each mouse's spots are matched by array coordinates to the same annotation file (`spinal_devfold.py`, `load_data`).

## Environment

The formal run used the `spatial_diff` environment of this repository (`environment/spatial_diff.yml`) under WSL
(Ubuntu) on a 32-core CPU, without a GPU. Each run recorded Python 3.10.12, NumPy 1.26.4, SciPy 1.15.3,
scikit-learn 1.2.0 and pandas 1.5.2 (`results/*/protocol_used.json`). The scripts also need Numba (`spcorr.py`) and
joblib (`spinal_cv_v4a2.py`); the run did not record their versions, and `spatial_diff.yml` lists numba 0.65.1 and
joblib 1.5.3. `replay_s17.py` needs only Python, NumPy and pandas; it also passed with NumPy 2.2.6 and pandas 2.3.3.

## 1. Quick check (seconds; no raw data, no training)

From the repository root:

```bash
python spinal_probes/code/replay_s17.py
```

Expected output: panel A matches 14 summary rows and 67 per-mouse rows; panels B/C match 424 (M), 641 (Q) and
424 (G) contrast rows, 1,489 in total (absolute tolerance 1e-12), then `PASS`. The script works in a temporary
folder and changes nothing in the repository. If the folders are elsewhere, pass `--addition <this folder>` and
`--base-results <repository>/results`; `--out <new folder>` keeps the rebuilt tables.

`analysis/52_figure_statistics.py` reads the flags from `results/spinal_qc_flags.csv` and stops unless the 8 mice with logistic-regression
balanced accuracy below 0.2 are among the 11 flagged mice. It prints Spearman's ρ for all 67 mice (0.507), for the 59 mice other than the
8 low-scoring mice (0.279) and for the 56 mice with no flagged samples (0.276).

## 2. Full rerun (about 5.5 h on 20 processes)

Set `als_dir` in `configs/spinal_cv_v4a2.json` to `<ALS_DIR>` and set `cache` to a new, empty path: `spinal_devfold.py`
reads an existing cache file without checking it. Then:

```bash
cd spinal_probes/code
NJ=20 bash run_round4a2.sh > ../results/round4a2_rerun.log 2>&1
```

Outputs go to `results/rerun_M`, `rerun_Q` and `rerun_G`; compare their `summary_contrasts.csv` with the archived
files in `results/M`, `Q` and `G`. The spatial-autocorrelation statistics can be recomputed with `qc_raw_v4.py`
(see its `--help`); the archived values are in `splits/M/sections.csv`.

## Checksums

```bash
cd spinal_probes && md5sum -c MANIFEST.md5
```

`EXCLUDED.md5` lists files that are not in this release; it cannot be checked here.
