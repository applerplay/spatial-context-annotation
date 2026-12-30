# Replaying and rerunning

This folder holds the entry points that work from the layout of this repository. The scripts in `gain_precheck/code/` and `two_annotations/code/` are the ones that were run; those listed in the frozen checksum files are unchanged.

## 1. Archive replay (no raw data, no training)

Needs Python 3.8 or later with NumPy and pandas.

```bash
python release/replay_all.py                 # prints PASS or FAIL for each step; writes nothing
python release/replay_all.py NEW_DIR         # also writes the rebuilt S18 and S19 cells
```

| Step | What is compared |
|---|---|
| Frozen checksums | the 24 entries of the three frozen lists (via `PATH_MAP.csv`; 23 can be checked, and one, the Chinese original of protocol 16, is not included), seven locked calls, and the code versions recorded in them |
| `spinal_probes/code/replay_s17.py` | S17 Table |
| `gain_precheck/replay_s18.py`, `two_annotations/replay_s19.py` | calls, gains and tallies of S18 and S19 Tables |
| `tables_s18_s19.py` | every cell of S18 and S19 Tables, and the intervals in the notes, rebuilt from unrounded values and compared with `expected/S18_S19_cells.csv` |
| Recall by layer | `layer_recall_summary.csv` from the archived counts, and the per-section balanced accuracy from the same counts |
| Seven cohorts | rank correlations from the archived cohort tables |

A PASS shows that the reported numbers follow from the archived outputs. It does not repeat the training or the reading of raw data.

## 2. Rerun from raw data

```bash
python release/rerun.py list
python release/rerun.py check    TASK RUN_DIR --sd SD_DIR        # checksums, loading and class rules; nothing is fitted
python release/rerun.py precheck TASK RUN_DIR --sd SD_DIR        # CPU
python release/rerun.py graph    TASK RUN_DIR --sd SD_DIR        # GPU
python release/rerun.py score    blind|labels RUN_DIR
python release/rerun.py compare  TASK RUN_DIR                    # rerun pre-check against the archived call
```

The script reproduces the authors' folder layout in a new run directory, because the frozen scripts and checksum lists use relative paths. Every step first checks the frozen lists there and stops if a file is missing or changed. The one exception is the Chinese original of protocol 16, which is not included and is reported as unchecked. The graph step also keeps its own test that the calls are locked. Nothing is written to the repository.

### External data (not redistributed)

| Task | Dataset | Expected below `SD_DIR` |
|---|---|---|
| `her2` | github.com/almaan/her2st, commit 85df7411 | `her2st/data/ST-pat/lbl/`, `her2st/data/ST-cnts/` |
| `crc` | Zenodo 10.5281/zenodo.7760264 | `crc_valdeolivas/` (unpacked as in `gain_precheck/code/run_18b_download.sh`) |
| `heart` | Zenodo 10.5281/zenodo.6578047 | `kuppe_heart/*.h5ad` |
| `breast` | Zenodo 10.5281/zenodo.4739739 | `wu2021_breast/{filtered_count_matrices,metadata,spatial}/` |
| `wholebody` | GEO GSE248904 | `WB_DIR/data/GSE248904_All_Samples.h5ad` (option `--wb`) |
| `layer`, `subclass` | SEA-AD MERFISH file named in `docs/DATA.md` | `seaad_merfish/SEAAD_MTG_MERFISH.2024-12-11.h5ad` (or `--h5ad`) |

### Intermediate files that are not included

| File | Needed for | How to make it |
|---|---|---|
| `WB_DIR/outputs/preds/meta_Subregion_<section>.npz` | `precheck wholebody` | `analysis/01`–`03` |
| `<SC_OUT>/{layer,subclass}_graph_parts/` (per-cell predictions, about 35 MB) | `layer_recall.py`, `export_fig7_predictions.py` | `rerun.py graph layer` and `graph subclass` |
| `outputs/dlpfc_uni/<section>_meta.csv`, the 10x count caches, and the spinal cord cache `ALS_CACHE` | `dev_real.py`, `dev_adaptive.py` (development record) | the first by `analysis/12`; the two caches were converted by hand from the public files on the authors' machine, and no script for this step is included |
| Files for the main analyses | `analysis/` | see `docs/SCRIPTS.md` and `docs/DATA.md` |

The graph gains of the heart, breast cancer and whole-body cohorts used by the pre-check come from archived runs of `analysis/10`, `31` and `08`; `rerun.py graph` does not repeat them.

## 3. Environment

`rerun.py` uses the Python that calls it and writes its versions to `RUN_DIR/environment.json`, with a note if they differ from `environment/spatial_diff.yml`.

**HER2-positive pre-check.** Inner scores of two candidate values of C are nearly tied in one fold, so the selected value depends on the last bits of the matrix arithmetic. We reran the frozen code from the raw data on 2026-12-29 and 30, in the original environment (WSL) and in a virtual machine on the same computer (NumPy 1.26.4, SciPy 1.15.3 throughout):

| Setting | Selected C that differ from the locked call (of 40) | Largest change in a patient's score | Call |
|---|---|---|---|
| Original environment, `spatial_diff` under WSL; NumPy's OpenBLAS with its Prescott kernel (chosen by default) | none | 0 | no evidence (same) |
| Virtual machine, scikit-learn 1.2.0, pandas 1.5.2; same kernel (chosen by default) | none | 0 | no evidence (same) |
| Virtual machine, scikit-learn 1.2.2, pandas 2.1.4; same kernel | none | 0 | no evidence (same) |
| Virtual machine, scikit-learn 1.2.0, pandas 1.5.2; `OPENBLAS_CORETYPE=Haswell` | two, both for the smoothed input: patient E held out, 0.1 → 100; patient H held out, 100 → 10 | 0.0126 | no evidence (same) |

With patient E held out, the inner scores of the smoothed input were 0.29869, 0.35578, 0.34555, 0.35031 and 0.35552 for C = 0.01, 0.1, 1, 10 and 100 in the first three settings. In the fourth, only the last one changed, to 0.35627. A tighter solver tolerance (1e-8) gave the same scores, and the solver raised no warnings. The locked file does not record library versions or the OpenBLAS kernel; `environment/spatial_diff.yml` lists the versions of the original environment. Set `OPENBLAS_CORETYPE` to test the sensitivity of a rerun. The locked call and S18 Table keep the original values.

## 4. Other files

- `ERRATA.md`: corrections to archived documents (the statement about identical cells in the appendix of protocol 20; rounding in S18 Table).
- `audit_seaad_counts.py`: gene-by-gene comparison of the 140 integer counts; output in `expected/seaad_count_audit.json`.
- `seven_cohorts.py`: rebuilds the label statistics of the two tumor cohorts from raw coordinates and the correlations across seven cohorts; output in `gain_precheck/results/seven_cohorts/`.
- `verify_checksums.py`: the first step of the replay on its own.
- `MANIFEST.md5`: checksums of this folder.

The script that first computed the intervals in the notes of S18 Table was not archived. They were traced in December 2026 to `dlpfc_common.paired_summary` (10,000 successive draws from `default_rng(0)`, patients in alphabetical order, linear percentiles), which reproduces all 36 archived values to four decimals.

Timestamps and checksums in this repository were recorded by the authors; the protocols were not registered publicly.
