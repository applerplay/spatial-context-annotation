# Tumor cohorts and the pre-check of spatial gain (S18 Table)

Graph controls in two tumor cohorts (HER2-positive breast tumors, colorectal cancer) and a pre-check that uses linear classifiers to judge, before any graph model is trained, whether spatial neighbors help in new individuals.

**What it shows.** The rule was correct in 4 of 5 cohorts, including both cohorts whose graph gain was unknown when its calls were locked. It did no better than a test of smoothed against raw features (also 4 of 5, with the same calls), its predicted gains do not rank the observed gains, and neither blinded cohort had a clear graph gain. Use it as a screen, not as a replacement for the graph controls.

## Contents

| Path | Content |
|---|---|
| `replay_s18.py` | rebuilds the calls, observed gains and tallies of S18 Table from the archived outputs (seconds; standard library only) |
| `docs/PROTOCOL.md` | the frozen rule, cohorts, order of steps and success criteria, in English |
| `docs/original_zh/` | the appendix of the protocol as written (Chinese), byte for byte. The Chinese original of the protocol itself is not included, so its recorded checksum cannot be checked here |
| `docs/versions/` | the earlier `blind_loaders.py` recorded in three of the locked calls, with an explanation |
| `docs/frozen_protocol.sha256`, `docs/frozen_appendix.sha256` | checksums recorded on 2026-12-22 at 17:05 and 18:20 (UTC+8), before the blinded calls (18:22 and 18:27) and before any graph model was trained on the blinded cohorts (from 18:27) |
| `code/spatial_precheck.py` | the method (NumPy, SciPy, scikit-learn): `precheck(sections, k, hvg_fn)` |
| `code/cohorts.py`, `code/blind_loaders.py` | cohort loading and the label rules fixed before the labels were viewed |
| `code/run_precheck.py`, `code/graph_gain.py`, `code/score_blind.py` | run and lock the calls; train the graph models (refuses to run unless the calls are locked); score |
| `results/seven_cohorts/` | label statistics and gains of the two tumor cohorts, and the rank correlations across seven cohorts (`release/seven_cohorts.py`) |
| `code/run_18a_halfblind.sh`, `code/run_18b_download.sh`, `code/run_19_blind.sh` | the commands as run |
| `code/test_sim.py`, `code/dev_real.py`, `code/dev_adaptive.py` | simulations, development runs, and a later exploratory model that did not meet its criteria |
| `results/` | locked calls with checksums, per-run and per-patient graph results, `development/` |

## Running

Use `python release/rerun.py` from the repository root (`list` shows the inputs). It copies the frozen scripts into a new run directory with the original folder layout, checks the frozen checksum lists there, sets `SCRIPTS`, `SD_DIR`, `WB_DIR`, `PC_OUT` and `SC_OUT`, and stops with a list of missing inputs if any are absent. For example:

```bash
python release/rerun.py precheck her2 /path/to/new_run --sd /path/to/datasets
python release/rerun.py compare  her2 /path/to/new_run
python release/rerun.py graph    her2 /path/to/new_run --sd /path/to/datasets     # GPU
```

The shell scripts in `code/` are the commands as they were run in the authors' working directory; called from this folder they stop, because the files they check are elsewhere. In a run directory, `run_18a_halfblind.sh` and `run_19_blind.sh` also stop, because their check asks for the Chinese original of the protocol, which is not included; `rerun.py` runs the same Python scripts, reports that entry as unchecked and requires all others to match.

**What is protected against overwriting.** `run_precheck.py` and `graph_gain.py` stop if their main output exists. `graph_gain.py` rewrites `*_graph_perunit.csv` after a complete run, `score_blind.py` rewrites `score.csv`, and the development scripts write to the path they are given. `release/rerun.py` writes only to the run directory.

**Numerical sensitivity.** Reruns of the HER2-positive pre-check gave the locked result exactly or, with another OpenBLAS kernel, selected a different C in two of 40 cases; the call was the same. See section 3 of `release/README.md`.

Data: HER2-positive tumors, https://github.com/almaan/her2st (commit 85df7411); colorectal cancer, https://doi.org/10.5281/zenodo.7760264 (CC BY 4.0).
