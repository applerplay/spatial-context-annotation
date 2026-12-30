# Two annotations of the same cells (Fig 7, S19 Table)

MERFISH data of the human middle temporal gyrus (SEA-AD; 27 donors, 69 sections, 341,595 cells, 140 genes) in which every analyzed cell has a cortical layer and a cell subclass. Cells, features, folds and graphs are the same for both tasks. The tasks differ in label source, number of classes (5 and 24) and class weights, and the pre-check subsamples three large sections separately for each task.

**What it shows.** GraphSAGE gained +0.269 in balanced accuracy over the strictly degree-preserving training graph for layers (27 of 27 donors) and +0.004 for subclasses. The frozen pre-check of `gain_precheck/` called space useful for layers and not for subclasses.

**Limits.** The original authors drew the layers from excitatory neuron subclasses and cell density, so the layer labels are not independent of expression. We chose the cohort because we expected a gain for layers. Testing smoothed features alone gave the same two calls. The subclass gain exceeded one standard error, so under the criterion of S18 Table it would have counted as a gain that the pre-check missed.

## Contents

| Path | Content |
|---|---|
| `replay_s19.py` | rebuilds the main numbers of S19 Table and checks the locked calls (seconds; standard library only) |
| `docs/PROTOCOL.md` | the rules, criteria and order of steps, in English |
| `docs/original_zh/` | the frozen protocol and its appendix as written (Chinese), byte for byte. Section A3 of the appendix contains a wrong statement about identical cells; see `release/ERRATA.md` |
| `docs/frozen.sha256` | checksums recorded on 2026-12-28, before the pre-check was run |
| `code/download_seaad.py`, `code/inspect_seaad.py`, `code/run_20a_download.sh` | download (0.46 GB, no account needed) and inspection of the file structure and label counts |
| `code/sc_cohort.py`, `code/sc_columns.json` | loading and class rules, fixed before the download; column names, recorded after inspection |
| `code/run_sc_precheck.py`, `code/sc_graph.py`, `code/sc_score.py`, `code/run_20b_main.sh` | run and lock the calls; train the graph models (refuses to run unless both calls are locked); score |
| `code/label_stats.py` | label statistics, computed after the test |
| `code/layer_recall.py` | cells and correct cells by donor, section, seed, training graph and layer, from the per-cell predictions of a graph rerun |
| `code/export_fig7_predictions.py` | exports `results/fig7_predictions.csv` from those predictions (seed 0), matched one to one by cell ID |
| `code/test_sc.py` | synthetic data for a check of the pipeline |
| `results/` | locked calls with checksums, per-run and per-donor results, scores, label statistics, recall by layer (`layer_recall_*.csv`) |

## Running

Use `python release/rerun.py` from the repository root. It builds a new run directory with the original folder layout (the frozen scripts expect the pre-check code in a neighboring folder), checks the frozen list, and stops with a list of missing inputs if any are absent:

```bash
python release/rerun.py check    layer /path/to/new_run --h5ad /path/to/SEAAD_MTG_MERFISH.2024-12-11.h5ad      # inputs and class rules only
python release/rerun.py precheck layer /path/to/new_run --h5ad /path/to/SEAAD_MTG_MERFISH.2024-12-11.h5ad      # CPU, tens of minutes
python release/rerun.py precheck subclass /path/to/new_run --h5ad ...
python release/rerun.py graph    layer /path/to/new_run --h5ad ...                                             # GPU; needs both calls locked
python release/rerun.py graph    subclass /path/to/new_run --h5ad ...
python release/rerun.py score    labels /path/to/new_run
```

The graph step writes per-cell predictions (`*_graph_parts/`, about 35 MB), which are not in this repository. `layer_recall.py` and `export_fig7_predictions.py` read them; their outputs are archived in `results/`. `release/PATH_MAP.csv` maps the entries of the checksum list to the files of this repository.

Data: https://sea-ad-spatial-transcriptomics.s3.amazonaws.com/middle-temporal-gyrus/all_donors-h5ad/SEAAD_MTG_MERFISH.2024-12-11.h5ad (SHA-256 3e3dac22446a8ce66afd07c209cd74df260b2f3d7c4085ffe4732390d2054a24), from the Seattle Alzheimer's Disease Brain Cell Atlas (Gabitto et al., Nat Neurosci 2024, https://doi.org/10.1038/s41593-024-01774-5). The data are not redistributed here; see the provider's terms of use.
