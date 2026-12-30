# Original DLPFC feature-extraction scripts

These files keep their original names and numbers from the authors' working directory; they are not part of the numbered run order in `analysis/`.

The DLPFC feature files used in the manuscript (`outputs/dlpfc_uni/<section>_meta.csv`, `_uni.npy`, `_rgbhist.npy`) were written in June 2026 by the extraction functions of the working scripts below. They are kept here unchanged, as a record. To regenerate the features, use `analysis/12_dlpfc_features.py`, which copies these functions and covers all 12 sections.

| Script | Function used | Sections written | File dates |
|---|---|---|---|
| `15_dlpfc_uni_feasibility.py` | `build_uni()` and the patch loop | 151507 | 2026-06-12 |
| `16_dlpfc_loocv.py` | `extract_slice()` | 151508, 151509, 151510 | 2026-06-12 |
| `24_dlpfc_allsubj_multimodal.py` | `extract()` | 151669–151676 | 2026-06-13 |
| `42_baselines_supervised.py` (not copied; first version of `analysis/15_dlpfc_supervised_baselines.py`, originally `42b.py`) | `load_rgb()` | `<section>_rgbhist.npy` for all 12 | 2026-06-16 |

Each script caches its features and skips any section whose files already exist. That is why each one wrote only the sections not yet present.

The UNI2-h settings, the 128-pixel patch, the INTER_AREA resize to 224 × 224, the normalization and the border rule are identical across 15, 16 and 24. `load_rgb()` is identical in `42_baselines_supervised.py` and `analysis/15_dlpfc_supervised_baselines.py`.

Only these extraction functions produced files used in the manuscript. The rest of each script holds early exploratory analyses: a feasibility check on one section, a four-section leave-one-out run and an early multimodal comparison. Their results are not reported. Their comments and log messages are in Chinese.

The 151507 meta file written by 15 also has the spatialLIBD columns `imagerow` and `imagecol`. No later script reads them.
