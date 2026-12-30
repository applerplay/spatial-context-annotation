# Versions of `blind_loaders.py`

| Version (SHA-256) | File | Recorded in |
|---|---|---|
| `0dce7c0f…` | `blind_loaders_0dce7c0f.py` (this folder) | `results/heart_precheck.json`, `breast_precheck.json`, `wholebody_precheck.json` (calls locked on 2026-12-22, 17:18–18:00 UTC+8) |
| `10ce0a90…` | `../../code/blind_loaders.py` | `results/her2_precheck.json`, `crc_precheck.json` (18:22 and 18:27) and `frozen_appendix.sha256` (18:20) |

The earlier file contains only `load_her2()`. The later file adds `load_crc()`, written after the colorectal files had been downloaded and their format inspected; `load_her2()` is identical in the two versions (`diff` shows added lines only).

`run_precheck.py` records the checksum of `blind_loaders.py` for every cohort, but `cohorts.load()` imports this file only for `her2` and `crc`. The heart, breast and whole-body calls therefore do not depend on it. The locked JSON files keep the checksums that were recorded at the time; they have not been rewritten.
