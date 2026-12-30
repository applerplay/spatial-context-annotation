# Errata to archived documents

Frozen documents are kept byte for byte, including mistakes. Corrections are listed here.

**1. `two_annotations/docs/original_zh/20_附录A_数据读取与标签计数.md`, section A3 ("重复").** The appendix says that 255 pairs of analyzed cells with at least 50 counts have the same expression, 240 of them in different donors. This is wrong. The numbers came from a quick screen that compared one random projection of the counts, rounded to six decimals, and did not confirm the candidates gene by gene. `release/audit_seaad_counts.py` compares all 140 integer counts:

- 0 pairs of identical count vectors among the 291,703 analyzed cells with at least 50 counts, and 0 among all 341,595 analyzed cells;
- the same screen again gives 255 candidate pairs (240 across donors, at most 3 per pair of sections), none of which is confirmed; the number of candidates changes with the random seed;
- the duplicate step of the frozen inclusion code (`sc_cohort.py`, same coordinates and same rounded projection) removed 0 cells.

Cohort, calls and results are unaffected. Output: `release/expected/seaad_count_audit.json`.

**2. Rounding in S18 Table.** In an earlier draft, S18 Table was built from values already rounded to four decimals. Four entries changed in the last digit when they were rebuilt from unrounded values: colorectal cancer, SE of smoothed − own, 0.021 → 0.020; HER2-positive mean of the MLP, 0.359 → 0.360; DLPFC, SE of real − rewired mean, 0.021 → 0.020; colorectal cancer, upper limit of real − MLP, +0.002 → +0.001 (unrounded 0.0014999). In S1 Text, GraphSAGE in colorectal cancer changed from 0.437 to 0.436 (0.436475). `release/tables_s18_s19.py` now builds both tables from unrounded values.
