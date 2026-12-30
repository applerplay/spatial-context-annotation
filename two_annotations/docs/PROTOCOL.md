# Protocol (English summary; rules written 2026-12-28 before the data were downloaded, frozen the same day before the pre-check was run)

**Questions.** (1) Can the frozen pre-check detect a spatial gain in a new cohort where one is expected? (2) With the same cells and graphs, does the graph gain change when only the label changes?

**Data.** SEA-AD MERFISH, human middle temporal gyrus. The cohort was chosen because it has region labels, single-cell resolution and many donors, and because a gain for layers was expected.

**Tasks.** Layer: manual cortical layers. Subclass: cell subclasses mapped from expression. Both tasks use the same cells, sections and real graphs.

**Class rules, fixed before viewing labels.** Keep cells with both labels, finite coordinates and at least one count; keep one copy of cells with identical coordinates and expression. Remove sections with fewer than 30 cells. For both labels, keep classes with at least 10 cells in each of at least half of the donors; no merging or renaming. Fewer than three layers or ten donors counts as not evaluable; the cohort is not replaced.

**Methods.** Pre-check v1.0 unchanged (`gain_precheck/code/spatial_precheck.py`): ten folds by donor, three inner groups. Counts scaled to 10,000 per cell, log1p, all genes, standardized, 50 principal components fitted on training donors; k = 10. GraphSAGE (`analysis/dlpfc_common.py`, unchanged) on real, strictly degree-preserving and fully random training graphs, and an MLP; real test graph; three seeds; the same ten folds. Balanced accuracy is averaged over sections, then donors; 95% intervals are bootstrap intervals over donors.

**Secondary analysis.** Layer accuracy scored separately for excitatory neurons and for all other cells.

**Order.** Download; inspect only structure, label counts, count distributions, duplicate rows and coordinates; record column names and freeze; run and lock both pre-check calls; only then train graph models; score and report everything.

**Criteria.**
- H1 (detection): the layer call is useful, and the gain (real minus strictly degree-preserving) exceeds one standard error with a 95% CI above zero.
- H2 (no false alarm): the subclass call is not useful, and the upper 95% limit of the gain is below 0.02 (about one-tenth of the DLPFC gain).
- H3 (label dependence): the 95% CI of the within-donor difference (layer gain minus subclass gain) lies above zero.

No rule change, rerun, cohort replacement or added task after the result. Smoothing alone and the neighborhood mean alone are judged by the same rule and reported.
