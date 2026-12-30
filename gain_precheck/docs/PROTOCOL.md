# Frozen protocol (English summary; frozen 2026-12-22 17:05 UTC+8)

**Question.** Using labeled training individuals only and no graph neural network, can one tell in advance whether true spatial neighbors help annotation in new individuals?

**Inputs to a multinomial logistic regression.** E: own features (2,000 variable genes, 100 principal components, fitted on training individuals). S: average of a spot and its k neighbors. K: own features and neighborhood mean as separate inputs. K0: as K, with the mean computed on a strictly degree-preserving rewired graph. M: neighborhood mean only (comparison only).

**Evaluation.** Leave one individual out (ten groups if more than ten individuals); C from {0.01, 0.1, 1, 10, 100}, chosen per input with three inner groups; each individual-by-class combination has total weight one; balanced accuracy is averaged over sections, then individuals. In sections with more than 10,000 spots, at most 500 spots per section and class enter the fit.

**Rule.** Take K if it exceeds S by more than one standard error (SE), otherwise S. Call space useful if that input exceeds E by more than one SE and K exceeds K0 by more than one SE. The predicted gain is the mean of K − K0.

**Cohorts.** Development: DLPFC, spinal cord. Graph gain known, pre-check unseen: heart, breast cancer (Wu et al.), whole-body atlas. Blinded: HER2-positive breast tumors, colorectal cancer.

**Label rules for the blinded cohorts, fixed before viewing labels.** Remove spots with fewer than 100 counts or a nontissue label; keep original labels without merging, standardizing case and spacing only; keep classes with at least 10 spots in each of at least three patients; keep patients with at least two retained classes and 50 spots. A cohort with fewer than three classes or five patients counts as a wrong call and is not replaced.

**Order.** Download and inspect formats and label counts; lock the loading code; run the pre-check and lock its calls; only then train the graph models; score and report everything.

**Truth.** Gain present if GraphSAGE trained on the real graph minus the same model trained on the strictly degree-preserving graph (real test graph, three seeds) exceeds one SE across individuals. Heart and whole-body atlas use the archived comparison with a fully random training graph.

**Comparators.** S versus E, M versus E (same one-SE criterion) and constant answers. Label statistics are compared by ranking only.

**Success.** Both blinded cohorts correct, at least four of five cohorts correct, and more correct calls than the better constant answer. Partial success: at least three correct. No rule change, rerun or cohort replacement after the result.
