# -*- coding: utf-8 -*-
"""Export results/fig7_predictions.csv from the per-cell predictions that sc_graph.py writes (seed 0; real and strictly degree-preserving training graphs; both tasks).
python export_fig7_predictions.py SC_OUT OUT.csv [ARCHIVED.csv]
SC_OUT holds layer_graph_parts/ and subclass_graph_parts/ with f<fold>_s0_pred.csv.gz (written by a graph rerun; not in this repository). OUT.csv must not exist.
The section is the one shown in Fig 7A-D: among sections with 4,000-8,000 analyzed cells, the one whose layer gain is closest to the median over all 69 sections. Cells are matched one to one by cell ID; a duplicate, a missing cell, conflicting annotated labels, a wrong
number of cells, or an accuracy that differs from the per-run table stops the script. With ARCHIVED.csv the result is also compared with that file cell by cell."""
import glob, os, sys, pandas as pd
R, out = sys.argv[1:3]
if os.path.exists(out): sys.exit(f"{out} exists, not overwritten")
def need(ok, msg):
    if not ok: sys.exit("STOP: " + msg)
runs = {t: pd.read_csv(f"{R}/{t}_graph_runs.csv") for t in ("layer", "subclass")}; T = runs["layer"]
m = T.groupby(["section", "graph"]).bAcc.mean().unstack(); g = m.real - m.strict; n = T.drop_duplicates("section").set_index("section").n; s = (g[(n >= 4000) & (n <= 8000)] - g.median()).abs().idxmin(); O = None
for t, T in runs.items():
    F = sorted(glob.glob(f"{R}/{t}_graph_parts/f*_s0_pred.csv.gz")); need(len(F) == 10, f"{t}: expected 10 folds, found {len(F)}")
    hit = [d[d.section == s] for d in (pd.read_csv(f, dtype=str) for f in F) if (d.section == s).any()]; need(len(hit) == 1, f"{t}: the section must be held out in exactly one fold"); y = None
    for k in ("real", "strict"):
        d = hit[0][hit[0].graph == k]; need(d.cell.is_unique and len(d) == n[s] and d[["cell", "y", "pred"]].notna().all().all(), f"{t} {k}: duplicate, missing or incomplete cells"); d = d.set_index("cell")
        need(y is None or (set(d.index) == set(y.index) and (d.y == y.loc[d.index]).all()), f"{t}: annotated labels differ between graphs"); y = d.y
        a = (d.y == d.pred).groupby(d.y).mean().mean(); b = T[(T.section == s) & (T.seed == 0) & (T.graph == k)].bAcc.iloc[0]; need(abs(a - b) < 1e-9, f"{t} {k}: balanced accuracy {a} is not the archived {b}")
        c = d.pred.rename(f"{t}_{k}"); need(O is None or set(O.index) == set(c.index), "the two tasks hold different cells"); O = c.to_frame() if O is None else O.join(c, how="left", validate="1:1")
need(len(O) == n[s] and O.notna().all().all(), "incomplete table"); O = O.reset_index()
if len(sys.argv) > 3:
    A = pd.read_csv(sys.argv[3], dtype=str); need(list(A.columns) == list(O.columns) and A.cell.is_unique and set(A.cell) == set(O.cell), "cells or columns differ from the archived file"); need(A.set_index("cell").loc[O.cell].reset_index().equals(O), "predictions differ from the archived file"); print("identical to the archived file, cell by cell")
O.to_csv(out, index=False); print(s, len(O), "cells")
