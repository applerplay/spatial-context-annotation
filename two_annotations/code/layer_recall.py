# -*- coding: utf-8 -*-
"""Per-layer recall of the layer task, from the per-cell predictions of sc_graph.py. No training.
python layer_recall.py SC_OUT OUT_DIR    SC_OUT holds layer_graph_runs.csv and layer_graph_parts/ (per-cell predictions, not in this repository)
Writes layer_recall_counts.csv (cells and correct cells by donor, section, seed, training graph and annotated layer) and layer_recall_summary.csv.
Order of averaging: recall for each section x seed x graph x layer (a section without a layer is skipped; every section has all five) -> mean over seeds -> mean over the donor's sections -> mean over donors.
pooled_recall sums cells over donors, sections and seeds. The archived copies are in results/; release/replay_all.py recomputes the summary from the counts."""
import sys, glob, os, numpy as np, pandas as pd
R, O = sys.argv[1:3]; P = []; os.makedirs(O, exist_ok=True); assert not os.path.exists(f"{O}/layer_recall_counts.csv"), "output exists, not overwritten"
for f in sorted(glob.glob(f"{R}/layer_graph_parts/*_pred.csv.gz")):
    d = pd.read_csv(f, dtype=str); assert not d.duplicated(["cell", "graph"]).any(); d["ok"] = d.y == d.pred; g = d.groupby(["section", "graph", "y"]).ok.agg(n="size", correct="sum").reset_index(); g["seed"] = int(os.path.basename(f).split("_")[1][1:]); P.append(g)
T = pd.concat(P); u = pd.read_csv(f"{R}/layer_graph_runs.csv", dtype={"unit": str}); T = T.merge(u[["section", "unit"]].drop_duplicates(), on="section", validate="m:1").rename(columns={"y": "layer"}); T["recall"] = T.correct / T.n
assert T.groupby(["graph", "seed"]).n.sum().eq(341595).all(); b = T.groupby(["section", "graph", "seed"]).recall.mean(); c = u.set_index(["section", "graph", "seed"]).bAcc; print("largest difference from the archived per-section balanced accuracy:", (b - c).abs().max(), "rows", len(b))
T[["unit", "section", "seed", "graph", "layer", "n", "correct"]].sort_values(["unit", "section", "seed", "graph", "layer"]).to_csv(f"{O}/layer_recall_counts.csv", index=False)
D = T.groupby(["unit", "section", "graph", "layer"]).recall.mean().groupby(["unit", "graph", "layer"]).mean(); M = D.groupby(["graph", "layer"]).agg(["mean", "size"]).reset_index().rename(columns={"mean": "donor_mean_recall", "size": "donors"}); pool = T.groupby(["graph", "layer"])[["correct", "n"]].sum(); M["pooled_recall"] = (pool.correct / pool.n).values; M["sections_with_layer"] = [T[(T.graph == a) & (T.layer == l)].section.nunique() for a, l in zip(M.graph, M.layer)]
M.to_csv(f"{O}/layer_recall_summary.csv", index=False); print(M.round(4).to_string(index=False))
