# -*- coding: utf-8 -*-
"""Statistics printed in the figures and their captions, computed without drawing anything.

Part A uses only the result files of this repository. Part B needs intermediate files or raw data; an item whose input is missing is reported and skipped.
  A  Fig 2E-F purity bins and error concentration; Fig 3C-G graph controls, donor centering and purity thresholds; Fig 5 gains and rank
     correlations; Fig 6C-G spinal cord; Fig 7E-G two annotations of the same cells; S1 Fig A, C liver zonation; S4 Fig architectures;
     S5 Fig hypothalamus MERFISH
  B  Fig 1A and Fig 2D error shares of one section (needs preds/ of 03 and the obs table of the whole-body h5ad); S1 Fig B purity of the liver
     zones (preds/); S2 Fig section purities (dlpfc_uni/<section>_meta.csv of 12); S3 Fig Moran's I (kidney_uni/<sample>_data.npz of 32)

Moran's I (Methods): binary weights of the k = 6 nearest neighbors, N/W normalization, raw marker score.
Intervals: 10,000 bootstrap resamples of the units (seed 0); two-level resampling (donors, then sections) for the DLPFC in Fig 5 and S4 Fig;
4,000 two-level resamples for Fig 3G.

Run from any folder:  python analysis/52_figure_statistics.py [OUT.csv]
Paths: RES (default ../results; may also be the authors' outputs folder), INTER (intermediate files, default RES), H5AD, REPO (default ..).
Without OUT.csv the table is only printed. An existing file is not overwritten.
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.environ.get("REPO", os.path.join(HERE, ".."))
RES = os.environ.get("RES", os.path.join(REPO, "results")); INTER = os.environ.get("INTER", RES); H5AD = os.environ.get("H5AD", "")
R = lambda *a: os.path.join(RES, *a); I_ = lambda *a: os.path.join(INTER, *a); TWO = os.path.join(REPO, "two_annotations", "results")
QC = os.path.join(REPO, "spinal_probes", "results", "spinal_qc_flags.csv")
DONOR = {**{s: "subj1" for s in ("151507", "151508", "151509", "151510")}, **{s: "subj2" for s in ("151669", "151670", "151671", "151672")},
         **{s: "subj3" for s in ("151673", "151674", "151675", "151676")}}
OUT = []


def add(where, what, value, n=None, ci=None, pos=None):
    OUT.append(dict(figure=where, quantity=what, value=float(value), n=n, ci95_lo=None if ci is None else ci[0], ci95_hi=None if ci is None else ci[1], n_positive=pos))
    print(f"{where:9s} {what:78s} {value:+.4f}" + ("" if ci is None else f"  [{ci[0]:+.4f}, {ci[1]:+.4f}]") + ("" if n is None else f"  n = {n}") + ("" if pos is None else f"  > 0: {pos}"))


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return np.percentile(np.random.default_rng(seed).choice(x, (n, len(x)), replace=True).mean(1), [2.5, 97.5])


def hier_boot_ci(x, groups, n=10000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x, float); groups = np.asarray(groups); ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}
    return np.percentile([np.concatenate([x[rng.choice(idx[g], len(idx[g]), replace=True)] for g in rng.choice(ug, len(ug), replace=True)]).mean() for _ in range(n)], [2.5, 97.5])


unit_ci = lambda v, units, dlpfc: hier_boot_ci(v, [DONOR[str(u)] for u in units]) if dlpfc else boot_ci(v)
gain = lambda where, what, d, ci=None: add(where, what, np.mean(d), len(d), boot_ci(d) if ci is None else ci, int((np.asarray(d) > 0).sum()))


def moran(v, xy, k=6):
    _, idx = cKDTree(xy).query(xy, k + 1); z = v - v.mean(); return (z[:, None] * z[idx[:, 1:]]).sum() / k / (z ** 2).sum()


def purity(xy, lab, k=15):
    _, idx = cKDTree(xy).query(xy, k + 1); return (lab[idx[:, 1:]] == lab[:, None]).mean(1)


# ------------------------------------------------------------------ Part A
def fig2():
    E = pd.read_csv(R("94_wb_purity_fullres_errorconc_all.csv")); E = E[E.definition == "full"].groupby("model")[["spot_frac", "err_frac"]].mean()
    add("Fig 2F", "share of spots at purity < 0.85", E.spot_frac.mean()); [add("Fig 2F", f"share of errors at purity < 0.85, {m}", v) for m, v in E.err_frac.items()]
    B = pd.read_csv(R("94_wb_purity_fullres_bins_all.csv")); B = B[B.definition == "full"].groupby(["model", "bin"]).acc.mean()
    for (m, b), v in B.items(): add("Fig 2E", f"accuracy, {m}, purity {b}", v)
    Q = pd.read_csv(R("12_results.csv"))
    for (t, m), v in Q.groupby(["task", "model"]).balanced_acc.mean().items(): add("Fig 2F-G", f"balanced accuracy, {t}, {m}", v)


def fig3():
    D = pd.read_csv(R("79_graph_controls_persection.csv"), dtype={"section": str}); D = D[D.protocol == "early_stop"].copy(); D["cond"] = D.model + ":" + D.train_graph + "/" + D.test_graph
    S = D.groupby(["cond", "held", "section"], as_index=False).mean(numeric_only=True); sec = lambda c: S[S.cond == c].set_index("section")
    add("Fig 3C-D", "balanced accuracy, logistic regression", sec("logistic:none/none").bAcc.mean(), 12)
    for a in ("real", "strict", "outdeg", "rand"):
        for b in ("real", "strict", "rand", "none"): add("Fig 3C-D", f"balanced accuracy, GraphSAGE, training graph {a}, test graph {b}", sec(f"sage:{a}/{b}").bAcc.mean(), 12)
    gain("Fig 3D", "real - degree-preserving training graph", (sec("sage:real/real").bAcc - sec("sage:strict/real").bAcc).values, [np.nan, np.nan])
    C = pd.read_csv(R("81_donor_condition_table.csv"), dtype={"section": str}).set_index("section")
    for c in ("real", "deindiv_legit", "deindiv_oracle"): add("Fig 3E", f"balanced accuracy, {c}", C[c].mean(), len(C))
    BL = ["<.5", ".5-.7", ".7-.85", ".85-.95", ">.95"]; f = sec("sage:real/real")[[f"n_{b}" for b in BL]].sum(); f = f / f.sum()
    for b in BL: add("Fig 3F", f"share of spots, purity {b}", f[f"n_{b}"])
    for c in ("logistic:none/none", "sage:strict/real", "sage:real/real"): [add("Fig 3F", f"accuracy, {c}, purity {b}", sec(c)[f"acc_{b}"].mean(), 12) for b in BL]
    T = pd.read_csv(R("79_threshold_curve.csv"), dtype={"section": str}).groupby(["held", "section", "control", "threshold"], as_index=False).gain.mean(); rng = np.random.default_rng(0)
    for ctl in ("strict", "rand"):
        for t in sorted(T[T.control == ctl].threshold.unique()):
            g = T[(T.control == ctl) & (T.threshold == t)]; by = {d: g[g.held == d].gain.values for d in g.held.unique()}; ds = list(by)
            bs = [np.mean(np.concatenate([rng.choice(by[d], len(by[d])) for d in rng.choice(ds, len(ds))])) for _ in range(4000)]
            add("Fig 3G", f"gain in accuracy at purity < {t}, real - {ctl}", g.gain.mean(), len(g), np.percentile(bs, [2.5, 97.5]))


def fig5():
    d = pd.read_csv(R("97_label_stats.csv"), dtype={"unit": str, "section": str}); d = d[d.dataset != "Spinal cord (k=15)"].copy(); d["u"] = np.where(d.dataset == "DLPFC", d.section, d.unit)
    M = ["homophily", "adjusted", "LI"]; U = d.groupby(["dataset", "u"], as_index=False)[["gain"] + M].mean()
    for k, s in U.groupby("dataset"):
        gain("Fig 5A", f"gain, {k}", s.gain.values, unit_ci(s.gain.values, s.u.values, k == "DLPFC")); [add("Fig 5C", f"{m}, {k}", s[m].mean(), len(s), unit_ci(s[m].values, s.u.values, k == "DLPFC")) for m in M]
    T = U[U.dataset.isin(["DLPFC", "Heart", "Whole-body"])]
    for m in M: add("Fig 5C", f"Spearman rho, {m} vs gain, all units", spearmanr(U[m], U.gain).correlation, len(U)); add("Fig 5C", f"Spearman rho, {m} vs gain, cortex, whole-body and heart sections", spearmanr(T[m], T.gain).correlation, len(T))
    b = pd.read_csv(R("78_breast_persample_mapB.csv")); b = b[b.variant == "raw"].groupby(["patient", "model"]).bAcc.mean().unstack()
    for p, r in b.iterrows(): add("Fig 5B", f"real graph - logistic regression, patient {p}", r["expr-SAGE[real]"] - r["expr-logistic"])


def fig6():
    M = pd.read_csv(R("85_sc_permouse_full_all_k8.csv"), dtype={"mouse": str}); M = M[M.variant == "raw"].pivot(index="mouse", columns="model", values="bAcc")
    for c in ("expr-SAGE[real]", "expr-SAGE[strict]", "expr-SAGE[outdeg]", "expr-SAGE[rand]", "expr-SAGE[real|test strict]", "expr-SAGE[real|test none]", "expr-MLP", "expr-logistic"): add("Fig 6D", f"balanced accuracy, {c}", M[c].mean(), len(M), boot_ci(M[c]))
    d = M["expr-SAGE[real]"] - M["expr-SAGE[strict]"]; gain("Fig 6C", "real - degree-preserving training graph", d.values); lg = M["expr-logistic"]; low = lg < 0.2
    q = pd.read_csv(QC, dtype={"mouse": str}); assert len(q) == 345 and q.mouse.nunique() == 67 and int(q.flag.sum()) == 30; fl = lg.index.isin(q.mouse[q.flag].unique()); assert not (low & ~fl).any()
    for n, s in (("all mice", low | ~low), ("without the mice below 0.2", ~low), ("mice without flagged samples", ~fl)): add("Fig 6E", f"Spearman rho, logistic balanced accuracy vs gain, {n}", spearmanr(lg[s], d[s]).correlation, int(s.sum()))
    for n, s in (("mice with logistic balanced accuracy below 0.2", low), ("other mice", ~low), ("mice without flagged samples", ~fl), ("mice with flagged samples", fl)): add("Fig 6E", f"gain, {n}", d[s].mean(), int(s.sum()), None, int((d[s] > 0).sum()))
    for n, f in (("main analysis", "85_sc_summary_full_all_k8"), ("swaps within tissue sections", "93_sc_summary_full_all_k8"), ("k = 4", "85_sc_summary_full_all_k4"), ("k = 15", "85_sc_summary_full_all_k15"), ("wild-type mice", "85_sc_summary_full_wt_k8"), ("five coarse regions", "85_sc_summary_coarse_all_k8")):
        r = pd.read_csv(R(f + ".csv")).iloc[0]; add("Fig 6F", f"real - degree-preserving, {n}", r.mean_diff, int(r.n), (r.ci95_lo, r.ci95_hi), int(r.n_positive))
    C = pd.read_csv(R("87_context_persection.csv"), dtype={"unit": str, "section": str})
    for n, s, u in (("cortex", C[C.dataset == "DLPFC"], "section"), ("spinal cord", C[(C.dataset == "Spinal cord") & (C.k == 8)], "unit")):
        W = s.groupby([u, "feature"]).bAcc.mean().unstack(); [add("Fig 6G", f"balanced accuracy, {n}, {f}", W[f].mean(), len(W)) for f in ("self", "smooth", "nbr", "context")]


def fig7():
    M = {t: pd.read_csv(f"{TWO}/{t}_graph_perunit.csv", index_col=0) for t in ("layer", "subclass")}; T = pd.read_csv(f"{TWO}/layer_graph_runs.csv")
    for t in M: gain("Fig 7E, G", f"real - degree-preserving, {t}", (M[t]["real"] - M[t]["strict"]).values)
    for c, n in (("bAcc_exc", "excitatory neurons"), ("bAcc_nonexc", "other cells")):
        Q = T.dropna(subset=[c]).groupby(["unit", "section", "graph"])[c].mean().groupby(["unit", "graph"]).mean().unstack(); gain("Fig 7G", f"real - degree-preserving, layer, {n}", (Q["real"] - Q["strict"]).values)
    for t in M:
        P = pd.DataFrame(json.load(open(f"{TWO}/{t}_precheck.json", encoding="utf8"))["per_unit"]).T
        for h, n in (("E", "own features"), ("S", "smoothed"), ("M", "neighbor mean"), ("K", "own + neighbor mean"), ("K0", "own + rewired mean")): v = P[h].astype(float).values; add("Fig 7F", f"balanced accuracy, {t}, {n}", v.mean(), len(v), boot_ci(v))
    G = T[T.graph.isin(["real", "strict"])].groupby(["section", "graph"]).bAcc.mean().unstack(); g = G["real"] - G["strict"]; n = T.groupby("section").n.first(); c = g[(n >= 4000) & (n <= 8000)]; s = (c - g.median()).abs().idxmin(); shown = pd.read_csv(f"{TWO}/fig7_predictions.csv", nrows=1)
    print(f"Fig 7A-D  section shown: {s}; {len(c)} sections with 4,000-8,000 analyzed cells; median layer gain of all {len(g)} sections {g.median():.4f}, of this one {g[s]:.4f}")
    for gr in ("strict", "real"): add("Fig 7B-C", f"balanced accuracy of the section shown, seed 0, training graph {gr}", T[(T.section == s) & (T.graph == gr) & (T.seed == 0)].bAcc.iloc[0])


def liver():
    L = pd.read_csv(R("10_liver_zonation.csv")); add("S1 Fig A", "Moran's I of the liver zonation score", moran(L.zonation.values, L[["x", "y"]].values), len(L))
    a, b = (L[L.subregion == z].zonation for z in ("Pericentral", "Periportal")); t = (a.mean() + b.mean()) / 2; add("S1 Fig C", "overlap: mean share of spots beyond the midpoint of the two zone means", ((a < t).mean() + (b > t).mean()) / 2, len(a) + len(b))


def figS4():
    for tag, n in (("spinal_full_all_k8", "spinal cord"), ("dlpfc_k15", "DLPFC")):
        T = pd.read_csv(R(f"89_gnn_perunit_{tag}.csv"), dtype={"unit": str}).pivot_table(index="unit", columns=["arch", "model"], values="bAcc"); dl = tag.startswith("dlpfc"); ci = lambda v: unit_ci(v, T.index.values, dl)
        for a in ("sage", "gcn", "gat"): [add("S4 Fig A-B", f"balanced accuracy, {n}, {a}, {g}", T[(a, g)].mean(), len(T), ci(T[(a, g)].values)) for g in ("real", "strict", "rand")]
        for a in ("sage", "gcn", "gat"): v = (T[(a, "real")] - T[(a, "strict")]).values; gain("S4 Fig C", f"real - degree-preserving, {n}, {a}", v, ci(v))
        for a in ("gcn", "gat"): v = (T[("sage", "real")] - T[(a, "real")]).values; gain("S4 Fig D", f"GraphSAGE - {a}, real graph, {n}", v, ci(v))


def figS5():
    for tag, suf in (("class_k10", ""), ("neuron_k10", "_neuron_k10")):
        a = pd.read_csv(R(f"90_merfish_peranimal_{tag}.csv")); a["key"] = np.where(a.arch == "-", a.model, "sage/" + a.model); A = a.pivot_table(index="animal", columns="key", values=["bAcc", "acc_boundary", "acc_core"]); B = A["bAcc"]
        for k in ("logistic", "MLP", "sage/real", "sage/strict", "sage/rand", "sage/real|test none"): add("S5 Fig B", f"balanced accuracy, {tag}, {k}", B[k].mean(), len(B), boot_ci(B[k]))
        for x, y in (("sage/real", "sage/strict"), ("sage/real", "MLP"), ("sage/real|test none", "sage/real")): gain("S5 Fig C", f"{x} - {y}, {tag}", (B[x] - B[y]).values)
        P = pd.read_csv(R(f"90_merfish_probes_{tag}.csv")).groupby(["animal", "probe"]).bAcc.mean().unstack(); [add("S5 Fig D", f"balanced accuracy, {tag}, {f}", P[f].mean(), len(P), boot_ci(P[f])) for f in ("self", "smooth", "nbr", "context")]
        F = pd.concat([pd.read_csv(R(f"91_fm_peranimal_{m}{suf}.csv")) for m in ("Novae", "NicheformerV2", "NicheformerV2Tok")]).pivot_table(index="animal", columns="model", values=["bAcc", "acc_boundary", "acc_core"])
        for k in F["bAcc"].columns: add("S5 Fig E", f"balanced accuracy, {tag}, {k}", F["bAcc"][k].mean(), len(F), boot_ci(F["bAcc"][k]))
        if tag == "class_k10":
            for src, k in ((A, "logistic"), (A, "sage/real"), (F, "NicheformerV2-probe"), (F, "Novae-probe")): [add("S5 Fig F", f"accuracy, {k}, {n}", np.nanmean(src[c][k]), len(src), boot_ci(src[c][k])) for c, n in (("acc_boundary", "purity < 0.5"), ("acc_core", "purity >= 0.95"))]


# ------------------------------------------------------------------ Part B
def errors_ctrl1():
    z = np.load(I_("preds", "meta_Subregion_CTRL_1.npz"), allow_pickle=True); ev, y = z["ev_nodes"], z["yev"]; f = np.load(R("94_wb_purity_all_CTRL_1.npz")); assert (f["ev_nodes"] == ev).all(); pur = f["purity_full"]
    err = np.load(I_("preds", "pred_Subregion_CTRL_1_sage_0.npy")) != y; add("Fig 2D", "share of errors at purity < 0.7, section CTRL_1, seed 0", (err & (pur < 0.7)).sum() / err.sum(), int(err.sum()))
    liv = np.isin(z["classes"][y], ["Pericentral", "Periportal"]); add("S1 Fig B", "purity, evaluated pericentral and periportal spots", pur[liv].mean(), int(liv.sum())); add("S1 Fig B", "purity, all evaluated spots of CTRL_1", pur.mean(), len(pur))
    if not H5AD: raise FileNotFoundError("H5AD not set (magnified region of Fig 1A)")
    import h5py
    with h5py.File(H5AD, "r") as h:
        o = h["obs"]; X, Y = o["y_scaled_image"][:].astype(np.float32)[ev], o["x_scaled_image"][:].astype(np.float32)[ev]; g = o["Organ"]; cat = np.array([c.decode() if isinstance(c, bytes) else str(c) for c in g["categories"][:]]); kid = cat[g["codes"][:]][ev] == "KI"
    cx, cy = np.median(X[kid]) + 90, np.median(Y[kid]) - 20; m = (np.abs(X - cx) < 470) & (np.abs(Y - cy) < 430); lp = pur < 0.85          # window shown in Fig 1A
    add("Fig 1A", "magnified kidney region: share of evaluated spots at purity < 0.85", lp[m].mean(), int(m.sum())); add("Fig 1A", "magnified kidney region: share of errors at purity < 0.85", (err & m & lp).sum() / (err & m).sum(), int((err & m).sum()))


def dlpfc_purity():
    for s in DONOR:
        m = pd.read_csv(I_("dlpfc_uni", f"{s}_meta.csv")); m = m[(m.in_tissue == 1) & m.layer_guess_reordered.notna()]; add("S2 Fig", f"mean purity (k = 15), section {s}", purity(m[["pxl_col", "pxl_row"]].to_numpy(float), m.layer_guess_reordered.to_numpy(str)).mean(), len(m))


def kidney():
    for s in ("NCBI709", "NCBI710", "NCBI711", "NCBI712", "NCBI713", "NCBI714"):          # NCBI599 duplicates NCBI714; NCBI568 is an outlier
        z = np.load(I_("kidney_uni", f"{s}_data.npz")); add("S3 Fig B", f"Moran's I of the raw marker score, {s}", moran(z["grad"].astype(np.float32), z["coo"].astype(np.float32)), len(z["grad"]))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else None
    if out and os.path.exists(out): sys.exit(f"{out} exists; choose a new file")
    [f() for f in (fig2, fig3, fig5, fig6, fig7, liver, figS4, figS5)]; skipped = []
    for f in (errors_ctrl1, dlpfc_purity, kidney):
        try: f()
        except (FileNotFoundError, OSError) as e: skipped.append(f"{f.__name__}: {e}")
    print("\nskipped (input not available):", *(skipped or ["none"]), sep="\n  ")
    if out: pd.DataFrame(OUT).to_csv(out, index=False); print(f"{len(OUT)} rows written to {out}")
