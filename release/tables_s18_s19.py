# -*- coding: utf-8 -*-
"""Build every panel of S18 Table and S19 Table from the archived outputs. All arithmetic uses unrounded values; numbers are rounded once, when printed.
Used by release/replay_all.py, which compares the result with release/expected/S18_S19_cells.csv.
python release/tables_s18_s19.py OUT.csv      (OUT.csv must not exist)"""
import csv, json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
GR = ("real", "strict", "rand", "mlp"); HEADS = ("E", "S", "K", "K0", "M")
f3 = lambda x: f"{x:+.3f}".replace("-", "−"); f0 = lambda x: f"{x:.3f}"; pm = lambda v: f"{f3(v[0])} ± {v[1]:.3f}"
gt = lambda v: v[0] > v[1]; yn = lambda b: "yes" if b else "no"
rows = lambda p: list(csv.DictReader(open(p, encoding="utf8"))); rows_bom = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig", newline=""))); load = lambda p: json.load(open(p, encoding="utf8"))
def ms(d): d = np.asarray(d, float); return float(d.mean()), float(d.std(ddof=1) / len(d) ** .5)
def boot_s18(d):
    """S18 intervals: the random stream of dlpfc_common.paired_summary (10,000 successive draws, default_rng(0), linear percentiles). Units in file order."""
    d = np.asarray(d, float); r = np.random.default_rng(0); b = [r.choice(d, size=len(d), replace=True).mean() for _ in range(10000)]; lo, hi = np.percentile(b, [2.5, 97.5]); return d.mean(), lo, hi, int((d > 0).sum()), len(d)
def boot_s19(d):
    """S19 intervals: the random stream of two_annotations/code/sc_score.py (one 10,000 x n draw)."""
    d = np.asarray(d, float); b = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1); lo, hi = np.percentile(b, [2.5, 97.5]); return d.mean(), lo, hi, int((d > 0).sum()), len(d)
def per_unit(path, col="bAcc"):
    """seeds -> sections -> individuals, equal weights at each step"""
    d = {}
    for r in rows(path):
        if r[col] not in ("", "nan"): d.setdefault(r["unit"], {}).setdefault(r["section"], {}).setdefault(r["graph"], []).append(float(r[col]))
    return {u: {g: float(np.mean([np.mean(s[g]) for s in d[u].values()])) for g in GR} for u in sorted(d)}
def archived_gain(c, R):
    if c == "heart": return [float(r["delta"]) for r in rows(f"{R}/96_heart_paired.csv")]
    if c == "wholebody": return [float(x.split(":")[1]) for x in next(r for r in rows(f"{R}/95_wb_paired.csv") if "Fig 5 rule" in r["comparison"])["per_section"].split(";")]
    d = {}
    for r in rows(f"{R}/78_breast_persample_mapB.csv"):
        if r["variant"] == "raw": d.setdefault((r["patient"], r["model"]), []).append(float(r["bAcc"]))
    return [np.mean(d[p, "expr-SAGE[real]"]) - np.mean(d[p, "expr-SAGE[strict]"]) for p in sorted({k[0] for k in d})]
def spearman(a, b): r = lambda v: np.argsort(np.argsort(v)); return float(np.corrcoef(r(a), r(b))[0, 1])

def s18(root=ROOT):
    A, R = f"{root}/gain_precheck/results", f"{root}/results"; C5 = [("wholebody", "Whole-body atlas", "gain known"), ("breast", "Breast cancer", "gain known"), ("heart", "Heart", "gain known"), ("her2", "HER2-positive tumors", "blinded"), ("crc", "Colorectal cancer", "blinded")]
    P = {c: load(f"{A}/{c}_precheck.json") for c, *_ in C5}; U = {c: per_unit(f"{A}/{c}_graph_runs.csv") for c in ("her2", "crc")}; diff = lambda c, b: [v["real"] - v[b] for v in U[c].values()]
    G = {c: ms(diff(c, "strict") if c in U else archived_gain(c, R)) for c, *_ in C5}; o = {}
    o["A"] = [[n, s, str(P[c]["n"])] + [f0(P[c]["means"][h]) for h in HEADS] for c, n, s in C5]; B, tally = [], [0, 0, 0]
    for c, n, _ in C5:
        p = P[c]; t = gt(G[c]); k = [(p["call"] == "spatial") == t, gt(p["g_smooth"]) == t, gt(p["g_nbr"]) == t]; tally = [a + b for a, b in zip(tally, k)]
        B.append([n, pm(p["g_info"]), pm(p["g_use"]), "useful" if p["call"] == "spatial" else "not shown", pm(G[c]), yn(t), yn(k[0]), f"{pm(p['g_smooth'])}; {yn(k[1])}", f"{pm(p['g_nbr'])}; {yn(k[2])}"])
    o["B"] = B + [["Correct calls", "", "", "", "", "", *[f"{t} of 5" for t in tally]]]; C = []
    for c, n in (("her2", "HER2-positive"), ("crc", "Colorectal")):
        C += [[n, u] + [f0(v[g]) for g in GR] + [f3(v["real"] - v["strict"])] for u, v in U[c].items()]; C.append([n, "Mean"] + [f0(np.mean([v[g] for v in U[c].values()])) for g in GR] + [f3(np.mean(diff(c, "strict")))])
    o["C"] = C; ci = lambda z: f"{f3(z[0])} [{f3(z[1])}, {f3(z[2])}], {z[3]} of {z[4]} positive"; o["C_intervals"] = [[c, b, ci(boot_s18(diff(c, b)))] for c in ("her2", "crc") for b in GR[1:]]
    D = {k: load(f"{A}/development/{k}.json") for k in ["dlpfc", "dlpfc_shuf"] + [f"sp7_{i}" for i in range(10)]}; keys = ("g_info", "g_use", "g_smooth"); sp = [D[f"sp7_{i}"] for i in range(10)]
    rg = lambda k: (lambda v: f"{f3(np.mean(v))} ({f3(min(v))} to {f3(max(v))})")([s[k][0] for s in sp]); call = lambda p: "useful" if p["call"] == "spatial" else "not shown"
    o["D"] = [["DLPFC (3 donors)"] + [pm(D["dlpfc"][k]) for k in keys] + [call(D["dlpfc"])], ["DLPFC, spot coordinates shuffled"] + [pm(D["dlpfc_shuf"][k]) for k in keys] + [call(D["dlpfc_shuf"])],
              ["Spinal cord, ten random draws of seven mice: mean (range)"] + [rg(k) for k in keys] + [f"useful in {sum(s['call'] == 'spatial' for s in sp)} of 10"]]
    o["rho_predicted_observed"] = [[f"{spearman([P[c]['g_info'][0] for c, *_ in C5], [G[c][0] for c, *_ in C5]):.2f}".replace("-", "−")]]; return o

def s19(root=ROOT):
    R = f"{root}/two_annotations/results"; NM = {"layer": "Layers (5)", "subclass": "Subclasses (24)"}; P = {t: load(f"{R}/{t}_precheck.json") for t in NM}; U = {t: per_unit(f"{R}/{t}_graph_runs.csv") for t in NM}; L = {}; o = {}
    for r in rows(f"{R}/label_stats_posthoc.csv"):
        for k in ("homophily", "adjusted", "LI"): L.setdefault((r["task"], k), {}).setdefault(r["donor"], []).append(float(r[k]))
    ls = lambda t, k: float(np.mean([np.mean(v) for v in L[t, k].values()])); ci = lambda z: f"{f3(z[0])} [{f3(z[1])}, {f3(z[2])}]; {z[3]} of {z[4]}"; df = lambda t, b, D=None: [v["real"] - v[b] for v in (D or U[t]).values()]
    o["A"] = [[NM[t], f0(ls(t, "homophily")), f0(ls(t, "adjusted")), f0(ls(t, "LI"))] + [f0(P[t]["means"][h]) for h in HEADS] for t in NM]
    o["B"] = [[NM[t], pm(P[t]["g_info"]), pm(P[t]["g_use"]), "useful" if P[t]["call"] == "spatial" else "not shown", f"{pm(P[t]['g_smooth'])}; {yn(gt(P[t]['g_smooth']))}", f"{pm(P[t]['g_nbr'])}; {yn(gt(P[t]['g_nbr']))}"] for t in NM]
    sec = lambda c: ci(boot_s19(df("layer", "strict", per_unit(f"{R}/layer_graph_runs.csv", c)))); con = np.array(df("layer", "strict")) - np.array(df("subclass", "strict")); assert list(U["layer"]) == list(U["subclass"])
    o["C"] = [["Layers, all cells"] + [ci(boot_s19(df("layer", b))) for b in GR[1:]], ["Layers, excitatory neurons", sec("bAcc_exc"), "", ""], ["Layers, all other cells", sec("bAcc_nonexc"), "", ""], ["Subclasses"] + [ci(boot_s19(df("subclass", b))) for b in GR[1:]], ["Layers − subclasses, within donor", ci(boot_s19(con)), "", ""]]
    o["D"] = [[u] + [f0(U[t][u][g]) for t in NM for g in GR] for u in U["layer"]] + [["Mean"] + [f0(np.mean([v[g] for v in U[t].values()])) for t in NM for g in GR]]; return o

def cells(root=ROOT):
    return [[t, p, str(i + 1), str(j + 1), c] for t, d in (("S18", s18(root)), ("S19", s19(root))) for p, R in d.items() for i, r in enumerate(R) for j, c in enumerate(r)]
if __name__ == "__main__":
    with open(sys.argv[1], "x", encoding="utf-8-sig", newline="") as f: csv.writer(f, lineterminator="\n").writerows([["table", "panel", "row", "column", "text"]] + cells())
