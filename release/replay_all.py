# -*- coding: utf-8 -*-
"""Archive replay: check and rebuild the reported numbers from the files of this repository, without raw data, training or GPU (about one minute).
python release/replay_all.py [OUT_DIR]     needs Python 3.8+ with NumPy and pandas; OUT_DIR (optional, new) receives the rebuilt tables. The repository is only read.
Steps: frozen checksums and locked calls; S17, S18 and S19 replays; every cell of S18 and S19 Tables; per-layer recall; seven-cohort correlations."""
import csv, os, subprocess, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(H, "..")); sys.dont_write_bytecode = True; sys.path.insert(0, H); import tables_s18_s19 as T, verify_checksums as V
R6, S7 = f"{ROOT}/two_annotations/results", f"{ROOT}/gain_precheck/results/seven_cohorts"; res = {}
def step(n, f):
    print(f"\n== {n}"); 
    try: ok = bool(f())
    except Exception as e: print(type(e).__name__, e); ok = False
    res[n] = ok; print("->", "PASS" if ok else "FAIL")
def script(p):
    def f():
        r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(ROOT, p)], cwd=ROOT, capture_output=True, text=True, encoding="utf8", env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1")); print(r.stdout[-1500:].strip(), r.stderr[-800:].strip()); return r.returncode == 0 and "PASS" in r.stdout
    return f
def tables():
    new = T.cells(); old = [list(r.values()) for r in T.rows_bom(f"{H}/expected/S18_S19_cells.csv")]; d = [(a, b) for a, b in zip(old, new) if a != b]; [print("differs", *x) for x in d[:20]]; print(len(new), "cells rebuilt from unrounded values,", len(d), "differ")
    if OUT: csv.writer(open(f"{OUT}/S18_S19_cells.csv", "w", encoding="utf-8-sig", newline=""), lineterminator="\n").writerows([["table", "panel", "row", "column", "text"]] + new)
    return len(new) == len(old) and not d
def recall():
    N = {}; bacc = {}; Q = T.rows(f"{R6}/layer_recall_counts.csv"); assert len(Q) == 69 * 3 * 4 * 5
    for r in Q: x = int(r["correct"]) / int(r["n"]); N.setdefault((r["graph"], r["layer"]), {}).setdefault(r["unit"], {}).setdefault(r["section"], []).append(x); bacc.setdefault((r["section"], r["seed"], r["graph"]), []).append(x)
    A = {(r["section"], r["seed"], r["graph"]): float(r["bAcc"]) for r in T.rows(f"{R6}/layer_graph_runs.csv")}; e = max(abs(np.mean(v) - A[k]) for k, v in bacc.items()); M = {k: float(np.mean([np.mean([np.mean(s) for s in u.values()]) for u in v.values()])) for k, v in N.items()}
    S = {(r["graph"], r["layer"]): float(r["donor_mean_recall"]) for r in T.rows(f"{R6}/layer_recall_summary.csv")}; print(f"largest difference from the per-section balanced accuracy {e:.1e}; from the archived summary {max(abs(M[k] - S[k]) for k in S):.1e}")
    for g in ("real", "strict"): q = {l: M[g, l] for (h, l) in M if h == g}; a, b = min(q, key=q.get), max(q, key=q.get); print(f"{g}: recall from {q[a]:.2f} ({a}) to {q[b]:.2f} ({b})"); 
    return e < 1e-9 and max(abs(M[k] - S[k]) for k in S) < 1e-9
def seven():
    cols = ("gain", "homophily", "adjusted", "LI"); C = {}
    for r in T.rows(f"{ROOT}/results/105_fig5_tissue_summary.csv"): C.setdefault(r["dataset"], {})[r["quantity"]] = float(r["mean"])
    U = {}
    for r in T.rows(f"{S7}/tumor_sections.csv"): U.setdefault(r["dataset"], {}).setdefault(r["unit"], []).append([float(r[c]) for c in cols])
    for d, u in U.items():
        C[d] = dict(zip(cols, np.mean([np.mean(v, 0) for v in u.values()], 0))); P = T.per_unit(f"{ROOT}/gain_precheck/results/{d}_graph_runs.csv"); assert abs(np.mean([v["real"] - v["rand"] for v in P.values()]) - C[d]["gain"]) < 1e-9
    A = {r["subset"]: r for r in T.rows(f"{S7}/spearman.csv")}; ok = len(C) == 7
    for s, keep in (("all", list(C)), ("without_spinal", [c for c in C if c != "Spinal cord"])): v = {c: T.spearman([C[k]["gain"] for k in keep], [C[k][c] for k in keep]) for c in cols[1:]}; print(s, len(keep), {k: round(x, 3) for k, x in v.items()}); ok &= all(abs(v[c] - float(A[s][c])) < 1e-9 for c in v)
    return ok
if __name__ == "__main__":
    OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else None
    if OUT: os.makedirs(OUT, exist_ok=False)
    step("frozen checksums and locked calls", lambda: V.check() == (0, 0))
    for p in ("spinal_probes/code/replay_s17.py", "gain_precheck/replay_s18.py", "two_annotations/replay_s19.py"): step(p, script(p))
    step("all cells of S18 and S19 Tables", tables); step("recall by layer", recall); step("rank correlations across seven cohorts", seven)
    print("\n" + "\n".join(f"{'PASS' if v else 'FAIL'}  {k}" for k, v in res.items())); sys.exit(not all(res.values()))
