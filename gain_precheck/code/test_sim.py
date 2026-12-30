# -*- coding: utf-8 -*-
"""已知答案的合成检验: null (邻居在给定本点后无信息, 但标签成团) / denoise / context; 每种情形独立重复。"""
import sys, os, numpy as np, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import spatial_precheck as P
def field(xy, rng, L=4.):
    w = rng.normal(size=(60, 2)) / L; return np.sqrt(2 / 60) * np.cos(xy @ w.T + rng.uniform(0, 6.28, 60)).sum(1)
def unit_section(u, rng, kind, b=1.6, side=22):
    g = np.arange(side); xy = np.array([(i, j) for i in g for j in g], float) + rng.normal(0, .05, (side * side, 2)); n = len(xy)
    f1, f2 = field(xy, rng), field(xy, rng); sh = rng.normal(0, .3, 5)
    if kind == "null":
        x = np.c_[f1 + rng.normal(0, .5, n), f2 + rng.normal(0, .5, n)]; s1, s2 = 2 * x[:, 0], 2 * x[:, 1]
    elif kind == "denoise":
        x = np.c_[f1, f2] + rng.normal(0, 1.2, (n, 2)); s1, s2 = 3 * f1, 3 * f2
    else:
        x = rng.normal(size=(n, 2)); v = np.c_[f1, f2] * .6 + rng.normal(0, .8, (n, 2)); a, c = P.knn_pairs(xy, 8); m = P.op(a, c, n) @ v
        s1, s2 = 1.5 * x[:, 0] - b * 2 * m[:, 0], 1.5 * x[:, 1] - b * 2 * m[:, 1]; x = np.c_[x, v]
    L = np.c_[s1, s2, np.zeros(n)]; pr = np.exp(L); pr /= pr.sum(1, keepdims=True); y = (pr.cumsum(1) < rng.random(n)[:, None]).sum(1)
    x = np.c_[x, rng.normal(size=(n, 5 - x.shape[1]))] if x.shape[1] < 5 else x
    return dict(X=x + sh[:x.shape[1]], xy=xy, y=y, unit=f"u{u}")
def run(kind, nunit, reps, seed0=100):
    out = []
    for r in range(reps):
        rng = np.random.default_rng([seed0, r, nunit, len(kind)]); S = [unit_section(u, rng, kind) for u in range(nunit)]
        d = P.precheck(S, 8, log=lambda *a: None); out.append((d["call"], d["head"], d["g_info"][0], d["g_use"][0], d["g_smooth"][0]))
    return out
if __name__ == "__main__":
    for n in (3, 7):
        for kind in ("null", "denoise", "context"):
            o = run(kind, n, int(sys.argv[1])); c = [x[0] == "spatial" for x in o]; h = [x[1] for x in o]
            print(f"{kind:8s} n={n}: 判为空间有用 {sum(c)}/{len(o)}; 选 S/K = {h.count('S')}/{h.count('K')}; 均值 g_info {np.mean([x[2] for x in o]):+.3f} g_use {np.mean([x[3] for x in o]):+.3f} g_smooth {np.mean([x[4] for x in o]):+.3f}", flush=True)
