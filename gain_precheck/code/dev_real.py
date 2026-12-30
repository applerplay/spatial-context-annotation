# -*- coding: utf-8 -*-
"""开发队列 (结果已知, 不作验证): python dev_real.py dlpfc|dlpfc_shuf|spinal <out.json> [n_mice] [draw]"""
import sys, os, json, time, pickle, numpy as np, pandas as pd, scipy.sparse as sp
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, os.path.join(H, "..")); import spatial_precheck as P
from hvg import hvg_seurat
what, out = sys.argv[1], sys.argv[2]; t0 = time.time()
SD = os.environ["SD_DIR"]; WB = os.environ["WB_OUT"]
def lognorm(M):
    M = M.astype(np.float32); t = np.asarray(M.sum(1)).ravel(); t[t == 0] = 1; M = sp.diags(1e4 / t).astype(np.float32) @ M; M = M.tocsr(); M.data = np.log1p(M.data); return M
def h5_10x(f):
    c = os.path.join(H, "..", "..", "results", "precheck_dev", "_cache", f.split("/")[-2])     # 由 filtered_feature_bc_matrix.h5 转存
    return sp.load_npz(c + ".npz"), list(np.load(c + "_bc.npy")), None
if what.startswith("dlpfc"):
    SUB = dict(s1=["151507","151508","151509","151510"], s2=["151669","151670","151671","151672"], s3=["151673","151674","151675","151676"]); S = []
    for u, ss in SUB.items():
        for s in ss:
            m = pd.read_csv(f"{WB}/dlpfc_uni/{s}_meta.csv"); X, bc, ge = h5_10x(f"{SD}/DLPFC/{s}/filtered_feature_bc_matrix.h5"); ix = {b: i for i, b in enumerate(bc)}
            m = m[m.layer_guess_reordered.notna() & m.barcode.isin(bc)]
            S.append(dict(X=lognorm(X)[[ix[b] for b in m.barcode]], xy=m[["pxl_row", "pxl_col"]].values.astype(float), y=m.layer_guess_reordered.values.astype(str), unit=u))
    if what.endswith("shuf"):
        for i, s in enumerate(S): s["xy"] = s["xy"][np.random.default_rng(i).permutation(len(s["y"]))]
    k, kw = 15, dict(outer=3, inner=2)
else:
    n, dr = int(sys.argv[3]), int(sys.argv[4]); DATA = pickle.load(open(os.environ["ALS_CACHE"], "rb")); DATA = DATA[0] if isinstance(DATA, tuple) else DATA.get("DATA", DATA)
    mice = sorted({d["mouse"] for d in DATA.values()}); pick = set(np.random.default_rng([7, n, dr]).choice(mice, n, replace=False)); S = []
    KEEP = {"Cent_Can","Dors_Edge","Dors_Horn","Dors_Med_White","Lat_Edge","Med_Grey","Med_Lat_White","Vent_Edge","Vent_Horn","Vent_Lat_White","Vent_Med_White"}
    for d in DATA.values():
        if d["mouse"] not in pick: continue
        q = np.isin(d["lab"].astype(str), list(KEEP)) & (np.asarray(d["tot"]) >= 100); X = d["counts_common"].astype(np.float32)
        S.append(dict(X=lognorm(X)[q], xy=np.asarray(d["xy"], float)[q], y=d["lab"][q].astype(str), unit=d["mouse"]))
    k, kw = 8, dict(outer=10, inner=3)
print(what, len(S), "切片", sum(len(s["y"]) for s in S), "点", f"{time.time()-t0:.0f}s", flush=True)
r = P.precheck(S, k, hvg_fn=hvg_seurat, log=lambda *a: print(*a, f"{time.time()-t0:.0f}s", flush=True), **kw); r["seconds"] = time.time() - t0; r["what"] = sys.argv[1:]
json.dump(r, open(out, "w"), indent=1); print({k_: r[k_] for k_ in ("n", "call", "head", "means", "g_info", "g_use", "g_smooth", "seconds")}, flush=True)
