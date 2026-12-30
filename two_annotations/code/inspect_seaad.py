# -*- coding: utf-8 -*-
"""只看文件结构和标签计数, 不做任何分析 (协议 20 第 5 节第 1 步)。"""
import os, sys, numpy as np, pandas as pd, h5py
f = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("SD_DIR", "/mnt/e/spatial_diff/dataset"), "seaad_merfish", "SEAAD_MTG_MERFISH.2024-12-11.h5ad")
import anndata as ad
with h5py.File(f, "r") as h:
    print("顶层:", {k: (list(h[k].keys())[:60] if isinstance(h[k], h5py.Group) else h[k].shape) for k in h if k not in ("obs", "var")})
    for k in ["X"] + [f"layers/{x}" for x in (h["layers"] if "layers" in h else [])] + (["raw/X"] if "raw" in h else []):
        g = h[k]; d = g["data"] if isinstance(g, h5py.Group) else g; v = d[:20000]; print(f"{k}: {dict(g.attrs).get('encoding-type')} {d.shape} {d.dtype} 前部最小 {np.min(v):.3f} 最大 {np.max(v):.3f} 全为整数 {bool(np.all(v == np.round(v)))}")
a = ad.read_h5ad(f, backed="r"); o = a.obs; print("\n形状", a.shape, "\n基因:", list(a.var_names)); print("var 列:", list(a.var.columns)); print("\nobs 列:")
for c in o.columns:
    n = o[c].nunique(dropna=True); print(f"  {c} | {o[c].dtype} | 缺失 {int(o[c].isna().sum())} | {n} 种 | {list(o[c].dropna().unique()[:12]) if n <= 200 else list(o[c].dropna().iloc[:3])}")
for k in a.obsm: m = np.asarray(a.obsm[k][:5]); print("obsm", k, a.obsm[k].shape, m.tolist())
L = [c for c in o.columns if "layer" in c.lower()]; D = [c for c in o.columns if "donor" in c.lower()]; S = [c for c in o.columns if "section" in c.lower() or "barcode" in c.lower()]
for l in L:
    print(f"\n== {l}\n", o[l].value_counts(dropna=False).to_string())
    for d in D[:1]: print(pd.crosstab(o[d].astype(str), o[l].astype(str)).to_string())
    for s in S:
        t = pd.crosstab(o[s].astype(str), o[l].astype(str)); print(f"{s}: {len(t)} 个"); print(t.to_string() if len(t) <= 100 else "")
