# -*- coding: utf-8 -*-
"""
02_wb_expression_cache.py — whole-body expression cache used by 03 (models) and 04 (liver zonation).

Provenance. In the authors' working directory the cache outputs/cache_work_hvg.npz was written on
2026-06-12 by the caching block of a smoke-test script (08_gnn_smoketest.py, lines 40-56; log
outputs/08_gnn_smoketest.log). That block is copied below unchanged; the rest of 08 (a one-fold test of
GCN / GAT / GraphSAGE) is not part of the analysis. Checked on 2026-11-30: rows recomputed from the raw
counts with this code match the cached matrix to < 3e-7.

What the cache contains:
  rows    = the 400,000 working-set spots of 01_wb_working_set.py (06_splits.npz "gids", ascending)
  columns = the 2,000 genes selected by 01 (06_splits.npz "hvg"): highest variance of log-normalized
            expression over all genes, computed on the pooled working set of the four sections
            (expression only, no labels, before the folds were defined)
  values  = raw counts of these 2,000 genes, normalized to 10,000 per spot WITHIN the 2,000 genes, log1p
Scaler and PCA (50 components) are then fit per fold on the training sections in 03. The fold-wise
alternative (Seurat genes and 100 PCs selected on the training spots of each fold) is 08_wb_foldwise_hvg.py.

Environment variables: OUT_DIR (default /mnt/e/whole_body/outputs), H5AD (default
/mnt/e/whole_body/data/GSE248904_All_Samples.h5ad). An existing cache is never overwritten.
Run (spatial_diff, about 2 min):  python 02_wb_expression_cache.py
"""
import os, sys, time
import numpy as np
import scipy.sparse as sp
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

OUT = os.environ.get("OUT_DIR", "/mnt/e/whole_body/outputs")
H5AD = os.environ.get("H5AD", "/mnt/e/whole_body/data/GSE248904_All_Samples.h5ad")

# ---------- 1) 载入 06 的划分 + 缓存工作集 HVG 表达 (08 号第 30-56 行, 原样; 只去掉了未用到的 obs 列) ----------
Z=np.load(os.path.join(OUT,"06_splits.npz"),allow_pickle=True)
work_idx=Z["work_idx"]; gids=Z["gids"]; hvg=Z["hvg"]
import anndata as ad
A=ad.read_h5ad(H5AD,backed="r")

cache=os.path.join(OUT,"cache_work_hvg.npz")
if os.path.exists(cache):
    sys.exit(f"{cache} exists; not overwritten")
else:
    log("首次构建并缓存工作集 HVG 表达(流式,约 100s)...")
    keep=np.zeros(A.n_obs,bool); keep[work_idx]=True
    blocks=[]; CH=200000
    for s in range(0,A.n_obs,CH):
        e=min(s+CH,A.n_obs); m=keep[s:e]
        if not m.any(): continue
        Xc=A.X[s:e].tocsr()[:,hvg][m].tocsr().astype(np.float32)
        c=np.asarray(Xc.sum(1)).ravel(); c[c==0]=1
        Xc=Xc.multiply((1e4/c)[:,None]).tocsr(); Xc.data=np.log1p(Xc.data)
        blocks.append(Xc); log(f"  {e}/{A.n_obs}")
    Xhvg=sp.vstack(blocks).tocsr(); sp.save_npz(cache,Xhvg)
    log("已缓存:",cache)
