# -*- coding: utf-8 -*-
"""hvg_seurat: 原样取自 spinal_devfold.py (与 scanpy 1.9.1 flavor="seurat" 选出的基因一致, 见 docs/08)"""
import numpy as np, pandas as pd
def hvg_seurat(Xlog, n_top=2000, n_bins=20):
    X = Xlog.copy(); X.data = np.expm1(X.data.astype(np.float64)).astype(Xlog.dtype)
    mean = np.asarray(X.mean(0, dtype=np.float64)).ravel()
    X.data = X.data.astype(np.float64) ** 2
    sq = np.asarray(X.mean(0, dtype=np.float64)).ravel(); del X
    n = Xlog.shape[0]; var = (sq - mean ** 2) * n / (n - 1)
    mean[mean == 0] = 1e-12
    disp = var / mean
    disp[disp == 0] = np.nan
    disp = np.log(disp); mean = np.log1p(mean)
    df = pd.DataFrame(dict(means=mean, dispersions=disp))
    df["mean_bin"] = pd.cut(df["means"], bins=n_bins)
    g = df.groupby("mean_bin", observed=False)["dispersions"]
    mb, sb = g.mean(), g.std(ddof=1)
    one = sb.isnull()
    sb[one] = mb[one]; mb[one] = 0
    df["dn"] = (df["dispersions"].values - mb[df["mean_bin"]].values) / sb[df["mean_bin"]].values
    dn = df["dn"].values; dd = dn[~np.isnan(dn)]; dd = np.sort(dd)[::-1]
    cut = dd[n_top - 1]
    return np.where(np.nan_to_num(dn) >= cut)[0]
