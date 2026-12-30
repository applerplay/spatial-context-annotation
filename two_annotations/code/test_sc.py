# -*- coding: utf-8 -*-
"""合成数据自检: 分层标签由位置决定 (本细胞表达只有弱信号), 亚类标签由表达决定且与位置无关。预期: 分层有增益, 亚类没有。  python test_sc.py <h5ad>"""
import sys, numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad
r = np.random.default_rng(0); nL, nT, G = 5, 6, 60; T = r.gamma(.6, 1, (nT, G)); X, O, XY = [], [], []
mix = np.full((nL, nT), .1); [mix.__setitem__((l, l), .5) for l in range(nL)]; mix /= mix.sum(1, keepdims=True)
for d in range(12):
    eff = np.exp(r.normal(0, .3, G))
    for s in range(2):
        n = 500; xy = r.uniform(0, 1000, (n, 2)); l = (xy[:, 1] // 200).astype(int); t = np.array([r.choice(nT, p=mix[a]) for a in l]); X.append(r.poisson(T[t] * eff * 3)); XY.append(xy)
        O.append(pd.DataFrame(dict(D=f"H{d}", S=f"H{d}.{s}", L=[f"L{a+1}" for a in l], T=[f"t{a}" for a in t], C=np.where(t < 3, "Neuronal: Glutamatergic", "Non-neuronal"))))
X = np.vstack(X); O = pd.concat(O, ignore_index=True); XY = np.vstack(XY); O.loc[r.choice(len(O), 300, replace=False), "L"] = np.nan
X = np.hstack([X, r.poisson(.05, (len(X), 3))]); X = np.vstack([X, X[:20]]); O = pd.concat([O, O[:20]], ignore_index=True); XY = np.vstack([XY, XY[:20]]); O.index = [f"c{i}" for i in range(len(O))]
a = ad.AnnData(sp.csr_matrix(np.log1p(X.astype("f4"))), obs=O, var=pd.DataFrame(index=[f"g{i}" for i in range(G)] + ["Blank-1", "Blank-2", "Blank-3"])); a.layers["counts"] = sp.csr_matrix(X.astype("f4")); a.obsm["X_raw"] = XY; a.write_h5ad(sys.argv[1])
