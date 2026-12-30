# -*- coding: utf-8 -*-
"""Quality check made after the experiment (2026-12-29); not part of the frozen analysis. Selects cells as sc_cohort.py does, compares all 140 integer counts with
np.unique(axis=0), repeats the rounded random-projection screen with several seeds and checks each candidate gene by gene, and counts the cells that the
duplicate step of sc_cohort.py removes. See ERRATA.md.   python release/audit_seaad_counts.py SEAAD_MTG_MERFISH.2024-12-11.h5ad OUT.json"""
import sys, json, hashlib, h5py, numpy as np, pandas as pd, anndata as ad, sklearn, platform
f, out = sys.argv[1:3]; import os; assert not os.path.exists(out), "output exists, not overwritten"; a = ad.read_h5ad(f, backed="r"); o = a.obs; h = h5py.File(f, "r")["X"]
g = np.array([not v.lower().startswith("blank") for v in a.var_names]); lay = np.array([str(v).strip() for v in o["Layer annotation"]]); m = np.isin(lay, ["L1", "L2/3", "L4", "L5", "L6"])
B = []
for s in range(0, a.n_obs, 58992): x = h[s:s + 58992][m[s:s + 58992]][:, g]; assert (x == np.rint(x)).all() and x.min() >= 0; B.append(x.astype(np.int32))
X = np.vstack(B); don = o["Donor ID"].astype(str).values[m]; sec = o["Section"].astype(str).values[m]; xy = np.asarray(a.obsm["X_spatial_raw"])[m]; t = X.sum(1); R = dict(cells=int(m.sum()), genes=int(g.sum()), donors=len(set(don)), sections=len(set(sec)), total_count_min=int(t.min()))
for name, sel in (("all analyzed cells", np.ones(len(X), bool)), (">=50 counts", t >= 50)):
    Z = X[sel]; _, c = np.unique(Z, axis=0, return_counts=True); R[name] = dict(cells=int(len(Z)), distinct_vectors=int(len(c)), exact_pairs=int((c * (c - 1) // 2).sum()))
sel = t >= 50; Z = X[sel]; d = don[sel]; s_ = sec[sel]; R["projection_screen_>=50"] = {}
for seed in (0, 1, 1234, 42):
    v = np.round(Z @ np.random.default_rng(seed).normal(size=Z.shape[1]), 6); q = pd.DataFrame(dict(v=v, i=np.arange(len(v)))); q = q[q.v.duplicated(keep=False)]; p = q.merge(q, on="v"); p = p[p.i_x < p.i_y]; i, j = p.i_x.values, p.i_y.values
    R["projection_screen_>=50"][str(seed)] = dict(candidate_pairs=len(p), cross_donor=int((d[i] != d[j]).sum()), max_per_section_pair=int(pd.Series([tuple(sorted(k)) for k in zip(s_[i], s_[j])]).value_counts().max()), confirmed_identical=int((Z[i] == Z[j]).all(1).sum()), min_genes_differing=int((Z[i] != Z[j]).sum(1).min()), median_genes_differing=float(np.median((Z[i] != Z[j]).sum(1))))
H = np.round(X @ np.random.default_rng(0).normal(size=X.shape[1]), 6); R["inclusion_step_sc_cohort_line32"] = dict(removed=int(pd.DataFrame(dict(x=xy[:, 0], y=xy[:, 1], h=H)).duplicated().sum()), same_xy=int(pd.DataFrame(xy).duplicated().sum()), same_xy_and_exact_counts=int(pd.DataFrame(np.c_[xy, X]).duplicated().sum()))
R["file_sha256"] = hashlib.sha256(open(f, "rb").read()).hexdigest(); R["env"] = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__)
json.dump(R, open(out, "w"), indent=1, ensure_ascii=False); print(json.dumps(R, indent=1, ensure_ascii=False))
