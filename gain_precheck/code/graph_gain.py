# -*- coding: utf-8 -*-
"""全盲队列的图模型 (GPU, spatial_diff):  python graph_gain.py <her2|crc>
只有该队列的预检结果已锁定 (json 与 sha256 相符) 才会运行。模型与训练 = dlpfc_common.train_sage (脊髓/皮层所用), 3 个种子;
训练图 real / strict / rand, 测试图恒为真实图; 另跑同骨架 MLP。按患者留一。"""
import sys, os, json, time, hashlib, numpy as np, pandas as pd, scipy.sparse as sp
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, os.environ.get("SCRIPTS", os.path.join(H, "..", "..", "..", "scripts")))
import cohorts as CH, dlpfc_common as C
from spatial_precheck import bacc, cell_weights
name = sys.argv[1]; R = os.environ.get("PC_OUT", os.path.join(H, "..", "..", "results", "precheck_blind")); f = f"{R}/{name}_precheck.json"
if not os.path.exists(f) or hashlib.sha256(open(f, "rb").read()).hexdigest() != open(f + ".sha256").read().split()[0]: sys.exit("预检结果未锁定或已改动, 拒绝训练图模型")
log = lambda *a: print(f"[{time.strftime('%m-%d %H:%M:%S')}]", *a, flush=True)
S, k, usable = CH.load(name, log)
if not usable: sys.exit("该队列无法评价")
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
def edges(coo, g, seed=0):
    return {"real": lambda: C.e_real(coo, k), "strict": lambda: C.e_strict_degpres(coo, k, seed), "rand": lambda: C.e_rand(coo, k, seed)}[g]()
C.edges_for = edges                       # 与 85 号相同的做法: 让 k 生效
log("device", C.device()); rows = []; out = f"{R}/{name}_graph_runs.csv"
if os.path.exists(out): sys.exit(f"{out} 已存在, 不覆盖")
for u in sorted({s["unit"] for s in S}):
    tr = [s for s in S if s["unit"] != u]; te = [s for s in S if s["unit"] == u]
    X = sp.vstack([s["X"] for s in tr]).tocsr(); hv = C.hvg_idx(X); D = X[:, hv].toarray(); sc = StandardScaler().fit(D); pc = PCA(100, random_state=C.SEED).fit(sc.transform(D))
    pj = lambda M: pc.transform(sc.transform(M[:, hv].toarray())).astype(np.float32)
    yr = np.concatenate([s["y"] for s in tr]).astype(str); le = LabelEncoder().fit(yr); E, y, co = pj(X), le.transform(yr), [s["xy"] for s in tr]
    for seed in (0, 1, 2):
        for g in ("real", "strict", "rand", "mlp"):
            m = C.train_sage(E, co, y, len(le.classes_), seed, arch="mlp") if g == "mlp" else C.train_sage(E, co, y, len(le.classes_), seed, g)
            for s in te:
                p = C.sage_proba(m, pj(s["X"]), s["xy"]).argmax(1); t = s["y"].astype(str); ok = np.isin(t, le.classes_)
                if ok.any(): rows.append(dict(cohort=name, unit=u, section=s["name"], graph=g, seed=seed, n=int(ok.sum()), bAcc=bacc(t[ok], le.classes_[p][ok])))
    log(u, pd.DataFrame(rows).query("unit == @u").groupby("graph").bAcc.mean().round(4).to_dict())
T = pd.DataFrame(rows); T.to_csv(out, index=False)
M = T.groupby(["unit", "section", "graph"]).bAcc.mean().groupby(["unit", "graph"]).mean().unstack(); M.to_csv(f"{R}/{name}_graph_perunit.csv"); print(M.round(4).to_string())
for b in ("strict", "rand", "mlp"):
    d = M["real"] - M[b]; print(f"real - {b}: {d.mean():+.4f} (SE {d.std(ddof=1) / len(d) ** .5:.4f}), 正向 {(d > 0).sum()}/{len(d)}")
