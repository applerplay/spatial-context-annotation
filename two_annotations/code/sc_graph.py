# -*- coding: utf-8 -*-
"""python sc_graph.py <layer|subclass>   图对照 (GPU)。两个任务的预检都锁定之后才会运行。
模型与训练 = dlpfc_common.train_sage (论文各队列所用, 不改); 10 折按供体分组, 与预检同一划分; 种子 0,1,2; 训练图 real / strict / rand 与同骨架 MLP; 测试图恒为真实图。
每折每个种子存一次, 中断后重跑会接着做。每个细胞的预测也存下来, 供 "非兴奋性细胞" 的次要分析使用。"""
import sys, os, time, hashlib, numpy as np, pandas as pd, scipy.sparse as sp
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "precheck"), os.environ.get("SCRIPTS", os.path.join(H, "..", "..", "..", "scripts"))]
import dlpfc_common as C, sc_cohort as S0
from spatial_precheck import bacc, groups
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
task = sys.argv[1]; R = os.environ.get("SC_OUT", os.path.join(H, "..", "..", "results", "precheck_sc"))
for t in ("layer", "subclass"):
    f = f"{R}/{t}_precheck.json"
    if not os.path.exists(f) or hashlib.sha256(open(f, "rb").read()).hexdigest() != open(f + ".sha256").read().split()[0]: sys.exit(f"{t} 的预检结果未锁定或已改动, 拒绝训练图模型")
log = lambda *a: print(f"[{time.strftime('%m-%d %H:%M:%S')}]", *a, flush=True); S, k, usable = S0.load(task, log)
if not usable: sys.exit("该队列无法评价")
cache = {}
def edges(coo, g, seed=0):
    key = (g, 0 if g == "real" else seed, len(coo), float(coo[:, 0].sum()), float(coo[:, 1].sum()))
    if key not in cache: cache[key] = {"real": lambda: C.e_real(coo, k), "strict": lambda: C.e_strict_degpres(coo, k, seed), "rand": lambda: C.e_rand(coo, k, seed)}[g]()
    return cache[key]
C.edges_for = edges; D = f"{R}/{task}_graph_parts"; os.makedirs(D, exist_ok=True); log("device", C.device())
for fi, held in enumerate(groups({s["unit"] for s in S}, 10)):
    todo = [s for s in (0, 1, 2) if not os.path.exists(f"{D}/f{fi}_s{s}.csv")]
    if not todo: continue
    tr = [s for s in S if s["unit"] not in held]; te = [s for s in S if s["unit"] in held]
    X = sp.vstack([s["X"] for s in tr]).toarray(); sc = StandardScaler().fit(X); pc = PCA(S0.NPC, random_state=C.SEED).fit(sc.transform(X)); pj = lambda M: pc.transform(sc.transform(M.toarray())).astype(np.float32); del X
    le = LabelEncoder().fit(np.concatenate([s["y"] for s in tr])); y = le.transform(np.concatenate([s["y"] for s in tr])); E = pj(sp.vstack([s["X"] for s in tr])); co = [s["xy"] for s in tr]; Z = [pj(s["X"]) for s in te]
    for seed in todo:
        rows, pred = [], []
        for g in ("real", "strict", "rand", "mlp"):
            t0 = time.time(); m = C.train_sage(E, co, y, len(le.classes_), seed, "real" if g == "mlp" else g, arch="mlp" if g == "mlp" else "sage")
            for s, z in zip(te, Z):
                p = le.classes_[C.sage_proba(m, z, s["xy"]).argmax(1)]; ok = np.isin(s["y"], le.classes_); e = np.char.find(np.char.lower(s["cls"].astype(str)), "glutamatergic") >= 0
                r = dict(task=task, unit=s["unit"], section=s["name"], graph=g, seed=seed, n=int(ok.sum()), bAcc=bacc(s["y"][ok], p[ok]))
                for nm, q in (("exc", ok & e), ("nonexc", ok & ~e)): r["bAcc_" + nm] = bacc(s["y"][q], p[q]) if q.sum() >= 30 else np.nan; r["n_" + nm] = int(q.sum())
                rows.append(r); pred.append(pd.DataFrame(dict(cell=s["cell"], section=s["name"], graph=g, y=s["y"], pred=p)))
            log(f"折 {fi} 种子 {seed} {g}: {np.mean([r['bAcc'] for r in rows if r['graph'] == g]):.4f}  {time.time() - t0:.0f}s"); del m
        pd.concat(pred).to_csv(f"{D}/f{fi}_s{seed}_pred.csv.gz", index=False); T = pd.DataFrame(rows); T.to_csv(f"{D}/_tmp.csv", index=False); os.replace(f"{D}/_tmp.csv", f"{D}/f{fi}_s{seed}.csv")
import glob
T = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{D}/f*_s?.csv"))]); T.to_csv(f"{R}/{task}_graph_runs.csv", index=False); log("完成", len(T), "行")
