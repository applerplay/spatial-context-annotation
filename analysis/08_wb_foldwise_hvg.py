# -*- coding: utf-8 -*-
"""
95. 全鼠图谱: 训练折内选基因的敏感性分析 (2026-11-30 添加; 原分析 06 / 08 / 12 不改)

背景 (11-30 核实): 原分析的表达特征是
  06 号: 四张切片合并的 40 万点工作集 (每片 10 万), 按全基因 1e4 归一化 + log1p 后的逐基因方差取前 2,000 个 HVG
        (只用表达, 未用标签, 在分折之前);
  08 号: 缓存 cache_work_hvg.npz = 原始计数取这 2,000 列, 在 2,000 列内归一到 1e4 再 log1p;
  12 号: 每折在训练点上拟合 StandardScaler + PCA(50, random_state=0)。
本脚本把选基因移入每个训练折, 其余一切固定, 单独评估这一预处理变化的影响:
  * 固定: 4 个留一切片折、训练点与评估点 (按 12 号的 default_rng(1000 + 折号) 重新抽取, 并逐点核对
    preds/meta_Subregion_<切片>.npz 的评估点 ID)、类别编码、种子 0/1/2、模型结构与训练设置、
    随机图 (default_rng(777 + 折号), 与 12 号逐边相同)、邻域定义 (94 号的完整切片纯度);
  * 改变 (新协议): 原始计数按全部基因归一到 1e4 + log1p; 每折只在三张训练切片的训练点上用
    Seurat 方法选 2,000 个 HVG (与 DLPFC 共用 dlpfc_common.hvg_idx); 在训练点上拟合 StandardScaler + PCA(100)。
模型 (Subregion):
  mlp        无图 MLP
  sage       真实训练图 + 真实测试图
  sage_shuf  12 号的随机图: 训练图与测试图都随机 (每条边两端独立均匀抽取后补反向边) —— 与原分析逐项可比
  sage_rand  统一的完全随机训练图 (dlpfc_common.e_rand, 与 DLPFC / 乳腺癌 / 脊髓相同) + 真实测试图 —— 供 Fig 5
另外在启动时按 06 号的做法重算一次 HVG, 核对与 06_splits.npz 中保存的 2,000 个基因完全相同 (原流程的可复现性检查)。

输出 (OUT_DIR, 默认 /mnt/e/whole_body/outputs; 已有的汇总文件不覆盖, 改加时间戳):
  95_wb_results.csv        逐折 × 模型 × 种子 (列同 12_results.csv, 可续跑)
  preds_95/                逐点预测 pred_Subregion_<切片>_<模型>_<种子>.npy
  95_wb_hvg_overlap.csv    每折新 HVG 与原 2,000 个基因的重叠;  95_wb_hvg_<切片>.txt
  95_wb_eval.csv           两种协议 × 切片 × 模型 × 种子: bAcc、低纯度点占比、低纯度点上的错误占比、逐纯度箱 acc / bAcc
  95_wb_summary.csv        两种协议 × 模型: 均值 ± 标准差 (切片 × 种子), 错误占比均值, 逐切片均值
  95_wb_paired.csv         逐切片配对差 (种子先平均): 真图 − MLP、真图 − 随机图 (两种随机图)、新 − 原
运行 (spatial_diff, GPU; 约 1 h):  python 95_wholebody_foldwise_hvg.py
可选: ONLY_SUMMARY=1 (只重算汇总)  SMOKE=1 (小规模冒烟测试, 写到 OUT_DIR/_smoke95/)
"""
import os, sys, time, csv, gc, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
if os.environ.get("CONDA_DEFAULT_ENV") not in ("spatial_diff", "spatial_diff_reconstruct") and os.environ.get("ALLOW_ENV") != "1":   # 12-02: 也接受重建环境
    sys.exit(f"请在 spatial_diff 环境中运行 (当前: {os.environ.get('CONDA_DEFAULT_ENV')}); 结果依赖 numpy / pandas / scanpy / sklearn 的版本, "
             "须与原分析相同。测试时可设 ALLOW_ENV=1")

SMOKE = os.environ.get("SMOKE") == "1"
OUT0 = os.environ.get("OUT_DIR", "/mnt/e/whole_body/outputs")
OUT = os.path.join(OUT0, "_smoke95") if SMOKE else OUT0
H5AD = os.environ.get("H5AD", "/mnt/e/whole_body/data/GSE248904_All_Samples.h5ad")
PRED_OLD = os.path.join(OUT0, "preds"); PRED = os.path.join(OUT, "preds_95")
os.makedirs(PRED, exist_ok=True)
RES_CSV = os.path.join(OUT, "95_wb_results.csv")
ONLY_SUMMARY = os.environ.get("ONLY_SUMMARY") == "1"

SAMPLES = ["CTRL_1", "CTRL_2", "LPS_1", "LPS_2"]
SEEDS = [0, 1, 2]
PER_SEC = int(os.environ.get("PER_SEC", "60000")); HID = 128; K = 15
MAXEP = int(os.environ.get("MAXEP", "200")); PATIENCE = 30; LR = 0.01; WD = 5e-4
HVG_N = 2000; NPC = 100; CHUNK = 200000
MODELS = ["mlp", "sage", "sage_shuf", "sage_rand"]
OLD_MODELS = ["mlp", "sage", "sage_shuf"]
EDGES = [0, 0.5, 0.7, 0.85, 0.95, 1.0001]; BLAB = ["<.5", ".5-.7", ".7-.85", ".85-.95", ">.95"]
TASK = "Subregion"
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import balanced_accuracy_score as BA, accuracy_score as AC, f1_score as F1


def out_path(name):
    """汇总文件: 已存在则加时间戳, 不覆盖。"""
    p = os.path.join(OUT, name)
    if os.path.exists(p): p = p.replace(".csv", f"_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    return p


# ===================== 数据 (与 06 / 12 相同的点) =====================
import anndata as ad
A = ad.read_h5ad(H5AD, backed="r"); N = A.n_obs; obs = A.obs
sample = obs["Sample"].astype(str).values
subreg = obs["Subregion"].astype(str).values
coords = np.column_stack([obs["x_scaled_image"].values, obs["y_scaled_image"].values]).astype(np.float64)
Z = np.load(os.path.join(OUT0, "06_splits.npz"), allow_pickle=True)
work_idx = Z["work_idx"]; gids = Z["gids"]; hvg_orig = Z["hvg"]
assert np.array_equal(gids, np.sort(work_idx))
def frows(g): return np.searchsorted(gids, g)
def valid_idx(idx): return idx[~np.isin(subreg[idx], ["Other", "nan", "None", "", "Skin_other"])]   # 同 12 号


def fold_nodes(fi, evsec):
    """按 12 号的顺序与种子重新抽取训练点 / 评估点。"""
    trsecs = [s for s in SAMPLES if s != evsec]
    srng = np.random.default_rng(1000 + fi)
    def samp(sec):
        c = valid_idx(work_idx[sample[work_idx] == sec])
        return np.sort(srng.choice(c, min(PER_SEC, len(c)), replace=False))
    tr_nodes = {s: samp(s) for s in trsecs}; ev_nodes = samp(evsec)
    le = LabelEncoder().fit(np.concatenate([subreg[tr_nodes[s]] for s in trsecs]))
    ev_nodes = ev_nodes[np.isin(subreg[ev_nodes], le.classes_)]
    return trsecs, tr_nodes, ev_nodes, le


# ===================== 图 (12 号的函数, 原样) =====================
def knn_edges(xy, k=K):
    nnk = NearestNeighbors(n_neighbors=k + 1, algorithm="kd_tree").fit(xy); _, idx = nnk.kneighbors(xy)
    src = np.repeat(np.arange(len(xy)), k); dst = idx[:, 1:].reshape(-1)
    return np.vstack([np.concatenate([src, dst]), np.concatenate([dst, src])])
def build_graph(sections_nodes, mode="real", rng=None):
    eis = []; off = 0
    for nodes in sections_nodes:
        n = len(nodes)
        if mode == "real": e = knn_edges(coords[nodes])
        else:
            src = rng.integers(0, n, size=n * K); dst = rng.integers(0, n, size=n * K)
            e = np.vstack([np.concatenate([src, dst]), np.concatenate([dst, src])])
        eis.append(e + off); off += n
    return np.concatenate(eis, axis=1)


# ===================== 训练 =====================
if not ONLY_SUMMARY:
    import torch, torch.nn as nn, torch.nn.functional as F
    from torch_geometric.nn import SAGEConv
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    log("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "", "| OUT", OUT)

    class Net(nn.Module):                       # 12 号 Net 的 mlp / sage 分支, 原样
        def __init__(self, kind, ind, ncls):
            super().__init__(); self.kind = kind; self.dp = nn.Dropout(0.3)
            if kind == "mlp": self.a = nn.Linear(ind, HID); self.b = nn.Linear(HID, HID)
            else: self.a = SAGEConv(ind, HID); self.b = SAGEConv(HID, HID)
            self.o = nn.Linear(HID, ncls)
        def forward(self, x, ei):
            if self.kind == "mlp": h = F.relu(self.a(x)); h = self.dp(h); h = F.relu(self.b(h))
            else: h = F.relu(self.a(x, ei)); h = self.dp(h); h = F.relu(self.b(h, ei))
            return self.o(h)

    def train_one(model_kind, Xtr, Xev, eit, eie, ytr, NCLS, cw, seed):   # 12 号 train_one, 原样 (去掉坐标分支)
        torch.manual_seed(seed); np.random.seed(seed)
        xt = torch.tensor(Xtr, dtype=torch.float32).to(DEV); xe = torch.tensor(Xev, dtype=torch.float32).to(DEV)
        eit_t = torch.tensor(eit, dtype=torch.long).to(DEV) if eit is not None else None
        eie_t = torch.tensor(eie, dtype=torch.long).to(DEV) if eie is not None else None
        ytr_t = torch.tensor(ytr, dtype=torch.long).to(DEV)
        rng = np.random.default_rng(seed); perm = rng.permutation(len(ytr))
        vm = np.zeros(len(ytr), bool); vm[perm[:int(0.15 * len(ytr))]] = True
        tm_t = torch.tensor(~vm).to(DEV)
        m = Net("mlp" if model_kind == "mlp" else "sage", Xtr.shape[1], NCLS).to(DEV)
        opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD)
        best = -1; bs = None; bad = 0; ep = 0
        for ep in range(1, MAXEP + 1):
            m.train(); opt.zero_grad()
            out = m(xt, eit_t); F.cross_entropy(out[tm_t], ytr_t[tm_t], weight=cw).backward(); opt.step()
            m.eval()
            with torch.no_grad(): vp = m(xt, eit_t).argmax(1).cpu().numpy()[vm]
            v = BA(ytr[vm], vp)
            if v > best: best = v; bs = {k: vv.cpu().clone() for k, vv in m.state_dict().items()}; bad = 0
            else: bad += 1
            if bad >= PATIENCE: break
        m.load_state_dict(bs); m.eval()
        with torch.no_grad(): pred = m(xe, eie_t).argmax(1).cpu().numpy()
        del xt, xe, eit_t, eie_t, ytr_t
        if DEV == "cuda": torch.cuda.empty_cache()
        return pred, ep

    done = set()
    if os.path.exists(RES_CSV):
        for r in csv.DictReader(open(RES_CSV)): done.add((r["fold"], r["model"], r["seed"]))
        log(f"已完成 {len(done)} 条, 将跳过")
    def csv_append(row):
        new = not os.path.exists(RES_CSV)
        with open(RES_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["task", "fold", "model", "seed", "n_train", "n_eval", "n_class", "n_hvg",
                                              "hvg_overlap_orig", "balanced_acc", "accuracy", "weighted_f1", "epochs", "sec"])
            if new: w.writeheader()
            w.writerow(row)

    # ---- 工作集全基因表达 (06 号的流式归一化, 原样) ----
    def norm_log(Xc, target=1e4):
        Xc = Xc.tocsr().astype(np.float32)
        c = np.asarray(Xc.sum(1)).ravel(); c[c == 0] = 1
        Xc = Xc.multiply((target / c)[:, None]).tocsr()
        Xc.data = np.log1p(Xc.data)
        return Xc
    log("流式读取工作集 (全部基因, 1e4 + log1p) ...")
    keep = np.zeros(N, bool); keep[work_idx] = True; blocks = []; t0 = time.time()
    for s in range(0, N, CHUNK):
        e = min(s + CHUNK, N); m = keep[s:e]
        if not m.any(): continue
        blocks.append(norm_log(A.X[s:e])[m])
    Xwork = sp.vstack(blocks).tocsr(); del blocks; gc.collect()
    log(f"Xwork {Xwork.shape} ({time.time() - t0:.0f} s)")

    # ---- 核对原 HVG (06 号第 4 步, 原样) ----
    mean = np.asarray(Xwork.mean(0)).ravel(); sqmean = np.asarray(Xwork.multiply(Xwork).mean(0)).ravel()
    var = np.maximum(sqmean - mean ** 2, 0); cand = np.where(mean > 0)[0]
    hvg_re = np.sort(cand[np.argsort(var[cand])[::-1][:HVG_N]])
    same = np.array_equal(hvg_re, hvg_orig)
    log(f"原 HVG 复核: 按 06 号做法 (四张切片合并, 方差排序) 重算的 2,000 个基因与 06_splits.npz {'完全相同' if same else '不同!'}")
    if not same and not SMOKE: sys.exit("原 HVG 无法复现, 请先检查 06_splits.npz 与 h5ad")
    del mean, sqmean, var

    ov_rows = []
    for fi, evsec in enumerate(SAMPLES):
        trsecs, tr_nodes, ev_nodes, le = fold_nodes(fi, evsec)
        meta = np.load(os.path.join(PRED_OLD, f"meta_{TASK}_{evsec}.npz"), allow_pickle=True)
        if not SMOKE:
            assert np.array_equal(meta["ev_nodes"], ev_nodes), f"{evsec}: 评估点与 12 号不同"
            assert list(meta["classes"]) == list(le.classes_), f"{evsec}: 类别与 12 号不同"
        NCLS = len(le.classes_)
        ytr = le.transform(np.concatenate([subreg[tr_nodes[s]] for s in trsecs])); yev = le.transform(subreg[ev_nodes])
        pending = [(mm, sd) for mm in MODELS for sd in SEEDS if (evsec, mm, str(sd)) not in done]
        if not pending: continue
        log(f"\n===== fold eval={evsec}: 训练 {len(ytr):,} 点, 评估 {len(yev):,} 点, {NCLS} 类; 待办 {len(pending)} 项 =====")
        # ---- 特征: 训练折内 Seurat HVG + StandardScaler + PCA(100) ----
        tr_all = np.concatenate([tr_nodes[s] for s in trsecs])
        Xtr_sp = Xwork[frows(tr_all)]
        hv = C.hvg_idx(Xtr_sp, HVG_N)
        ov = len(np.intersect1d(hv, hvg_orig)); ov_rows.append(dict(fold=evsec, n_hvg=len(hv), overlap_with_orig=ov))
        np.savetxt(os.path.join(OUT, f"95_wb_hvg_{evsec}.txt"), np.array(A.var_names)[hv], fmt="%s")
        log(f"  训练折 HVG {len(hv)} 个, 与原 2,000 个重叠 {ov}")
        Xtr_raw = Xtr_sp[:, hv].toarray(); del Xtr_sp
        scl = StandardScaler().fit(Xtr_raw); pca = PCA(n_components=NPC, random_state=0).fit(scl.transform(Xtr_raw))
        Xtr = pca.transform(scl.transform(Xtr_raw)).astype(np.float32); del Xtr_raw
        Xev = pca.transform(scl.transform(Xwork[frows(ev_nodes)][:, hv].toarray())).astype(np.float32)
        # ---- 图 ----
        grng = np.random.default_rng(777 + fi)                     # 与 12 号相同的顺序与种子
        EItr = build_graph([tr_nodes[s] for s in trsecs], "real"); EIev = build_graph([ev_nodes], "real")
        EItr_s = build_graph([tr_nodes[s] for s in trsecs], "shuf", grng); EIev_s = build_graph([ev_nodes], "shuf", grng)
        cnt = np.bincount(ytr, minlength=NCLS).astype(np.float32); cnt[cnt == 0] = 1
        cw = torch.tensor(cnt.sum() / (NCLS * cnt), dtype=torch.float32).to(DEV)
        for mm, sd in pending:
            t0 = time.time()
            if mm == "mlp": eit = eie = None
            elif mm == "sage": eit, eie = EItr, EIev
            elif mm == "sage_shuf": eit, eie = EItr_s, EIev_s
            else: eit, eie = C.block_edges([coords[tr_nodes[s]] for s in trsecs], "rand", sd), EIev   # 统一规则
            pred, ep = train_one(mm, Xtr, Xev, eit, eie, ytr, NCLS, cw, sd)
            ba = BA(yev, pred); ac = AC(yev, pred); wf = F1(yev, pred, average="weighted")
            np.save(os.path.join(PRED, f"pred_{TASK}_{evsec}_{mm}_{sd}.npy"), pred.astype(np.int16))
            csv_append(dict(task=TASK, fold=evsec, model=mm, seed=sd, n_train=len(ytr), n_eval=len(yev), n_class=NCLS,
                            n_hvg=len(hv), hvg_overlap_orig=ov, balanced_acc=round(ba, 4), accuracy=round(ac, 4),
                            weighted_f1=round(wf, 4), epochs=ep, sec=round(time.time() - t0, 1)))
            log(f"  {mm:10s} seed={sd} bAcc={ba:.3f} acc={ac:.3f} ({time.time() - t0:.0f}s, {ep} ep)")
        del Xtr, Xev; gc.collect()
    if ov_rows: pd.DataFrame(ov_rows).to_csv(out_path("95_wb_hvg_overlap.csv"), index=False)
    del Xwork; gc.collect()

# ===================== 汇总: 两种协议并列 =====================
log("\n汇总 (原协议 = preds/, 新协议 = preds_95/; 邻域纯度 = 94 号完整切片定义)")
rows = []
for evsec in SAMPLES:
    meta = np.load(os.path.join(PRED_OLD, f"meta_{TASK}_{evsec}.npz"), allow_pickle=True)
    zf = np.load(os.path.join(OUT0, f"94_wb_purity_all_{evsec}.npz"))
    assert np.array_equal(zf["ev_nodes"], meta["ev_nodes"])
    yev = meta["yev"]; pur = zf["purity_full"]; low = pur < 0.85
    for proto, pdir, models in (("original", PRED_OLD, OLD_MODELS), ("foldwise_hvg", PRED, MODELS)):
        for mm in models:
            for sd in SEEDS:
                fp = os.path.join(pdir, f"pred_{TASK}_{evsec}_{mm}_{sd}.npy")
                if not os.path.exists(fp): continue
                p = np.load(fp).astype(int); err = p != yev
                r = dict(protocol=proto, section=evsec, model=mm, seed=sd, n=len(yev), bAcc=BA(yev, p), acc=1 - err.mean(),
                         low_frac=low.mean(), err_frac_low=err[low].sum() / max(err.sum(), 1),
                         acc_low=1 - err[low].mean(), acc_core=1 - err[~low].mean())
                for i, b in enumerate(BLAB):
                    mb = (pur >= EDGES[i]) & (pur < EDGES[i + 1])
                    r[f"n_{b}"] = int(mb.sum())
                    r[f"acc_{b}"] = 1 - err[mb].mean() if mb.any() else np.nan
                    r[f"bacc_{b}"] = BA(yev[mb], p[mb]) if mb.any() else np.nan
                rows.append(r)
E = pd.DataFrame(rows)
if E.empty: sys.exit("没有可汇总的预测")
E.to_csv(out_path("95_wb_eval.csv"), index=False)

# 原协议的复核: 与 12_results.csv / 94 号错误占比一致
if not SMOKE:
    T = pd.read_csv(os.path.join(OUT0, "12_results.csv")); T = T[(T.task == TASK) & T.model.isin(OLD_MODELS)]
    T = T.assign(seed=T.seed.astype(int)).set_index(["fold", "model", "seed"]).balanced_acc
    o = E[E.protocol == "original"].set_index(["section", "model", "seed"]).bAcc
    d = (o - T.reindex(o.index).values).abs().max()
    log(f"原协议 bAcc 与 12_results.csv 的最大差 {d:.5f} (12 号保留 4 位小数)")
    E94 = pd.read_csv(os.path.join(OUT0, "94_wb_purity_fullres_errorconc_all.csv"))
    e94 = E94[(E94.definition == "full") & (E94.model == "sage")].err_frac.mean()
    log(f"原协议 GraphSAGE 低纯度错误占比 {E[(E.protocol == 'original') & (E.model == 'sage')].err_frac_low.mean():.4f} (94 号: {e94:.4f})")

S = []
for (proto, mm), g in E.groupby(["protocol", "model"]):
    row = dict(protocol=proto, model=mm, n_runs=len(g), bAcc_mean=g.bAcc.mean(), bAcc_sd=g.bAcc.std(ddof=1),
               acc_mean=g.acc.mean(), low_frac=g.groupby("section").low_frac.first().mean(),
               err_frac_low_mean=g.err_frac_low.mean(), acc_low=g.acc_low.mean(), acc_core=g.acc_core.mean())
    for b in BLAB: row[f"bacc_{b}"] = g[f"bacc_{b}"].mean(); row[f"acc_{b}"] = g[f"acc_{b}"].mean()
    for sec, gs in g.groupby("section"):
        row[f"bAcc_{sec}"] = gs.bAcc.mean(); row[f"err_frac_low_{sec}"] = gs.err_frac_low.mean()
    S.append(row)
S = pd.DataFrame(S); S.to_csv(out_path("95_wb_summary.csv"), index=False)

sec_mean = E.groupby(["protocol", "model", "section"]).bAcc.mean()
sec_err = E.groupby(["protocol", "model", "section"]).err_frac_low.mean()
pairs = [("foldwise_hvg", "sage", "foldwise_hvg", "mlp", "real − MLP"),
         ("foldwise_hvg", "sage", "foldwise_hvg", "sage_shuf", "real − random graph at train and test (as in 12)"),
         ("foldwise_hvg", "sage", "foldwise_hvg", "sage_rand", "real − fully random training graph, real test graph (Fig 5 rule)"),
         ("original", "sage", "original", "mlp", "real − MLP"),
         ("original", "sage", "original", "sage_shuf", "real − random graph at train and test (as in 12)")]
pairs += [("foldwise_hvg", m, "original", m, f"fold-wise HVG − original ({m})") for m in OLD_MODELS]
P = []
for pa, ma, pb, mb, name in pairs:
    try: a = sec_mean.loc[(pa, ma)]; b = sec_mean.loc[(pb, mb)]
    except KeyError: continue
    secs = sorted(set(a.index) & set(b.index)); d = (a[secs] - b[secs]).values
    s = C.paired_summary(d); s.update(comparison=name if name.startswith("fold-wise") else f"[{pa}] {name}", protocol_a=pa, model_a=ma, protocol_b=pb, model_b=mb,
                                      per_section=";".join(f"{x}:{v:+.4f}" for x, v in zip(secs, d)))
    P.append(s)
for m in ["sage"]:
    try: a = sec_err.loc[("foldwise_hvg", m)]; b = sec_err.loc[("original", m)]
    except KeyError: continue
    secs = sorted(set(a.index) & set(b.index)); d = (a[secs] - b[secs]).values
    s = C.paired_summary(d); s.update(comparison=f"error share at low purity: fold-wise HVG − original ({m})",
                                      per_section=";".join(f"{x}:{v:+.4f}" for x, v in zip(secs, d)))
    P.append(s)
P = pd.DataFrame(P); P.to_csv(out_path("95_wb_paired.csv"), index=False)

pd.set_option("display.width", 220)
print("\n" + "=" * 100); print("95 号: 两种预处理协议并列 (Subregion; 4 张留出切片 × 3 种子)"); print("=" * 100)
print(S[["protocol", "model", "n_runs", "bAcc_mean", "bAcc_sd", "low_frac", "err_frac_low_mean", "acc_low", "acc_core"]]
      .round(4).to_string(index=False))
print("\n逐切片 GraphSAGE: bAcc / 低纯度点上的错误占比")
print(S[S.model == "sage"][["protocol"] + [c for c in S.columns if c.startswith(("bAcc_C", "bAcc_L", "err_frac_low_C", "err_frac_low_L"))]]
      .round(4).to_string(index=False))
print("\n逐切片配对差 (n = 4 张切片; 双侧精确检验最小可达 p = 0.125, 只报告方向与效应量)")
for _, r in P.iterrows():
    print(f"  {r['comparison']:70s} Δ={r['mean_diff']:+.4f} 正向 {r['n_positive']}/{r['n']}  [{r['per_section']}]")
print(f"\n[已存] {OUT}/95_wb_*.csv")
