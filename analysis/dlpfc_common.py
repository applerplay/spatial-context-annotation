"""
dlpfc_common.py — 75/76/76b 共享的数据加载、折叠构建、模型与统计工具。

协议(与 55b/44b/56b 完全一致):
  * leave-one-INDIVIDUAL-out: 3 折, 每折留出一个个体的全部 4 张切片
  * HVG(2000, seurat) / StandardScaler / PCA(100) 只在训练个体上拟合, 再应用到测试个体
  * 训练图: 每张训练切片各自建 kNN(k=15), 块对角拼接, 从不跨切片连边
  * 测试图: 测试切片始终使用其真实空间图
  * 类平衡交叉熵, Adam lr=0.01 wd=5e-4, 15% 验证集早停(patience 30, 监控 balanced acc)

torch / torch_geometric 只在函数内部导入, 因此本模块也能在没有 torch_geometric 的环境
(例如专门跑 scANVI 的 scvi_env)里被 import。
"""
import os, time
import numpy as np, pandas as pd, scipy.sparse as sp

DLPFC = "/mnt/e/spatial_diff/dataset/DLPFC"
OUT   = "/mnt/e/whole_body/outputs"
FEAT  = os.path.join(OUT, "dlpfc_uni")
SUBJECTS = {"subj1": ["151507", "151508", "151509", "151510"],
            "subj2": ["151669", "151670", "151671", "151672"],
            "subj3": ["151673", "151674", "151675", "151676"]}
ALL  = [s for v in SUBJECTS.values() for s in v]
SEC2SUBJ = {s: sj for sj, ss in SUBJECTS.items() for s in ss}
SEED = 42
K    = 15
EDGES = [0, 0.5, 0.7, 0.85, 0.95, 1.0001]
BLAB  = ["<.5", ".5-.7", ".7-.85", ".85-.95", ">.95"]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# ============================ 数据 ============================
def load_dlpfc(with_uni=False, with_counts=False):
    """返回 DATA[section] = dict(expr=log1p-normalized csr (共同基因), y, coo, [uni], [counts]), have"""
    import scanpy as sc
    DATA = {}
    for s in ALL:
        mc = os.path.join(FEAT, f"{s}_meta.csv")
        fc = os.path.join(FEAT, f"{s}_uni.npy")
        if not os.path.exists(mc) or (with_uni and not os.path.exists(fc)):
            log(f"  跳过 {s}: 缺 meta 或 uni 文件"); continue
        df = pd.read_csv(mc)
        ad = sc.read_10x_h5(os.path.join(DLPFC, s, "filtered_feature_bc_matrix.h5"))
        ad.var_names_make_unique()
        ad.obs_names = [b.split("-")[0] for b in ad.obs_names]
        bc = [b.split("-")[0] for b in df["barcode"]]
        sset = set(ad.obs_names)
        mask = np.array([b in sset for b in bc])
        ad = ad[[b for b in bc if b in sset]].copy()
        counts = ad.X.tocsr().astype(np.float32) if with_counts else None
        sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
        d = dict(ad=ad, y=df["layer_guess_reordered"].values[mask].astype(object),
                 coo=df[["pxl_row", "pxl_col"]].values.astype(float)[mask],
                 meta_idx=np.where(mask)[0])          # 保留下来的 spot 在 {s}_meta.csv 中的行号
        if with_uni:
            d["uni"] = np.load(fc)[mask].astype(np.float32)
        if with_counts:
            d["counts_full"] = counts
        DATA[s] = d
    have = [s for s in ALL if s in DATA]
    common = set(DATA[have[0]]["ad"].var_names)
    for s in have[1:]:
        common &= set(DATA[s]["ad"].var_names)
    common = sorted(common)
    for s in have:
        ad = DATA[s]["ad"]
        gidx = ad.var_names.get_indexer(common)
        DATA[s]["expr"] = ad.X.tocsr()[:, gidx].astype(np.float32)
        if with_counts:
            DATA[s]["counts"] = DATA[s].pop("counts_full")[:, gidx]
        # 去掉 NaN 标签的 spot(若有)
        ok = pd.notna(DATA[s]["y"])
        if not ok.all():
            for key in ["expr", "y", "coo", "uni", "counts", "meta_idx"]:
                if key in DATA[s]:
                    DATA[s][key] = DATA[s][key][ok]
        del DATA[s]["ad"]
    log(f"载入 {len(have)} 张切片, 共同基因 {len(common)}")
    return DATA, have


def hvg_idx(Xsp, n=2000):
    import scanpy as sc, anndata as adlib
    a = adlib.AnnData(X=Xsp.copy())
    sc.pp.highly_variable_genes(a, n_top_genes=n, flavor="seurat")
    return np.where(a.var["highly_variable"].values)[0]


def purity(coo, Y, k=K):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(coo))).fit(coo)
    _, ni = nn.kneighbors(coo)
    return (Y[ni[:, 1:]] == Y[:, None]).mean(1)


def build_fold(DATA, have, held, with_uni=False, deindiv=False, npc=100):
    """按个体留出的一折。所有预处理只在训练个体上拟合。
    deindiv=True: 训练特征按个体去中心  x' = x - mu_ind + mu_train (HVG 表达空间);
                  测试端返回两份: legit(不去中心, 等价恒等变换) 与 oracle(用测试个体自身均值)。"""
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.decomposition import PCA
    tes = [s for s in SUBJECTS[held] if s in DATA]
    trs = [s for s in have if s not in tes]
    Xtr_sp = sp.vstack([DATA[s]["expr"] for s in trs]).tocsr()
    hv = hvg_idx(Xtr_sp)
    Etr = Xtr_sp[:, hv].toarray()
    ytr_raw = np.concatenate([DATA[s]["y"] for s in trs])
    le = LabelEncoder().fit(ytr_raw)
    ytr = le.transform(ytr_raw)
    lens = [DATA[s]["expr"].shape[0] for s in trs]
    sec_tr = np.concatenate([[s] * n for s, n in zip(trs, lens)])
    mu_train = Etr.mean(0)
    if deindiv:
        subj_tr = np.array([SEC2SUBJ[s] for s in sec_tr])
        for sj in np.unique(subj_tr):
            m = subj_tr == sj
            Etr[m] = Etr[m] - Etr[m].mean(0) + mu_train
    scaler = StandardScaler().fit(Etr)
    pca = PCA(npc, random_state=SEED).fit(scaler.transform(Etr))
    P = lambda X: pca.transform(scaler.transform(X)).astype(np.float32)
    fold = dict(held=held, trs=trs, tes=tes, hv=hv, classes=le.classes_, nc=len(le.classes_),
                Etr=P(Etr), ytr=ytr, sec_tr=sec_tr,
                trs_coo=[DATA[s]["coo"] for s in trs], te=[])
    if with_uni:
        Utr = np.vstack([DATA[s]["uni"] for s in trs])
        us = StandardScaler().fit(Utr)
        upca = PCA(npc, random_state=SEED).fit(us.transform(Utr))
        PU = lambda X: upca.transform(us.transform(X)).astype(np.float32)
        fold["Utr"] = PU(Utr)
    if deindiv:
        mu_test = sp.vstack([DATA[s]["expr"] for s in tes]).tocsr()[:, hv].toarray().mean(0)
    for s in tes:
        ke = np.isin(DATA[s]["y"], le.classes_)
        Xraw = DATA[s]["expr"][:, hv].toarray()[ke]
        y = le.transform(DATA[s]["y"][ke]); coo = DATA[s]["coo"][ke]
        b = dict(section=s, X=P(Xraw), y=y, coo=coo, pur=purity(coo, y), ke=ke)
        if deindiv:
            b["X_oracle"] = P(Xraw - mu_test + mu_train)
        if with_uni:
            b["U"] = PU(DATA[s]["uni"][ke])
        fold["te"].append(b)
    return fold


# ============================ 图 ============================
def e_real(xy, k=K):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(xy))).fit(xy)
    _, idx = nn.kneighbors(xy); idx = idx[:, 1:]
    n = len(xy); src = np.repeat(np.arange(n), idx.shape[1]); dst = idx.reshape(-1)
    return np.vstack([np.concatenate([src, dst]), np.concatenate([dst, src])])


def e_degpres(xy, k=K, seed=0):
    n = len(xy); rng = np.random.default_rng(seed); src = []; dst = []
    for i in range(n):
        cand = rng.choice(n - 1, k, replace=False); cand[cand >= i] += 1
        src.extend([i] * k); dst.extend(cand.tolist())
    return np.vstack([np.concatenate([src, dst]), np.concatenate([dst, src])])


def e_rand(xy, k=K, seed=0):
    n = len(xy); rng = np.random.default_rng(seed); m = n * k
    return np.vstack([np.concatenate([rng.integers(0, n, m), rng.integers(0, n, m)]),
                      np.concatenate([rng.integers(0, n, m), rng.integers(0, n, m)])])


def block_edges(coos, gtype="real", seed=0):
    eis = []; off = 0
    for coo in coos:
        e = edges_for(coo, gtype, seed)
        eis.append(e + off); off += len(coo)
    return np.concatenate(eis, 1)


def e_strict_degpres(xy, k=K, seed=0, swaps_per_edge=10):
    """严格保度随机化 (Maslov–Sneppen 双边交换)。
    以 e_real 实际使用的无向多重图为起点 (kNN 有向边视作无向边; 互为近邻的点对出现两次),
    反复随机挑两条边 (a,b),(c,d) 交换为 (a,d),(c,b), 拒绝自环。
    每个节点的度 (= k + kNN 入度) 与真实图逐点完全相同, 空间对应关系被打乱。
    返回双向边, 与 e_real 的格式一致。"""
    n = len(xy)
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(xy)
    _, idx = nn.kneighbors(xy); idx = idx[:, 1:]
    a = np.repeat(np.arange(n), idx.shape[1]).astype(np.int64)
    b = idx.reshape(-1).astype(np.int64)
    m = len(a); rng = np.random.default_rng(seed)
    nsw = int(swaps_per_edge * m)
    i1 = rng.integers(0, m, nsw); i2 = rng.integers(0, m, nsw); flip = rng.random(nsw) < 0.5
    for t in range(nsw):
        p, q = i1[t], i2[t]
        if p == q: continue
        u, v = a[p], b[p]
        x, y = (b[q], a[q]) if flip[t] else (a[q], b[q])
        if u == y or x == v: continue          # 会产生自环
        b[p] = y; a[q] = x; b[q] = v
    return np.vstack([np.concatenate([a, b]), np.concatenate([b, a])])


def edges_for(coo, gtype, seed=0):
    """单张切片的图: real / outdeg (固定出度, 原 'degree-preserving') / strict (严格保度) /
    rand (完全随机) / none (无邻居, 只用自身)。"""
    if gtype == "real": return e_real(coo)
    if gtype in ("degpres", "outdeg"): return e_degpres(coo, seed=seed)
    if gtype == "strict": return e_strict_degpres(coo, seed=seed)
    if gtype == "rand": return e_rand(coo, seed=seed)
    if gtype == "none": return np.zeros((2, 0), dtype=np.int64)
    raise ValueError(gtype)


def degree_vector(ei, n):
    return np.bincount(ei[1], minlength=n)    # 入度 = SAGE 均值聚合的分母


# ============================ 模型 ============================
def _sage_class():
    import torch.nn as nn, torch.nn.functional as F
    from torch_geometric.nn import SAGEConv

    class SAGE(nn.Module):
        def __init__(self, ind, nc, hid=128):
            super().__init__(); self.dp = nn.Dropout(0.3)
            self.a = SAGEConv(ind, hid); self.b = SAGEConv(hid, hid); self.o = nn.Linear(hid, nc)

        def forward(self, x, ei):
            h = F.relu(self.a(x, ei)); h = self.dp(h); h = F.relu(self.b(h, ei)); return self.o(h)
    return SAGE


def _mlp_class():
    """与 SAGE 同骨架 (2 层, hidden 128, ReLU, dropout 0.3), 只是把图卷积换成线性层。"""
    import torch.nn as nn, torch.nn.functional as F

    class MLP(nn.Module):
        def __init__(self, ind, nc, hid=128):
            super().__init__(); self.dp = nn.Dropout(0.3)
            self.a = nn.Linear(ind, hid); self.b = nn.Linear(hid, hid); self.o = nn.Linear(hid, nc)

        def forward(self, x, ei=None):
            h = F.relu(self.a(x)); h = self.dp(h); h = F.relu(self.b(h)); return self.o(h)
    return MLP


def train_sage(Xtr, trs_coo, ytr, nc, seed, gtype="real", fixed_epochs=None, arch="sage", return_val=False):
    """与 55b/56b 相同的训练过程; 返回训练好的模型(eval 模式)。
    fixed_epochs=None: 15% 随机验证点早停 (原协议); 整数: 不用验证集, 训练固定轮数后取最后一轮。
    arch="mlp": 同骨架无图模型。验证点参与消息传递 (作为邻居特征), 但其标签不进入损失。"""
    import torch, torch.nn.functional as F
    from sklearn.metrics import balanced_accuracy_score as BA
    DEV = device()
    torch.manual_seed(seed); np.random.seed(seed)
    eit = torch.tensor(block_edges(trs_coo, gtype, seed), dtype=torch.long).to(DEV)
    Xt = torch.tensor(Xtr.astype(np.float32)).to(DEV); yt = torch.tensor(ytr).to(DEV)
    rng = np.random.default_rng(seed); vm = np.zeros(len(ytr), bool)
    vm[rng.permutation(len(ytr))[:int(0.15 * len(ytr))]] = True
    tm = torch.tensor(~vm).to(DEV)
    cnt = np.bincount(ytr, minlength=nc).astype(np.float32); cnt[cnt == 0] = 1
    cw = torch.tensor(cnt.sum() / (nc * cnt), dtype=torch.float32).to(DEV)
    m = (_mlp_class() if arch == "mlp" else _sage_class())(Xtr.shape[1], nc).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
    if fixed_epochs:
        tm = torch.ones(len(ytr), dtype=torch.bool).to(DEV)
        for ep in range(fixed_epochs):
            m.train(); opt.zero_grad()
            F.cross_entropy(m(Xt, eit)[tm], yt[tm], weight=cw).backward(); opt.step()
        m.eval()
        return (m, vm) if return_val else m
    best = -1; bs = None; bad = 0
    for ep in range(200):
        m.train(); opt.zero_grad()
        F.cross_entropy(m(Xt, eit)[tm], yt[tm], weight=cw).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vp = m(Xt, eit).argmax(1).cpu().numpy()[vm]
        v = BA(ytr[vm], vp)
        if v > best:
            best = v; bs = {k: vv.cpu().clone() for k, vv in m.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= 30: break
    m.load_state_dict(bs); m.eval()
    return (m, vm) if return_val else m


def sage_proba(m, X, coo, test_graph="real", seed=0):
    """默认测试切片用真实空间图; test_graph 可设为 strict / outdeg / rand / none 做推理阶段对照。"""
    import torch, torch.nn.functional as F
    DEV = device()
    eie = torch.tensor(edges_for(coo, test_graph, seed), dtype=torch.long).to(DEV)
    with torch.no_grad():
        out = m(torch.tensor(X.astype(np.float32)).to(DEV), eie)
    return F.softmax(out, 1).cpu().numpy()


def aggregate(X, coo, k=K):
    """Methods 2.11: 含中心点的邻域均值(k+1=16), 仅在切片内部。"""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(coo))).fit(coo)
    _, idx = nn.kneighbors(coo)
    return X[idx].mean(1)


def spatial_smooth(P, coo, k=K, steps=1):
    """标签层面的后处理空间平滑: 每个 spot 的类别概率 = 自身 + k 个空间近邻的平均。
    只使用测试切片的坐标与模型输出, 不使用任何测试标签。"""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(coo))).fit(coo)
    _, idx = nn.kneighbors(coo)
    for _ in range(steps):
        P = P[idx].mean(1)
    return P


def onehot(pred, nc):
    P = np.zeros((len(pred), nc), np.float32); P[np.arange(len(pred)), pred] = 1.0
    return P


def eval_section(y, pred, pur, bins=False):
    from sklearn.metrics import balanced_accuracy_score as BA, accuracy_score as AC
    hard = pur < 0.5; core = pur >= 0.95
    out = dict(bAcc=BA(y, pred), acc=AC(y, pred),
               acc_boundary=AC(y[hard], pred[hard]) if hard.sum() >= 10 else np.nan,
               acc_core=AC(y[core], pred[core]) if core.sum() >= 10 else np.nan,
               n=len(y))
    if bins:
        for i, lab in enumerate(BLAB):
            mb = (pur >= EDGES[i]) & (pur < EDGES[i + 1])
            out[f"n_{lab}"] = int(mb.sum())
            out[f"acc_{lab}"] = AC(y[mb], pred[mb]) if mb.sum() >= 10 else np.nan
            out[f"bacc_{lab}"] = BA(y[mb], pred[mb]) if mb.sum() >= 10 and len(np.unique(y[mb])) > 1 else np.nan
    return out


# ============================ 统计 ============================
def _wilcoxon_p(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    if np.allclose(d, 0): return 1.0
    try:
        return float(wilcoxon(d, alternative="two-sided", method="exact").pvalue)
    except TypeError:
        return float(wilcoxon(d, alternative="two-sided", mode="exact").pvalue)
    except ValueError:
        return float(wilcoxon(d, alternative="two-sided").pvalue)


def signflip_p(d):
    """精确符号翻转置换检验(均值), n<=16 时穷举。"""
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean())
    if n <= 16:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        null = np.abs((signs * d).mean(1))
    else:
        rng = np.random.default_rng(0)
        null = np.abs((rng.choice([-1, 1], (20000, n)) * d).mean(1))
    return float((null >= obs - 1e-12).mean())


def hier_boot_ci(d, groups, n_boot=10000, seed=0):
    """两级自助法: 先有放回抽个体, 再在被抽中的个体内有放回抽切片。返回均值差的 95% CI。"""
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float); groups = np.asarray(groups)
    ug = np.unique(groups); idx_by = {g: np.where(groups == g)[0] for g in ug}
    means = np.empty(n_boot)
    for b in range(n_boot):
        gs = rng.choice(ug, len(ug), replace=True)
        vals = [d[rng.choice(idx_by[g], len(idx_by[g]), replace=True)] for g in gs]
        means[b] = np.concatenate(vals).mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_summary(d, groups=None):
    from scipy.stats import ttest_1samp
    d = np.asarray(d, float); n = len(d)
    sd = d.std(ddof=1) if n > 1 else np.nan
    out = dict(n=n, mean_diff=float(d.mean()), sd_diff=float(sd),
               cohen_dz=float(d.mean() / sd) if sd and sd > 0 else np.nan,
               n_positive=int((d > 0).sum()),
               p_wilcoxon=_wilcoxon_p(d), p_signflip=signflip_p(d),
               p_ttest=float(ttest_1samp(d, 0).pvalue) if n > 2 else np.nan)
    if groups is not None:
        lo, hi = hier_boot_ci(d, groups)
        g = np.asarray(groups)
        gm = [d[g == u].mean() for u in np.unique(g)]
        out.update(ci95_lo=lo, ci95_hi=hi, group_means=";".join(f"{v:+.3f}" for v in gm),
                   groups_positive=f"{sum(v > 0 for v in gm)}/{len(gm)}")
    else:
        rng = np.random.default_rng(0)
        bs = [rng.choice(d, n, replace=True).mean() for _ in range(10000)]
        out.update(ci95_lo=float(np.percentile(bs, 2.5)), ci95_hi=float(np.percentile(bs, 97.5)))
    return out


def holm(pvals):
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj
