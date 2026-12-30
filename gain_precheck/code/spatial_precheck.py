# -*- coding: utf-8 -*-
"""空间增益预检 (spatial gain pre-check) —— v1.0 (2026-12-22 冻结版)

问题: 给定若干有标签个体 (>=3), 在不训练图神经网络的前提下判断:
      真实邻居的身份能否改善对"新个体"的注释, 以及邻域应当平滑使用还是作为独立输入。
做法: 按个体留一 (个体多时分组) 的线性探针, 四种输入, 同一套训练折内预处理:
      E  = [x]            只用本点
      S  = [平滑后的 x]    本点与邻居取平均
      K  = [x, m]         本点 + 邻域均值 (独立输入)
      K0 = [x, m~]        同 K, 但邻居来自切片内严格保度重连图 (维数、惩罚与度数都与 K 相同)
统计量 (逐个体配对差, 个体等权):
      g_info = K - K0     邻居身份带来的增益 (对应图模型的 真实图 - 保度图)
      g_use  = K - E      实际使用邻域输入的增益
      g_smooth = S - E
判定 (一倍标准误规则, 无可调阈值):
      1) 在 S, K 中取平均分较高者; 若二者配对差 <= 1 SE, 取较简单的 S
      2) 所取输入相对 E 的平均增益 > 1 SE 且 g_info 平均 > 1 SE -> 判为"空间有用", 否则"未见证据"
C 在训练个体内部选择, 各输入分别选; 留出个体的标签只用于最后评分。
另算一个只作比较、不参与判定的输入 M = [m] (只看邻居, 不看本点)。
大切片 (点数 > BIG) 的邻域特征在全部点上计算, 但每个 切片 x 类别 最多取 CAP 个点参与分类器拟合; 评分始终用全部点。
只依赖 numpy / scipy / scikit-learn; n_jobs > 1 时用 joblib 并行 (不改变任何设置)。"""
import numpy as np, scipy.sparse as sp, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
warnings.filterwarnings("ignore")
HEADS = ("E", "S", "K", "K0")          # 参与判定
EXTRA = ("M",)                         # 只作比较
BIG, CAP = 10000, 500                  # 大切片的拟合抽样
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)      # 开发中发现 10 顶格, 冻结前扩到 100


def knn_pairs(xy, k):
    _, i = NearestNeighbors(n_neighbors=min(k + 1, len(xy))).fit(xy).kneighbors(xy); i = i[:, 1:]
    return np.repeat(np.arange(len(xy)), i.shape[1]), i.reshape(-1).astype(int)


def rewire(a, b, seed, swaps=10):
    """双边交换; 总尝试数 swaps*m; 跳过相同索引与会产生自环的交换。逐点度数不变。"""
    a, b = a.copy(), b.copy(); m = len(a); rng = np.random.default_rng(seed); n = swaps * m
    I, J, F = rng.integers(0, m, n), rng.integers(0, m, n), rng.random(n) < .5
    for p, q, f in zip(I.tolist(), J.tolist(), F.tolist()):
        if p == q: continue
        u, v = a[p], b[p]; x, y = (b[q], a[q]) if f else (a[q], b[q])
        if u == y or x == v: continue
        b[p] = y; a[q] = x; b[q] = v
    return a, b


def op(a, b, n):
    A = sp.csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n))
    return sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A


def fit_rows(y, seed):
    if len(y) <= BIG: return np.arange(len(y))
    rng = np.random.default_rng(seed); y = np.asarray(y).astype(str); out = []
    for c in np.unique(y):
        i = np.where(y == c)[0]; out.append(i if len(i) <= CAP else rng.choice(i, CAP, replace=False))
    return np.sort(np.concatenate(out))


def graphs(secs, k, n_null=1, seed=0):
    for si, s in enumerate(secs):
        n = len(s["y"]); a, b = knn_pairs(s["xy"], k); s["T"] = op(a, b, n)
        _, i = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(s["xy"]).kneighbors(s["xy"])
        s["Ts"] = sp.csr_matrix((np.full(i.size, 1 / i.shape[1]), (np.repeat(np.arange(n), i.shape[1]), i.ravel())), shape=(n, n))
        s["fit"] = fit_rows(s["y"], seed + 7000 + si)
        s["T0"] = [op(*rewire(a, b, seed + 1000 * r + si), n) for r in range(n_null)]


def make_pre(train, hvg_fn, npc, seed=0):
    """在训练个体上拟合 HVG / 标准化 / PCA; hvg_fn=None 时直接使用已给出的低维特征。"""
    if hvg_fn is None:
        sc = StandardScaler().fit(np.vstack([s["X"] for s in train])); return lambda s: sc.transform(s["X"])
    X = sp.vstack([s["X"] for s in train]).tocsr(); hv = hvg_fn(X); D = X[:, hv].toarray()
    sc = StandardScaler().fit(D); pc = PCA(npc, svd_solver="randomized", random_state=seed).fit(sc.transform(D))
    return lambda s: pc.transform(sc.transform(s["X"][:, hv].toarray())).astype(np.float32)


def feats(Z, s, r=0):
    m = s["T"] @ Z
    return dict(E=Z, S=s["Ts"] @ Z, K=np.hstack([Z, m]), K0=np.hstack([Z, s["T0"][r] @ Z]), M=m)


def cell_weights(units, y):
    key = np.char.add(np.char.add(units.astype(str), "|"), y.astype(str)); _, inv, c = np.unique(key, return_inverse=True, return_counts=True)
    return 1.0 / c[inv]                                       # 每个 个体 x 类别 总权重为 1


def bacc(y, p):
    return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))


def _one(Z, y, w, C, Fte, tests, known):
    mu = Z.mean(0); clf = LogisticRegression(C=C, max_iter=2000, tol=1e-4).fit(Z - mu, y, sample_weight=w); d = {}
    for (yt, unit), f in zip(tests, Fte):
        ok = np.isin(yt, known)
        if ok.any(): d.setdefault(unit, []).append(bacc(yt[ok], clf.predict(f[ok] - mu)))
    return {a: float(np.mean(v)) for a, v in d.items()}


def fit_score(train, test, pre, heads, Cs, n_jobs=1):
    """返回 {(head, C): {unit: 分数}}; 切片内出现类等权 -> 切片等权 -> 个体"""
    Ftr = [{h: v[s["fit"]] for h, v in feats(pre(s), s).items()} for s in train]; Fte = [feats(pre(s), s) for s in test]
    y = np.concatenate([np.asarray(s["y"])[s["fit"]] for s in train]).astype(str); u = np.concatenate([np.full(len(s["fit"]), s["unit"]) for s in train])
    w = cell_weights(u, y); known = np.unique(y); tests = [(np.asarray(s["y"]).astype(str), s["unit"]) for s in test]
    Z = {h: np.vstack([f[h] for f in Ftr]) for h in heads}; T = {h: [f[h] for f in Fte] for h in heads}
    jobs = [(h, C) for h in heads for C in (Cs[h] if isinstance(Cs, dict) else Cs)]
    if n_jobs == 1: res = [_one(Z[h], y, w, C, T[h], tests, known) for h, C in jobs]
    else:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=n_jobs)(delayed(_one)(Z[h], y, w, C, T[h], tests, known) for h, C in jobs)
    return dict(zip(jobs, res))


def groups(units, max_folds, seed=0):
    units = sorted(units); g = np.arange(len(units)) % min(max_folds, len(units))
    return [[x for x, q in zip(units, g) if q == f] for f in range(g.max() + 1)]


def precheck(secs, k, hvg_fn=None, npc=100, outer=10, inner=3, Cs=C_GRID, seed=0, log=print, n_jobs=1):
    if "T" not in secs[0]: graphs(secs, k, seed=seed)
    U = sorted({s["unit"] for s in secs}); per, chosen = {}, []
    for fi, held in enumerate(groups(U, outer)):
        tr = [s for s in secs if s["unit"] not in held]; te = [s for s in secs if s["unit"] in held]; acc = {}
        for ih in groups({s["unit"] for s in tr}, inner):
            a = [s for s in tr if s["unit"] not in ih]; b = [s for s in tr if s["unit"] in ih]
            for key, v in fit_score(a, b, make_pre(a, hvg_fn, npc, seed), HEADS + EXTRA, Cs, n_jobs).items(): acc.setdefault(key, {}).update(v)
        best = {h: max(Cs, key=lambda C: (round(np.mean(list(acc[h, C].values())), 9), -C)) for h in HEADS + EXTRA}
        r = fit_score(tr, te, make_pre(tr, hvg_fn, npc, seed), HEADS + EXTRA, {h: [best[h]] for h in HEADS + EXTRA}, n_jobs)
        for (h, C), v in r.items():
            for un, x in v.items(): per.setdefault(un, {})[h] = x
        chosen.append(best); log(f"  折 {fi + 1}: 留出 {held if len(held) < 6 else len(held)}; C = {best}")
    return decide(per) | dict(per_unit=per, C=chosen)


def decide(per):
    M = {h: np.array([per[u][h] for u in sorted(per)]) for h in HEADS + EXTRA}; n = len(per)
    ms = lambda d: (float(d.mean()), float(d.std(ddof=1) / np.sqrt(n)))
    ks = ms(M["K"] - M["S"]); head = "K" if ks[0] > ks[1] else "S"
    use, info = ms(M[head] - M["E"]), ms(M["K"] - M["K0"])
    ok = use[0] > use[1] and info[0] > info[1]
    return dict(n=n, call="spatial" if ok else "no evidence", head=head if ok else "E", means={h: float(v.mean()) for h, v in M.items()},
                g_info=info, g_use=ms(M["K"] - M["E"]), g_smooth=ms(M["S"] - M["E"]), g_nbr=ms(M["M"] - M["E"]))
