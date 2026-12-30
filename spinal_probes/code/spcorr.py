# -*- coding: utf-8 -*-
"""空间修正模型（研究原型 v0.1）核心库。

记号与研究计划第四节一致:
  A    真实图: 有向 kNN (每点 k 条出边, 不含自身) 视为无向多重图, 互为近邻的点对计两次 (与 v45 dlpfc_common.e_real 相同)
  d_i  行和 (= k + 入度); T = D^-1 A
  T_b  同一切片、同一节点度序列的保度重连图 (Maslov–Sneppen 双边交换, 拒绝自环, 允许重边, 与 v45 e_strict_degpres 相同);
       交换只在同一组织片段 (fragment) 内的边之间进行; 两端不在同一片段的边冻结不动
  Tbar = mean_b T_b (第一批, 参考图);  z_i = [(T - Tbar) X]_i
  z0_ib = [(T~_b - Tbar) X]_i (第二批, 独立种子, 约束图)
  p_i(W) = softmax(l_i + W^T z_i),  l_i 为冻结表达分类器的 logits
  J(W) = sum_i a_i CE(y_i, p_i(W)) + gamma sum_i a_i mean_b KL(p0_i || p0_ib(W)) + lam ||W||_F + eta/2 ||W||_F^2
推理只需要新切片的表达、坐标和片段编号; 接口不接受标签。
"""
import time
import numpy as np
import scipy.sparse as sp
from numba import njit

# ----------------------------------------------------------------------------- 图
def knn_edges(xy, k):
    """有向 kNN 边 (i -> j, j 为 i 的 k 个最近邻, 不含 i 自身)。返回 (a, b), 长度 n*k。"""
    from sklearn.neighbors import NearestNeighbors
    n = len(xy); kk = min(k, n - 1)
    if kk <= 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    _, idx = NearestNeighbors(n_neighbors=kk + 1).fit(xy).kneighbors(xy)
    out = np.empty((n, kk), np.int64)
    for i in range(n):                      # 去掉自身; 坐标重合时自身不一定排在第 0 位
        r = idx[i][idx[i] != i]
        out[i] = r[:kk]
    return np.repeat(np.arange(n), kk).astype(np.int64), out.ravel()


def adjacency(a, b, n):
    """无向多重图邻接矩阵 A (对称, A_ij = i 聚合 j 的次数)。"""
    data = np.ones(2 * len(a))
    return sp.csr_matrix((data, (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n, n))


def row_normalize(A):
    d = np.asarray(A.sum(1)).ravel()
    inv = np.where(d > 0, 1.0 / np.maximum(d, 1e-300), 0.0)
    return sp.diags(inv) @ A, d


@njit(cache=True)
def _swap_group(a, b, ids, n_swaps, seed):
    """在 ids 指定的边子集内做双边交换; 原地修改 a, b; 返回接受数。"""
    np.random.seed(seed)
    m = len(ids); acc = 0
    if m < 2:
        return 0
    for t in range(n_swaps):
        p = ids[np.random.randint(m)]; q = ids[np.random.randint(m)]
        if p == q:
            continue
        x0 = a[p]; y0 = b[p]
        if np.random.random() < 0.5:
            u0 = b[q]; v0 = a[q]
        else:
            u0 = a[q]; v0 = b[q]
        # (x0,y0),(u0,v0) -> (x0,v0),(u0,y0)
        if x0 == v0 or u0 == y0:
            continue                      # 拒绝自环
        a[p] = x0; b[p] = v0; a[q] = u0; b[q] = y0
        acc += 1
    return acc


def degree_preserving_rewire(a, b, frag, seed, swaps_per_edge=10):
    """片段内保度重连。frag[i] 为节点 i 的组织片段编号 (由坐标连通性或采集元数据给出, 不用标签)。
    只交换两端都在同一片段内的边, 且两条边属于同一片段; 跨片段边冻结。
    返回新的 (a, b) 与诊断字典。"""
    a = a.copy(); b = b.copy()
    same = frag[a] == frag[b]
    info = dict(n_edges=len(a), n_frozen=int((~same).sum()), attempts=0, accepted=0)
    groups = np.unique(frag[a][same])
    for gi, g in enumerate(groups):
        ids = np.where(same & (frag[a] == g))[0].astype(np.int64)
        ns = int(swaps_per_edge * len(ids))
        acc = _swap_group(a, b, ids, ns, int(seed * 1000003 + gi) % (2 ** 31 - 1))
        info["attempts"] += ns; info["accepted"] += int(acc)
    return a, b, info


def fragments_from_coords(xy, radius):
    """组织片段 = 坐标在 radius 内相连的连通块 (不使用任何标签)。"""
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components
    pr = cKDTree(xy).query_pairs(radius, output_type="ndarray")
    n = len(xy)
    G = sp.coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n))
    return connected_components(G, directed=False)[1]


class SliceGraphs:
    """一张切片的真实图与两批保度重连图 (参考批 B1、约束批 B2, 种子互不重叠)。"""
    def __init__(self, xy, frag, k, B1=4, B2=4, seed=0, swaps_per_edge=10, need_constraint=True):
        t0 = time.time()
        self.n = len(xy); self.frag = np.asarray(frag)
        self.a, self.b = knn_edges(xy, k)
        A = adjacency(self.a, self.b, self.n)
        self.T, self.deg = row_normalize(A)
        self.ref, self.con, self.rewire_info = [], [], []
        for bb in range(B1):
            ra, rb, info = degree_preserving_rewire(self.a, self.b, self.frag, seed=10_000 * seed + bb, swaps_per_edge=swaps_per_edge)
            Tb, db = row_normalize(adjacency(ra, rb, self.n)); assert np.array_equal(db, self.deg)
            self.ref.append(Tb); self.rewire_info.append(info)
        if need_constraint:
            for bb in range(B2):
                ra, rb, info = degree_preserving_rewire(self.a, self.b, self.frag, seed=10_000 * seed + 5_000 + bb, swaps_per_edge=swaps_per_edge)
                Tb, db = row_normalize(adjacency(ra, rb, self.n)); assert np.array_equal(db, self.deg)
                self.con.append(Tb); self.rewire_info.append(info)
        self.time_graphs = time.time() - t0

    def features(self, X, mode="rewire", nref=None):
        """返回空间修正特征 z (n x p) 与约束特征 z0 (B2 x n x p)。
        mode: rewire  = (T - Tbar) X                     [M3/M4]
              raw     = T X                              [M1a 未中心化邻域均值]
              slice   = T X - 切片均值                    [M2s]
              degfrag = T X - 片段内度加权均值 (去掉自身)  [M2d, 配置模型下 Tbar 的解析近似]
        nref: rewire 模式只用前 nref 张参考图 (默认全部), 用于检验 Tbar 的蒙特卡洛误差随 B 的变化"""
        TX = self.T @ X
        if mode == "raw":
            return TX, None
        if mode == "slice":
            return TX - X.mean(0, keepdims=True), None
        if mode == "degfrag":
            # 配置模型下 Tbar X 的解析近似: 冻结 (跨片段) 边原样保留; 片段内边的另一端按片段内度数加权抽取 (去掉自身)
            # z_i = (1/d_i) [ sum_{j 片段内} A_ij x_j - d_i^intra * mu_{f(i),-i} ]
            same = self.frag[self.a] == self.frag[self.b]
            Ai = adjacency(self.a[same], self.b[same], self.n)
            dI = np.asarray(Ai.sum(1)).ravel()
            S_intra = Ai @ X
            out = np.zeros_like(TX)
            for g in np.unique(self.frag):
                m = self.frag == g
                w = dI[m]; Xm = X[m]
                tot = (w[:, None] * Xm).sum(0); Wt = w.sum()
                den = Wt - w
                ok = den > 0
                mu = np.zeros_like(Xm)
                mu[ok] = (tot[None, :] - w[ok, None] * Xm[ok]) / den[ok, None]
                out[m] = (S_intra[m] - w[:, None] * mu) / self.deg[m][:, None]
            return out, None
        if mode == "rewire":
            ref = self.ref if nref is None else self.ref[:nref]
            Tbar_X = sum(Tb @ X for Tb in ref) / len(ref)
            z = TX - Tbar_X
            z0 = np.stack([Tb @ X - Tbar_X for Tb in self.con]) if self.con else None
            return z, z0
        raise ValueError(mode)


# ----------------------------------------------------------------------------- 目标函数
def log_softmax(L):
    m = L.max(1, keepdims=True)
    return L - m - np.log(np.exp(L - m).sum(1, keepdims=True))


class SpatialHead:
    """固定 logits l (n x C) 之上的线性空间修正 W (p x C)。"""
    def __init__(self, gamma=0.0, lam=0.0, eta=1e-2, max_iter=2000, tol=1e-7, verbose=False):
        self.gamma, self.lam, self.eta = gamma, lam, eta
        self.max_iter, self.tol, self.verbose = max_iter, tol, verbose

    # 平滑部分 f(W) = CE + gamma*KL + eta/2||W||^2 及其梯度
    def _smooth(self, W, Z, L, Y1, a, Z0, logp0):
        Lw = L + Z @ W
        lp = log_softmax(Lw); P = np.exp(lp)
        f = -(a * (Y1 * lp).sum(1)).sum()
        G = Z.T @ (a[:, None] * (P - Y1))
        if self.gamma > 0 and Z0 is not None:
            B = Z0.shape[0]; p0 = np.exp(logp0)
            for b in range(B):
                lq = log_softmax(L + Z0[b] @ W); Q = np.exp(lq)
                f += self.gamma / B * (a * (p0 * (logp0 - lq)).sum(1)).sum()      # KL(p0 || q), 方向按计划
                G += self.gamma / B * (Z0[b].T @ (a[:, None] * (Q - p0)))
        f += 0.5 * self.eta * (W * W).sum(); G = G + self.eta * W
        return f, G

    def S_matrix(self, Z, L, Y1, a):
        P0 = np.exp(log_softmax(L))
        return Z.T @ (a[:, None] * (Y1 - P0))

    def _prox(self, W, t):
        nrm = np.linalg.norm(W)
        if nrm <= t * self.lam:
            return np.zeros_like(W)
        return W * (1 - t * self.lam / nrm)

    def objective(self, W, Z, L, Y1, a, Z0, logp0):
        return self._smooth(W, Z, L, Y1, a, Z0, logp0)[0] + self.lam * np.linalg.norm(W)

    def fit(self, Z, L, y, a, Z0=None, W0=None):
        t0 = time.time()
        n, p = Z.shape; C = L.shape[1]
        Y1 = np.zeros((n, C)); Y1[np.arange(n), y] = 1.0
        a = np.asarray(a, float) / np.sum(a)
        logp0 = log_softmax(L)
        self.S_ = self.S_matrix(Z, L, Y1, a); self.lam_max_ = float(np.linalg.norm(self.S_))
        W = np.zeros((p, C)) if W0 is None else W0.copy()
        if self.lam > 0 and self.lam_max_ <= self.lam and W0 is None:
            # 命题 2: ||S||_F <= lam  <=>  W* = 0 (仍跑一次近端步做数值核对)
            pass
        Yk = W.copy(); tk = 1.0; step = 1.0; fprev = np.inf
        self.history = []; self.stop_reason = "max_iter"
        for it in range(self.max_iter):
            fY, GY = self._smooth(Yk, Z, L, Y1, a, Z0, logp0)
            while True:                                         # 回溯
                Wn = self._prox(Yk - step * GY, step)
                D = Wn - Yk
                fW = self._smooth(Wn, Z, L, Y1, a, Z0, logp0)[0]
                if fW <= fY + (GY * D).sum() + (D * D).sum() / (2 * step) + 1e-15:
                    break
                step *= 0.5
                if step < 1e-14:
                    break
            res = np.linalg.norm(D) / step                       # 近端梯度映射的范数
            tn = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
            Yk = Wn + ((tk - 1) / tn) * (Wn - W)
            Fn = fW + self.lam * np.linalg.norm(Wn)
            if Fn > fprev:                                        # 自适应重启
                Yk = Wn.copy(); tn = 1.0
            W, tk, fprev = Wn, tn, Fn
            self.history.append((it, Fn, res))
            if res < self.tol * max(1.0, self.lam_max_):
                self.stop_reason = "prox_grad_residual"; break
            step = min(step * 1.5, 1e3)
        self.W_ = W; self.n_iter_ = it + 1; self.final_residual_ = res; self.fit_time_ = time.time() - t0
        self.obj_ = float(Fn); self.is_zero_ = bool(np.linalg.norm(W) == 0.0)
        return self

    def logits(self, Z, L):
        return L + Z @ self.W_


def norm_bound(S_norm, lam, eta):
    """附录 A1: ||W*||_F <= max(s - lam, 0) / eta。"""
    return max(S_norm - lam, 0.0) / eta


def certify(L, Z, W):
    """附录 A1 的无标签认证: margin_i > sqrt(2) ||z_i|| ||W||_F 时 top-1 与表达基线一致。
    同时给出更紧的事后界: margin_i > max_{c != c'} ||w_c - w_c'|| ||z_i||。"""
    srt = np.sort(L, 1); margin = srt[:, -1] - srt[:, -2]
    zn = np.linalg.norm(Z, axis=1)
    loose = margin > np.sqrt(2) * zn * np.linalg.norm(W)
    C = W.shape[1]
    md = max((np.linalg.norm(W[:, c] - W[:, c2]) for c in range(C) for c2 in range(c + 1, C)), default=0.0)
    tight = margin > md * zn
    return loose, tight, margin


# ----------------------------------------------------------------------------- 指标
def balanced_accuracy(y, yhat, classes=None):
    cls = np.unique(y) if classes is None else [c for c in classes if np.any(y == c)]
    return float(np.mean([np.mean(yhat[y == c] == c) for c in cls]))


def log_loss(y, L):
    lp = log_softmax(L)
    return float(-lp[np.arange(len(y)), y].mean())
