# -*- coding: utf-8 -*-
"""小图单元测试与命题数值核对。运行: python test_spcorr.py  → 打印并写出 results/unit_tests.csv"""
import os, sys, time, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spcorr as S

OUT = os.environ.get("OUT", "results"); os.makedirs(OUT, exist_ok=True)
rows = []
def rec(name, ok, detail):
    rows.append(dict(test=name, passed=bool(ok), detail=str(detail))); print(("PASS " if ok else "FAIL ") + name, "|", detail)

rng = np.random.default_rng(0)

# ---------------------------------------------------------------- 1. 手算小图
xy = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [10, 0], [11, 0]], float)
a, b = S.knn_edges(xy, 1)
A = S.adjacency(a, b, 6).toarray()
# 手算: 0->1, 1->0 (或2, 距离相同; sklearn 取先出现者 0), 2->1(或3), 3->2, 4->5, 5->4
T, d = S.row_normalize(S.adjacency(a, b, 6))
X = np.arange(6, dtype=float)[:, None]
TX = (T @ X).ravel()
hand_ok = np.allclose(A, A.T) and np.allclose(T.toarray().sum(1), 1) and np.all(d == A.sum(1))
rec("1 小图: A 对称, T 行和=1, d=行和", hand_ok, f"d={d.tolist()}, TX={np.round(TX,3).tolist()}")
# 手算第 4 号点: 4->5 与 5->4 都是边 → A_45=2, d_4=2, TX_4 = 5
rec("1 小图: 互为近邻计两次 (A_45=2, TX_4=5)", A[4, 5] == 2 and abs(TX[4] - 5) < 1e-12, f"A45={A[4,5]}, TX4={TX[4]}")

# ---------------------------------------------------------------- 2. 重连: 度数、自环、片段边界、冻结边
g = np.stack(np.meshgrid(np.arange(12), np.arange(10)), -1).reshape(-1, 2).astype(float)
g2 = g + [30, 0]; g3 = np.array([[60, 0], [61, 0], [60, 1]], float)          # 三个片段, 第三个只有 3 个点
xy = np.vstack([g, g2, g3]); n = len(xy)
frag = S.fragments_from_coords(xy, 1.5)
a, b = S.knn_edges(xy, 8)
ra, rb, info = S.degree_preserving_rewire(a, b, frag, seed=1)
d0 = np.bincount(np.r_[a, b], minlength=n); d1 = np.bincount(np.r_[ra, rb], minlength=n)
rec("2 重连: 逐点度数不变", np.array_equal(d0, d1), f"max|Δd|={np.abs(d0-d1).max()}")
rec("2 重连: 无自环", int((ra == rb).sum()) == 0, f"自环={int((ra==rb).sum())}")
cross0 = frag[a] != frag[b]
rec("2 重连: 跨片段边原样冻结", np.array_equal(ra[cross0], a[cross0]) and np.array_equal(rb[cross0], b[cross0]),
    f"冻结边数={info['n_frozen']}")
rec("2 重连: 不产生新的跨片段边", int((frag[ra] != frag[rb]).sum()) == int(cross0.sum()), f"重连后跨片段边={int((frag[ra]!=frag[rb]).sum())}")
keep = len(set(zip(np.minimum(a, b), np.maximum(a, b))) & set(zip(np.minimum(ra, rb), np.maximum(ra, rb)))) / len(set(zip(np.minimum(a, b), np.maximum(a, b))))
rec("2 重连: 接受率与独特边保留率 (记录)", True, f"接受率={info['accepted']/max(info['attempts'],1):.3f}, 独特边保留率={keep:.3f}")
G = S.SliceGraphs(xy, frag, k=8, B1=4, B2=4, seed=3)
z, z0 = G.features(rng.normal(size=(n, 3)))
small = frag == frag[-1]
rec("2 小片段 (3 点, 全部为冻结或无法交换的边): z=0", np.allclose(z[small], 0), f"max|z|={np.abs(z[small]).max():.2e}")

# ---------------------------------------------------------------- 3. 命题 1: 切片内一致平移不变; 片段级平移
X = rng.normal(size=(n, 4)); c = rng.normal(size=4)
z1, _ = G.features(X); z2, _ = G.features(X + c)
rec("3 命题1: (T-Tbar)(X+1c^T) = (T-Tbar)X", np.allclose(z1, z2, atol=1e-12), f"max差={np.abs(z1-z2).max():.2e}")
cf = rng.normal(size=(frag.max() + 1, 4))
z3, _ = G.features(X + cf[frag])
rec("3 命题1 推广: 片段级平移 (冻结跨片段边) 仍不变", np.allclose(z1, z3, atol=1e-12), f"max差={np.abs(z1-z3).max():.2e}")
z4, _ = G.features(X * 2.0)
rec("3 命题1 反例: 乘性缩放不满足不变性", not np.allclose(z1, z4), f"max差={np.abs(z1-z4).max():.2e}")
for mode in ["slice", "degfrag", "raw"]:
    za, _ = G.features(X, mode); zb, _ = G.features(X + c, mode)
    rec(f"3 平移不变性对照: mode={mode}", True, f"不变={np.allclose(za, zb, atol=1e-12)}")

# ---------------------------------------------------------------- 4. 梯度与 KL 方向
n2, p, C = 200, 5, 3
Z = rng.normal(size=(n2, p)); L = rng.normal(size=(n2, C)); y = rng.integers(0, C, n2)
Z0 = rng.normal(size=(3, n2, p)) * 0.5; aw = rng.random(n2); aw /= aw.sum()
Y1 = np.eye(C)[y]; logp0 = S.log_softmax(L)
H = S.SpatialHead(gamma=0.7, lam=0.0, eta=0.05)
W = rng.normal(size=(p, C)) * 0.3
f0, Gan = H._smooth(W, Z, L, Y1, aw, Z0, logp0)
Gnum = np.zeros_like(W); eps = 1e-6
for i in range(p):
    for j in range(C):
        E = np.zeros_like(W); E[i, j] = eps
        Gnum[i, j] = (H._smooth(W + E, Z, L, Y1, aw, Z0, logp0)[0] - H._smooth(W - E, Z, L, Y1, aw, Z0, logp0)[0]) / (2 * eps)
rec("4 梯度: 解析 vs 中心差分", np.allclose(Gan, Gnum, rtol=1e-5, atol=1e-8), f"max相对误差={np.abs(Gan-Gnum).max()/np.abs(Gnum).max():.2e}")
# KL 定义核对
q = np.exp(S.log_softmax(L + Z0[0] @ W)); p0 = np.exp(logp0)
kl_direct = (aw * (p0 * np.log(p0 / q)).sum(1)).sum()
H2 = S.SpatialHead(gamma=1.0, lam=0, eta=0.0)
f_kl = H2._smooth(W, Z0[0] * 0 + Z0[0], L, Y1 * 0, aw, Z0[:1], logp0)[0]   # 去掉 CE: Y1=0 使 CE 项为 0
rec("4 KL 实现 = sum a_i sum_c p0 log(p0/q)", abs(f_kl - kl_direct) < 1e-10, f"{f_kl:.6f} vs {kl_direct:.6f}")
# 凸性: 前向 KL(p0||softmax(l+v)) 对 v 凸; 反向 KL(softmax(l+v)||p0) 一般不凸 —— 构造反例
def fwd(v, l, p0): return float((p0 * (np.log(p0) - S.log_softmax((l + v)[None])[0])).sum())
def rev(v, l, p0):
    lq = S.log_softmax((l + v)[None])[0]; qq = np.exp(lq); return float((qq * (lq - np.log(p0))).sum())
viol_f = viol_r = 0; ex = None
r2 = np.random.default_rng(1)
for t in range(20000):
    l = r2.normal(size=3) * 2; p0v = np.exp(S.log_softmax(l[None])[0])
    v1, v2 = r2.normal(size=3) * 4, r2.normal(size=3) * 4
    if fwd((v1 + v2) / 2, l, p0v) > (fwd(v1, l, p0v) + fwd(v2, l, p0v)) / 2 + 1e-12: viol_f += 1
    if rev((v1 + v2) / 2, l, p0v) > (rev(v1, l, p0v) + rev(v2, l, p0v)) / 2 + 1e-12:
        viol_r += 1; ex = ex or (np.round(l, 2).tolist(), np.round(v1, 2).tolist(), np.round(v2, 2).tolist())
rec("4 前向 KL(p0||q) 中点凸性: 20000 次随机检验无违例", viol_f == 0, f"违例={viol_f}")
rec("4 反向 KL(q||p0) 非凸: 存在中点凸性违例", viol_r > 0, f"违例={viol_r}/20000, 例 l,v1,v2={ex}")

# ---------------------------------------------------------------- 5. 命题 2: 精确归零阈值, 与 gamma 无关
Hs = S.SpatialHead(gamma=0.0, lam=0.0, eta=0.05)
Smat = Hs.S_matrix(Z, L, Y1, aw); s = np.linalg.norm(Smat)
res = []
for gam in [0.0, 1.0, 10.0]:
    Wa = S.SpatialHead(gamma=gam, lam=1.001 * s, eta=0.05, max_iter=500).fit(Z, L, y, aw, Z0).W_
    Wb = S.SpatialHead(gamma=gam, lam=0.999 * s, eta=0.05, max_iter=3000).fit(Z, L, y, aw, Z0).W_
    res.append((gam, np.linalg.norm(Wa), np.linalg.norm(Wb)))
ok = all(r[1] == 0.0 and r[2] > 0 for r in res)
rec("5 命题2: lam=1.001||S|| → W=0 精确; lam=0.999||S|| → W≠0; 对 gamma=0,1,10 均成立", ok,
    "; ".join(f"γ={g}: ||W||上={x:.1e}, 下={y_:.2e}" for g, x, y_ in res))
# W=0 时 KL 项梯度为 0 (两端概率相同)
_, G0 = S.SpatialHead(gamma=5.0, eta=0.0)._smooth(np.zeros((p, C)), Z, L, Y1, aw, Z0, logp0)
rec("5 W=0 处平滑梯度 = -S (KL 项梯度为 0)", np.allclose(G0, -Smat, atol=1e-12), f"max差={np.abs(G0+Smat).max():.2e}")

# ---------------------------------------------------------------- 6. 命题 3: KL 二阶方向导数
U = rng.normal(size=(p, C)); gam = 0.8
Hk = S.SpatialHead(gamma=gam, eta=0.0)
def kl_only(t):
    return Hk._smooth(t * U, Z, L, Y1 * 0, aw, Z0, logp0)[0]
h = 1e-4
d2 = (kl_only(h) - 2 * kl_only(0.0) + kl_only(-h)) / h ** 2
P0 = np.exp(logp0); pred = 0.0
for bb in range(Z0.shape[0]):
    V = Z0[bb] @ U
    quad = (V * V * P0).sum(1) - ((V * P0).sum(1)) ** 2          # v^T (diag p - p p^T) v
    pred += gam / Z0.shape[0] * (aw * quad).sum()
rec("6 命题3: d²/dt² KL 项 (t=0) = γ Σ a_i mean_b v^T F v (无 1/2)", abs(d2 - pred) / abs(pred) < 1e-4, f"数值={d2:.6f}, 公式={pred:.6f}")
rec("6 命题3: 一阶导数为 0", abs((kl_only(h) - kl_only(-h)) / (2 * h)) < 1e-8, f"{(kl_only(h)-kl_only(-h))/(2*h):.2e}")

# ---------------------------------------------------------------- 7. 附录 A1 范数界与认证
for lam_r in [0.0, 0.3, 0.7]:
    for eta in [0.01, 0.1]:
        Hf = S.SpatialHead(gamma=1.0, lam=lam_r * s, eta=eta, max_iter=5000, tol=1e-9).fit(Z, L, y, aw, Z0)
        bnd = S.norm_bound(s, lam_r * s, eta); nw = np.linalg.norm(Hf.W_)
        Lnew = rng.normal(size=(500, C)) * 2; Znew = rng.normal(size=(500, p))
        loose, tight, _ = S.certify(Lnew, Znew, Hf.W_)
        chg = (Lnew + Znew @ Hf.W_).argmax(1) != Lnew.argmax(1)
        rec(f"7 A1: ||W*||≤(s-λ)/η 且被认证点不改变预测 (λ/s={lam_r}, η={eta})",
            nw <= bnd + 1e-6 and not np.any(chg & tight) and not np.any(chg & loose),
            f"||W*||={nw:.3f} ≤ 界 {bnd:.3f}; 认证覆盖 宽松={loose.mean():.2f} 紧={tight.mean():.2f}; 实际改变={chg.mean():.2f}")

# ---------------------------------------------------------------- 8. 无测试标签推理
Ltest = rng.normal(size=(n, 2)); Xt = rng.normal(size=(n, 4))
Gt1 = S.SliceGraphs(xy, frag, k=8, B1=4, B2=0, seed=99, need_constraint=False)
Gt2 = S.SliceGraphs(xy, frag, k=8, B1=4, B2=0, seed=99, need_constraint=False)
Wt = rng.normal(size=(4, 2))
pa = Ltest + Gt1.features(Xt)[0] @ Wt; pb = Ltest + Gt2.features(Xt)[0] @ Wt
rec("8 推理: 同一种子重建图结果完全相同, 接口不含标签", np.array_equal(pa, pb), "SliceGraphs/features 只接收坐标、片段、表达")

# ---------------------------------------------------------------- 9. Tbar X 与度加权片段均值 (配置模型解析近似)
xy9 = np.stack(np.meshgrid(np.arange(40), np.arange(40)), -1).reshape(-1, 2).astype(float)
fr9 = np.zeros(len(xy9), int)
X9 = rng.normal(size=(len(xy9), 1)) + np.sin(xy9[:, :1] / 6)            # 有空间结构的特征
for B in [1, 4, 16, 64]:
    t0 = time.time(); G9 = S.SliceGraphs(xy9, fr9, k=8, B1=B, B2=0, seed=7, need_constraint=False); tt = time.time() - t0
    zr, _ = G9.features(X9, "rewire"); zd, _ = G9.features(X9, "degfrag")
    r = np.corrcoef(zr.ravel(), zd.ravel())[0, 1]; rmse = np.sqrt(((zr - zd) ** 2).mean()) / zd.std()
    rec(f"9 规则网格 40x40, B={B}: corr(z_rewire, z_degfrag)", True, f"r={r:.4f}, 相对RMSE={rmse:.3f}, 建图+重连耗时={tt:.2f}s")

pd.DataFrame(rows).to_csv(os.path.join(OUT, "unit_tests.csv"), index=False)
print(f"\n{sum(r['passed'] for r in rows)}/{len(rows)} passed")
