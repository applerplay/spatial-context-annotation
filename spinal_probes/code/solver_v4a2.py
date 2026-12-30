# -*- coding: utf-8 -*-
"""第四轮 A 正式求解流程 (docs/12_第四轮A协议_待冻结.md 第 6 节; 2026-12-14 作者决定的方案 (ii))。
每个 (模型, C, 训练集) 的拟合分两步, 两步结果都保留:
  1. 初始解: sklearn LogisticRegression(C, max_iter=3000) 默认 lbfgs, 与第三轮完全相同 (用于第三轮复现与数值敏感性)。
  2. 精细解: 以初始解为起点, 对同一目标在 float64 下用 scipy trust-ncg (精确梯度与 Hessian-向量积) 继续最小化。
     目标 f(W, b) = C · Σ a_i CE_i + ½‖W‖² (截距不惩罚), 为数值尺度除以 C · Σ a (最小点不变), 记为缩放目标 g。
求解器内部退出状态 (scipy) 与研究采用的数值验收标准分开记录:
  - 内部状态 status: 0 = 梯度 2-范数 < gtol (1e-10); 2 = "A bad approximation caused failure to predict improvement."
    (scipy _trustregion: 子问题步 p 的预测下降 g·p + ½pᵀHp 在浮点上 ≤ 0, 即 Newton 型预测下降已低于目标值的舍入精度);
    1 = 达到 maxiter; 3 = 线性代数错误; 其他 = 未知。
  - 数值验收 (全部满足才接受):
      A1 缩放目标的完整梯度 (含截距) 无穷范数 < 1e-7;
      A2 目标不增加: g(精细) ≤ g(初始) + 1e-12 · max(1, |g(初始)|);
      A3 参数、梯度、目标、训练与评估 logits / log 概率全部有限;
  - 监测量 (记录, 不作验收): 局部 Newton 步 d (共轭梯度解 H d = ∇g, 取残差最小的迭代) 对训练与评估点 logits
    (按行中心化) 的最大改变 newton_step_logit_max 及 CG 相对残差。曾试作验收条件 A4, 合成数据自检发现梯度已在舍入
    底 (~1e-14) 时 CG 无法把相对残差降到 1e-8, 会造成与解的质量无关的误停, 故只作监测 (见协议第 6 节)。
  - 处理: status 0 且验收通过 → 接受; status 2 且验收通过 → 接受并保留警告; 其他状态或任一验收失败 → 记录后停止
    (抛出 SolverAcceptanceError), 不允许个别模型回退到初始解。
预测类别一律在 float64 log 概率上取 argmax, 之后才转 float32 归档。"""
import time, warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

GTOL_INTERNAL = 1e-10
MAXITER = 1000
ACCEPT = dict(gmax=1e-7, obj_rel_tol=1e-12, newton_logit=1e-6, cg_rtol=1e-8, cg_maxiter=500)   # newton_logit, cg_* 只用于监测量
STATUS_OK = {0: "accepted", 2: "accepted_with_warning"}


class SolverAcceptanceError(RuntimeError):
    def __init__(self, info):
        super().__init__(f"数值验收失败: {info.get('model')} C={info.get('C')} status={info.get('refine_status')} "
                         f"A1={info.get('A1_gmax')} A2={info.get('A2_obj')} A3={info.get('A3_finite')}")
        self.info = info


class Obj:
    """缩放目标 g(θ) = [C Σ a_i CE_i + ½‖W‖²] / (C Σ a); θ = [vec(W) (K×d), b (K)]。"""
    def __init__(self, F, y, a, classes, C_):
        self.F = np.ascontiguousarray(F, dtype=np.float64); self.K = len(classes); self.d = F.shape[1]; self.C = float(C_)
        self.Y = np.zeros((len(y), self.K)); self.Y[np.arange(len(y)), np.searchsorted(classes, y)] = 1.0
        self.a = np.asarray(a, dtype=np.float64); self.s = 1.0 / (self.C * self.a.sum()); self._th = None

    def unpack(self, th):
        return th[:self.K * self.d].reshape(self.K, self.d), th[self.K * self.d:]

    def fg(self, th):
        W, b = self.unpack(th); Z = self.F @ W.T + b; lse = logsumexp(Z, 1, keepdims=True); P = np.exp(Z - lse)
        ce = -(self.Y * (Z - lse)).sum(1)
        f = (self.C * (self.a * ce).sum() + 0.5 * (W ** 2).sum()) * self.s
        R = self.C * self.a[:, None] * (P - self.Y)
        self._P = P; self._th = th.copy()
        return f, np.r_[((R.T @ self.F) + W).ravel() * self.s, R.sum(0) * self.s]

    def hessp(self, th, v):
        if self._th is None or not np.array_equal(self._th, th):
            self.fg(th)
        P = self._P; VW, vb = self.unpack(v); dZ = self.F @ VW.T + vb
        J = P * dZ - P * (P * dZ).sum(1, keepdims=True)
        R = self.C * self.a[:, None] * J
        return np.r_[((R.T @ self.F) + VW).ravel() * self.s, R.sum(0) * self.s]


def logits(F, W, b):
    return np.asarray(F, dtype=np.float64) @ W.T + b


def logprob_full(F, W, b, classes, nC):
    Z = logits(F, W, b); L = np.full((len(F), nC), -np.inf); L[:, classes] = Z - logsumexp(Z, 1, keepdims=True); return L


def cg_newton(ob, th, g, rtol, maxiter):
    """共轭梯度解 H d = g (H 半正定, 截距方向奇异但 g 与之正交)。返回残差最小的迭代 d、其相对残差、总迭代数。"""
    d = np.zeros_like(g); r = g.copy(); p = r.copy(); rr = r @ r; g2 = np.sqrt(rr)
    if g2 == 0:
        return d, 0.0, 0
    best = (1.0, d.copy())
    for k in range(1, maxiter + 1):
        Hp = ob.hessp(th, p); pHp = p @ Hp
        if not np.isfinite(pHp) or pHp <= 0:
            return best[1], best[0], k
        al = rr / pHp; d += al * p; r -= al * Hp; rn = r @ r; rel = np.sqrt(rn) / g2
        if rel < best[0]:
            best = (rel, d.copy())
        if rel < rtol:
            return best[1], best[0], k
        p = r + (rn / rr) * p; rr = rn
    return best[1], best[0], maxiter


def cen(Z):
    return Z - Z.mean(1, keepdims=True)


def fit_refine(model, C_, Ftr, ytr, a, Fev, nC, accept=None, raise_on_fail=True):
    """返回 dict: 初始与精细的折外 log 概率 (float64)、预测类别 (float64 上 argmax)、拟合与验收记录。"""
    acc = dict(ACCEPT, **(accept or {}))
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        sk = LogisticRegression(C=C_, max_iter=3000).fit(Ftr, ytr, sample_weight=a)
    cw = int(sum(issubclass(x.category, ConvergenceWarning) for x in w)); t_init = time.time() - t0
    cls = sk.classes_.copy(); W0, b0 = sk.coef_.astype(np.float64).copy(), sk.intercept_.astype(np.float64).copy()
    L0 = np.full((len(Fev), nC), -np.inf); L0[:, cls] = sk.predict_log_proba(Fev)
    ob = Obj(Ftr, ytr, a, cls, C_); th0 = np.r_[W0.ravel(), b0]; f0, g0 = ob.fg(th0)
    t1 = time.time()
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter("always")
        r = minimize(lambda t: ob.fg(t), th0, jac=True, hessp=ob.hessp, method="trust-ncg", options=dict(gtol=GTOL_INTERNAL, maxiter=MAXITER))
    refine_warn = "; ".join(sorted({f"{x.category.__name__}: {x.message}" for x in w2}))
    th1 = r.x.copy(); f1, g1 = ob.fg(th1); W1, b1 = ob.unpack(th1)
    L1 = logprob_full(Fev, W1, b1, cls, nC)
    Ztr1 = logits(Ftr, W1, b1); Zev1 = logits(Fev, W1, b1)
    d, cg_res, cg_it = cg_newton(ob, th1, g1, acc["cg_rtol"], acc["cg_maxiter"])
    dW, db = ob.unpack(d)
    newton_logit = float(max(np.abs(cen(logits(Ftr, dW, db))).max(), np.abs(cen(logits(Fev, dW, db))).max())) if np.all(np.isfinite(d)) else np.inf
    newton_decrement2 = float(g1 @ d)
    t_ref = time.time() - t1
    gmax1 = float(np.abs(g1).max())
    A1 = gmax1 < acc["gmax"]
    A2 = bool(f1 <= f0 + acc["obj_rel_tol"] * max(1.0, abs(f0)))
    A3 = bool(np.all(np.isfinite(th1)) and np.all(np.isfinite(g1)) and np.isfinite(f1) and np.isfinite(f0) and np.all(np.isfinite(Ztr1)) and np.all(np.isfinite(Zev1))
              and np.all(np.isfinite(L1[:, cls])))
    M_newton = bool(cg_res < acc["cg_rtol"] and newton_logit < acc["newton_logit"])     # 监测, 不作验收
    status = int(r.status)
    verdict = STATUS_OK.get(status, "stop_status") if (A1 and A2 and A3) else "stop_acceptance"
    if status not in STATUS_OK:
        verdict = "stop_status"
    info = dict(model=model, C=float(C_), n_train=int(len(ytr)), n_eval=int(len(Fev)),
                init_n_iter=int(np.max(sk.n_iter_)), init_conv_warn=cw, init_obj=f0, init_gmax=float(np.abs(g0).max()),
                refine_status=status, refine_message=str(r.message), refine_success_flag=bool(r.success), refine_nit=int(r.nit),
                refine_nfev=int(r.nfev), refine_warnings=refine_warn, refine_obj=f1, refine_gmax=gmax1, refine_g2=float(np.sqrt(g1 @ g1)),
                obj_rel_change=(f0 - f1) / max(1.0, abs(f0)), newton_step_logit_max=newton_logit, newton_decrement2=newton_decrement2,
                cg_rel_residual=float(cg_res), cg_iter=int(cg_it),
                A1_gmax=bool(A1), A2_obj=A2, A3_finite=A3, monitor_newton_ok=M_newton, verdict=verdict, t_init=t_init, t_refine=t_ref)
    if verdict.startswith("stop") and raise_on_fail:
        raise SolverAcceptanceError(info)
    return dict(info=info, classes=cls, L0=L0, L1=L1, pred0=L0.argmax(1), pred1=L1.argmax(1), W0=W0, b0=b0, W1=W1, b1=b1)
