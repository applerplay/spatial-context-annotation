# -*- coding: utf-8 -*-
"""第四轮 A 的代数自检 (合成随机矩阵, float64; 不涉及任何真实数据或拟合)。
检查 (预先写定容差 1e-10, 以 logits 最大绝对差计):
  1. D [x,μ,m] 与 D_orth [x,u,v]: W_u = (W_m − W_a)/√2, W_v = (W_m + W_a)/√2 时 logits 相同, L2 范数相同, 加权目标相同
  2. D 中受限方向 W_a = −W_m = −W: 函数等于 C_arr 的 [x,d]·W, 惩罚为 2‖W‖²; 等于 C_match 的 [x,u]·(√2 W), 惩罚也为 2‖W‖²
  3. D_plus [x,d,v] 与 D 表达同一组线性函数 (给定 D 系数, 可构造 D_plus 系数使 logits 相同), 但 L2 范数一般不同
  4. 共同加性平移 h (x 的前 30 维、m、μ 同加 h): u 不变, v 增加 √2 h; D 的 logit 变化 = (β₁:₃₀ + W_m + W_a)ᵀh
输出: 打印并写 algebra_checks.csv (用 --out 指定目录)"""
import os, sys, argparse
import numpy as np, pandas as pd

R2 = np.sqrt(2.0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="."); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed); os.makedirs(a.out, exist_ok=True)
    n, p, q, C = 500, 100, 30, 11
    x = rng.normal(size=(n, p)); mu_s = rng.normal(size=(1, q)); mu = np.repeat(mu_s, n, 0); m = x[:, :q] * 0.3 + rng.normal(size=(n, q))
    d = m - mu; u = d / R2; v = (m + mu) / R2
    Wx = rng.normal(size=(p, C)); Wa = rng.normal(size=(q, C)); Wm = rng.normal(size=(q, C)); b = rng.normal(size=C)
    y = rng.integers(0, C, n); w = rng.random(n)
    def ce(L):
        L = L - L.max(1, keepdims=True); lp = L - np.log(np.exp(L).sum(1, keepdims=True)); return -(w * lp[np.arange(n), y]).sum()
    rows = []
    # 1
    LD = x @ Wx + mu @ Wa + m @ Wm + b
    Wu, Wv = (Wm - Wa) / R2, (Wm + Wa) / R2
    LO = x @ Wx + u @ Wu + v @ Wv + b
    nD = (Wx ** 2).sum() + (Wa ** 2).sum() + (Wm ** 2).sum(); nO = (Wx ** 2).sum() + (Wu ** 2).sum() + (Wv ** 2).sum()
    rows.append(dict(check="1 D ≡ D_orth: logits", value=float(np.abs(LD - LO).max())))
    rows.append(dict(check="1 D ≡ D_orth: L2 范数差", value=float(abs(nD - nO))))
    rows.append(dict(check="1 D ≡ D_orth: 目标差 (C=0.5)", value=float(abs(0.5 * ce(LD) + 0.5 * nD - (0.5 * ce(LO) + 0.5 * nO)))))
    # 2
    W = rng.normal(size=(q, C))
    L_Dr = x @ Wx + mu @ (-W) + m @ W + b; L_Carr = x @ Wx + d @ W + b; L_Cm = x @ Wx + u @ (R2 * W) + b
    rows.append(dict(check="2 D 受限 (W_a=−W_m) ≡ C_arr 函数", value=float(np.abs(L_Dr - L_Carr).max())))
    rows.append(dict(check="2 D 受限 ≡ C_match(√2W) 函数", value=float(np.abs(L_Dr - L_Cm).max())))
    rows.append(dict(check="2 惩罚: D 受限 2‖W‖² − C_match ‖√2W‖²", value=float(abs(2 * (W ** 2).sum() - ((R2 * W) ** 2).sum()))))
    rows.append(dict(check="2 惩罚: C_arr ‖W‖² 与 D 受限 2‖W‖² 之比 (应为 0.5, 非误差)", value=float((W ** 2).sum() / (2 * (W ** 2).sum())), tol_applies=False))
    # 3: 由 D 系数构造 D_plus: m = (√2 v + d)/2... 解 [μ, m] = A [d, v]: μ = (√2 v − d)/2, m = (√2 v + d)/2
    Wd_p = (Wm - Wa) / 2; Wv_p = (Wa + Wm) / R2
    LP = x @ Wx + d @ Wd_p + v @ Wv_p + b
    rows.append(dict(check="3 D_plus 可表达 D 的函数", value=float(np.abs(LD - LP).max())))
    nP = (Wx ** 2).sum() + (Wd_p ** 2).sum() + (Wv_p ** 2).sum()
    rows.append(dict(check="3 同一函数下 D_plus 与 D 的 L2 范数差 (一般非 0, 非误差)", value=float(nP - nD), tol_applies=False))
    # 4
    h = rng.normal(size=(1, q)); x2 = x.copy(); x2[:, :q] += h; m2 = m + h; mu2 = mu + h
    u2 = (m2 - mu2) / R2; v2 = (m2 + mu2) / R2
    rows.append(dict(check="4 平移: u 不变", value=float(np.abs(u2 - u).max())))
    rows.append(dict(check="4 平移: v 增加 √2h", value=float(np.abs(v2 - v - R2 * h).max())))
    LD2 = x2 @ Wx + mu2 @ Wa + m2 @ Wm + b; pred = (h @ (Wx[:q] + Wm + Wa)).ravel()
    rows.append(dict(check="4 平移: D 的 logit 变化 = (β₁:₃₀+W_m+W_a)ᵀh", value=float(np.abs((LD2 - LD) - pred[None, :]).max())))
    R = pd.DataFrame(rows); R["tol_applies"] = R.get("tol_applies", True).fillna(True).astype(bool)
    R["pass"] = np.where(R.tol_applies, R.value.abs() < 1e-10, True)
    R.to_csv(os.path.join(a.out, "algebra_checks.csv"), index=False); print(R.to_string(index=False))
    ok = bool(R["pass"].all()); print("代数自检全部通过:", ok); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
