"""
77. 汇总 75 / 76 / 76b 的已存结果 (不重新训练任何模型), 在 spatial_diff 环境运行即可。
需要同目录: dlpfc_common.py
读取 (OUT 目录):
  76_label_transfer_persection.csv, 76b_scanvi_persection.csv,
  75_dlpfc_persection.csv, 75_consistency_vs_gain.csv
输出:
  77_baselines_final.csv       —— 标签迁移总表 (含 scANVI, Holm 校正)
  77_consistency_variants.csv  —— 一致性→增益 的稳健性变体
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
from scipy.stats import spearmanr

OUT = C.OUT
rd = lambda f: pd.read_csv(os.path.join(OUT, f), dtype={"section": str, "held": str})

# ============ A. 标签迁移总表 ============
R = rd("76_label_transfer_persection.csv")
fb = os.path.join(OUT, "76b_scanvi_persection.csv")
if os.path.exists(fb):
    R = pd.concat([R, rd("76b_scanvi_persection.csv")], ignore_index=True)
else:
    print("!! 未找到 76b_scanvi_persection.csv, 总表不含 scANVI")
S = R.groupby(["method", "variant", "held", "section"], as_index=False)[["bAcc", "acc_boundary", "acc_core"]].mean()
ORDER = [m for m in ["logistic", "pca_knn", "harmony_knn", "stellar", "scanvi", "expr_sage"] if m in set(S.method)]
tab = lambda m, v: S[(S.method == m) & (S.variant == v)].set_index("section").sort_index()
ref = tab("expr_sage", "raw"); ref_s = tab("expr_sage", "+smooth")
secs = ref.index
held = ref["held"]


def cmp(A, B, col="bAcc"):
    ok = A.loc[secs, col].notna() & B.loc[secs, col].notna()
    d = (A.loc[secs, col] - B.loc[secs, col])[ok].values
    return C.paired_summary(d, groups=held[ok].values)


rows = []
for m in ORDER:
    raw, smo = tab(m, "raw"), tab(m, "+smooth")
    st_sm = cmp(smo, raw)
    for v, T in [("raw", raw), ("+smooth", smo)]:
        r = dict(method=m, variant=v, n=len(secs),
                 bAcc_mean=T.loc[secs, "bAcc"].mean(), bAcc_sd=T.loc[secs, "bAcc"].std(),
                 boundary=T.loc[secs, "acc_boundary"].mean(), core=T.loc[secs, "acc_core"].mean())
        if v == "+smooth":
            r.update(d_smooth=st_sm["mean_diff"], d_smooth_lo=st_sm["ci95_lo"], d_smooth_hi=st_sm["ci95_hi"],
                     p_smooth=st_sm["p_wilcoxon"], smooth_pos=f"{st_sm['n_positive']}/{st_sm['n']}",
                     smooth_groups=st_sm["groups_positive"])
        if not (m == "expr_sage" and v == "raw"):
            s = cmp(T, ref); sb = cmp(T, ref, "acc_boundary")
            r.update(vs_sage=s["mean_diff"], vs_lo=s["ci95_lo"], vs_hi=s["ci95_hi"], p_vs=s["p_wilcoxon"],
                     vs_pos=f"{s['n_positive']}/{s['n']}", vs_groups=s["groups_positive"],
                     vs_sage_boundary=sb["mean_diff"], vs_b_lo=sb["ci95_lo"], vs_b_hi=sb["ci95_hi"],
                     p_vs_boundary=sb["p_wilcoxon"], n_boundary=sb["n"])
            if v == "+smooth" and m != "expr_sage":
                s2 = cmp(T, ref_s)
                r.update(vs_sage_smooth=s2["mean_diff"], p_vs_sage_smooth=s2["p_wilcoxon"])
        rows.append(r)
F = pd.DataFrame(rows)
mask = F["p_vs"].notna() & (F["method"] != "expr_sage")
F.loc[mask, "p_vs_holm"] = C.holm(F.loc[mask, "p_vs"].values)
F.to_csv(os.path.join(OUT, "77_baselines_final.csv"), index=False)

pd.set_option("display.width", 250)
print("=" * 118)
print("A. 标签迁移总表 (DLPFC, leave-one-individual-out, 统计单位 = 切片 n=12; 参照 = expr-SAGE raw)")
print("=" * 118)
print(f"{'method':12s}{'variant':9s}{'bAcc':>14s}{'边界<.5':>9s}{'核心':>7s} | {'Δsmooth [95%CI] p':>30s} | "
      f"{'vs expr-SAGE [95%CI]':>26s}{'p':>8s}{'Holm p':>8s}{'正向':>7s} | {'边界 vs SAGE':>13s}{'p':>8s}")
for _, r in F.iterrows():
    b = "{:.3f}±{:.3f}".format(r.bAcc_mean, r.bAcc_sd)
    sm = ("{:+.3f} [{:+.3f},{:+.3f}] {:.4f}".format(r.d_smooth, r.d_smooth_lo, r.d_smooth_hi, r.p_smooth)
          if pd.notna(r.get("d_smooth")) else "")
    if pd.notna(r.get("vs_sage")):
        vs = "{:+.3f} [{:+.3f},{:+.3f}]".format(r.vs_sage, r.vs_lo, r.vs_hi)
        pv = f"{r.p_vs:.4f}"; ph = f"{r.p_vs_holm:.4f}" if pd.notna(r.get("p_vs_holm")) else ""
        pos = r.vs_pos; vb = "{:+.3f}".format(r.vs_sage_boundary); pb = f"{r.p_vs_boundary:.4f}"
    else:
        vs, pv, ph, pos, vb, pb = "(参照)", "", "", "", "", ""
    print(f"{r.method:12s}{r.variant:9s}{b:>14s}{r.boundary:>9.3f}{r.core:>7.3f} | {sm:>30s} | "
          f"{vs:>26s}{pv:>8s}{ph:>8s}{pos:>7s} | {vb:>13s}{pb:>8s}")
if "scanvi" in ORDER:
    r = F[(F.method == "scanvi") & (F.variant == "+smooth")].iloc[0]
    print(f"\n  scANVI+smooth vs expr-SAGE+smooth: Δ={r.vs_sage_smooth:+.3f}, Wilcoxon p={r.p_vs_sage_smooth:.4f}")
    print(f"  scANVI+smooth vs expr-SAGE raw: 个体方向 {r.vs_groups}; 边界<.5 基于 {int(r.n_boundary)} 张切片")

# ============ B. 一致性 → 增益: 稳健性变体 ============
print("\n" + "=" * 90); print("B. 切片级 一致性→增益 稳健性"); print("=" * 90)
PT = rd("75_consistency_vs_gain.csv")
D = rd("75_dlpfc_persection.csv")
W = D.groupby(["section", "cond"])["bAcc"].mean().unstack()
PT2 = PT.copy()
m_ = PT2.dataset == "DLPFC"
PT2.loc[m_, "gain"] = [W.loc[s, "real"] - W.loc[s, "degpres"] for s in PT2.loc[m_, "section"]]


def perm_sp(x, y, n=20000, seed=0):
    rho = spearmanr(x, y).correlation; rng = np.random.default_rng(seed)
    null = np.array([spearmanr(x, rng.permutation(y)).correlation for _ in range(n)])
    return rho, float((np.abs(null) >= abs(rho) - 1e-12).mean())


out = []
for label, P in [("DLPFC gain = real − fully random (75 原设定)", PT), ("DLPFC gain = real − degree-preserving", PT2)]:
    rho, p = perm_sp(P.consistency.values, P.gain.values)
    out.append(dict(variant=label, subset="all", n=len(P), rho=rho, p_perm=p))
    print(f"  [{label}] 全部 n={len(P)}: ρ={rho:+.2f}, 置换 p={p:.5f} (20000 次置换, 0 次超过时即 p<5e-5)")
    for ds in ["DLPFC", "Heart"]:
        sub = P[P.dataset == ds]
        if len(sub) >= 5:
            r2, p2 = perm_sp(sub.consistency.values, sub.gain.values)
            out.append(dict(variant=label, subset=ds, n=len(sub), rho=r2, p_perm=p2))
            print(f"      {ds:6s} 内部 n={len(sub)}: ρ={r2:+.2f}, 置换 p={p2:.4f}")
    # 留一数据集: 去掉任一数据集后剩余切片的相关
    for ds in P.dataset.unique():
        sub = P[P.dataset != ds]
        r3, p3 = perm_sp(sub.consistency.values, sub.gain.values)
        out.append(dict(variant=label, subset=f"without {ds}", n=len(sub), rho=r3, p_perm=p3))
        print(f"      去掉 {ds:10s} n={len(sub)}: ρ={r3:+.2f}, 置换 p={p3:.5f}")
H = PT[PT.dataset == "Heart"].sort_values("consistency")
print("\n  心脏逐切片 (一致性, 增益):  " + "; ".join(f"{s} {c:.2f} {g:+.3f}" for s, c, g in zip(H.section, H.consistency, H.gain)))
pd.DataFrame(out).to_csv(os.path.join(OUT, "77_consistency_variants.csv"), index=False)
print("\n[已存] 77_baselines_final.csv / 77_consistency_variants.csv")
