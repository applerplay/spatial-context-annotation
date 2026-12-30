"""
81. 只读已存结果, 不训练 (spatial_diff 环境, 需 dlpfc_common.py 同目录)
A. 逐个体 / 逐切片效应表: 读 75_dlpfc_persection.csv
   - 每个条件: 3 个个体各自的均值 + 12 张切片的值 (可直接做 Table S9)
   - 每个比较: 个体层面效应 (3 个个体均值差) 与切片层面效应, 并给出个体层面精确符号翻转 p (最小只能到 0.25)
B. 重建 Table S7: 读 72_boundary_weighted.csv / 73_methods23.csv / 74_multiscale_grid.csv
   - 每个策略相对 "同一次运行中的基线" 计算 Δ (原表把不同脚本的基线混在一行里, 导致增量对不上)
   - 标明 "最佳配置是按留出个体的测试结果选出的" → 属于探索性搜索, 结果偏乐观
   - 报告 36 个配置的分布 (中位数、优于基线的个数), 而不只报最好的一个
输出: 81_donor_condition_table.csv  81_donor_effects.csv  81_tableS7_rebuilt.csv
"""
import os, sys, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
OUT = C.OUT
rd = lambda f: pd.read_csv(os.path.join(OUT, f), dtype={"section": str, "held": str})

# ======================= A =======================
R = rd("75_dlpfc_persection.csv")
S = R.groupby(["held", "section", "cond"], as_index=False)["bAcc"].mean()
W = S.pivot_table(index=["held", "section"], columns="cond", values="bAcc").reset_index()
conds = [c for c in ["real", "degpres", "rand", "nograph", "agg_logistic", "mm_sage", "deindiv_legit", "deindiv_oracle"] if c in W]
W[["held", "section"] + conds].round(4).to_csv(os.path.join(OUT, "81_donor_condition_table.csv"), index=False)
print("=" * 100); print("A. 逐切片 bAcc (种子平均) — 可直接作为 Table S9"); print("=" * 100)
print(W[["held", "section"] + conds].round(3).to_string(index=False))
D = W.groupby("held")[conds].mean()
print("\n个体均值:"); print(D.round(3).to_string())

COMP = [("real − degree-preserving(固定出度)", "real", "degpres"), ("real − fully random", "real", "rand"),
        ("degree-preserving − random", "degpres", "rand"), ("real − no graph", "real", "nograph"),
        ("UNI increment (mm − expr)", "mm_sage", "real"), ("aggregated − raw (logistic)", "agg_logistic", "nograph"),
        ("de-indiv legit − real", "deindiv_legit", "real"), ("de-indiv oracle − real", "deindiv_oracle", "real")]


def signflip_exact(v):
    v = np.asarray(v, float); n = len(v)
    signs = np.array(list(itertools.product([-1, 1], repeat=n)))
    null = np.abs((signs * v).mean(1)); return float((null >= abs(v.mean()) - 1e-12).mean())


rows = []
print("\n" + "=" * 100); print("个体层面 (n=3) 与切片层面 (n=12, 嵌套) 的效应"); print("=" * 100)
for name, a, b in COMP:
    if a not in W or b not in W: continue
    dd = W[a] - W[b]; dm = dd.groupby(W["held"]).mean()
    s = C.paired_summary(dd.values, groups=W["held"].values)
    rows.append(dict(comparison=name, donor1=dm.iloc[0], donor2=dm.iloc[1], donor3=dm.iloc[2], donor_mean=dm.mean(),
                     donors_same_sign=f"{int((np.sign(dm) == np.sign(dm.mean())).sum())}/3",
                     p_donor_signflip_exact=signflip_exact(dm.values),
                     section_mean=s["mean_diff"], sections_positive=f"{s['n_positive']}/12",
                     ci95_two_level=f"[{s['ci95_lo']:+.3f}, {s['ci95_hi']:+.3f}]", p_section_wilcoxon=s["p_wilcoxon"]))
    r = rows[-1]
    print(f"  {name:36s} 个体: {r['donor1']:+.3f} {r['donor2']:+.3f} {r['donor3']:+.3f} (同号 {r['donors_same_sign']}, "
          f"精确 p={r['p_donor_signflip_exact']:.2f})  切片: {r['section_mean']:+.3f} {r['sections_positive']} {r['ci95_two_level']}")
pd.DataFrame(rows).to_csv(os.path.join(OUT, "81_donor_effects.csv"), index=False)
print("  说明: 3 个个体时个体层面双侧精确检验最小 p = 0.25, 因此个体层面只能报告方向一致性与效应大小。")

# ======================= B =======================
print("\n" + "=" * 100); print("B. 重建 Table S7 (每个策略相对同一次运行的基线)"); print("=" * 100)
out = []
bins = ["<.5", ".5-.7", ".7-.85", ".85-.95", ">.95"]
try:
    T72 = pd.read_csv(os.path.join(OUT, "72_boundary_weighted.csv"))
    b0 = T72[T72.alpha == 0].iloc[0]
    for _, r in T72.iterrows():
        out.append(dict(strategy="boundary-weighted loss", config=f"alpha={r.alpha}", run="72", bAcc=r.bAcc_mean, sd=r.bAcc_std,
                        boundary=r["bin_<.5"], base_bAcc=b0.bAcc_mean, base_boundary=b0["bin_<.5"]))
except Exception as e: print("  72 读取失败:", e)
try:
    T73 = pd.read_csv(os.path.join(OUT, "73_methods23.csv"))
    b0 = T73[T73.method == "base"].iloc[0]
    for _, r in T73.iterrows():
        out.append(dict(strategy={"base": "baseline", "multiscale": "multi-scale (k=5/15/30)", "homogate": "predicted-homophily gating"}[r.method],
                        config=r.method, run="73", bAcc=r.bAcc, sd=r["std"], boundary=r["bin_<.5"],
                        base_bAcc=b0.bAcc, base_boundary=b0["bin_<.5"]))
except Exception as e: print("  73 读取失败:", e)
try:
    T74 = pd.read_csv(os.path.join(OUT, "74_multiscale_grid.csv"))
    b0 = T74[T74.cfg == "baseline_k15"].iloc[0]
    for _, r in T74.iterrows():
        out.append(dict(strategy="multi-scale grid", config=r.cfg, run="74", bAcc=r.bAcc, sd=r["std"], boundary=r["bin_<.5"],
                        base_bAcc=b0.bAcc, base_boundary=b0["bin_<.5"]))
except Exception as e: print("  74 读取失败:", e)
T = pd.DataFrame(out)
if len(T):
    T["d_bAcc"] = T.bAcc - T.base_bAcc; T["d_boundary"] = T.boundary - T.base_boundary
    T.to_csv(os.path.join(OUT, "81_tableS7_rebuilt.csv"), index=False)
    print("  三次运行的基线是否一致:")
    for run in ["72", "73", "74"]:
        sub = T[T.run == run]
        if len(sub): print(f"    run {run}: 基线 bAcc={sub.base_bAcc.iloc[0]:.3f}  边界<.5={sub.base_boundary.iloc[0]:.3f}")
    print("\n  Table S7 所列各行 (Δ 均相对同一次运行的基线):")
    picks = []
    if (T.run == "72").any():
        sub = T[(T.run == "72") & (T.config != "alpha=0.0")]; picks.append(sub.loc[sub.bAcc.idxmax()])
    if (T.run == "73").any():
        picks += [T[(T.run == "73") & (T.config == "homogate")].iloc[0], T[(T.run == "73") & (T.config == "multiscale")].iloc[0]]
    if (T.run == "74").any():
        sub = T[(T.run == "74") & (T.config != "baseline_k15")]; picks.append(sub.loc[sub.bAcc.idxmax()])
    for r in picks:
        print(f"    {r.strategy:30s} {r.config:28s} bAcc={r.bAcc:.3f}±{r.sd:.3f} (基线 {r.base_bAcc:.3f}, Δ={r.d_bAcc:+.3f})  "
              f"边界<.5={r.boundary:.3f} (基线 {r.base_boundary:.3f}, Δ={r.d_boundary:+.3f})")
    if (T.run == "74").any():
        g = T[(T.run == "74") & (T.config != "baseline_k15")]
        print(f"\n  36 配置分布: Δ bAcc 中位数 {g.d_bAcc.median():+.3f} [{g.d_bAcc.min():+.3f}, {g.d_bAcc.max():+.3f}], "
              f"{int((g.d_bAcc > 0).sum())}/{len(g)} 个高于基线; Δ 边界 中位数 {g.d_boundary.median():+.3f}, 最大 {g.d_boundary.max():+.3f}")
    if (T.run == "72").any():
        g = T[(T.run == "72") & (T.config != "alpha=0.0")]
        print(f"  边界加权 4 个 alpha: Δ bAcc {', '.join(f'{v:+.3f}' for v in g.d_bAcc)}; Δ 边界 {', '.join(f'{v:+.3f}' for v in g.d_boundary)}")
    print("\n  注意: 72 的最佳 alpha 与 74 的最佳配置都是按留出个体的测试 bAcc 选出的 (脚本中 max/idxmax 作用于测试结果),")
    print("        所以 '最佳' 行是乐观估计; 这是探索性搜索, 应以全部配置的分布为准。")
print("\n[已存] 81_donor_condition_table.csv / 81_donor_effects.csv / 81_tableS7_rebuilt.csv")
