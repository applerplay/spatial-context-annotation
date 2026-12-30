"""
79. 图对照的完整版  —— DLPFC, leave-one-individual-out, 与 55b/75 同协议
需与 dlpfc_common.py (v9 版) 放在同一目录, 在 spatial_diff 环境运行。

A. 训练图 × 测试图 二维对照 (每个模型训练一次, 在多种测试图上评估):
     训练图 ∈ {real, outdeg(原"degree-preserving", 实为固定出度), strict(严格保度, 双边交换), rand}
     测试图 ∈ {real, strict, rand, none(无邻居)}
B. 度序列核查: 各类随机图与真实图的逐点度差 (证明 strict 完全保度, outdeg 只保出度)
C. 验证集敏感性: 不用 15% 随机验证点早停, 改为固定 100 轮 (train real / strict / rand, test real)
D. 逐纯度桶: 每桶的点数、类别组成、accuracy 与 balanced accuracy (real 训练 + real 测试 vs 无图 logistic)
E. 阈值敏感性曲线 (重画 Fig. S2): purity < t 子集上 real − rand 的准确率差, t = 0.5..0.95, 逐切片配对
F. 逐个体 (donor) 效应表: 每个比较给出 3 个个体各自的均值, 以及切片层面的统计 (标明依赖结构)

输出 (OUT 目录):
  79_graph_controls_persection.csv  79_degree_check.csv  79_perbin_composition.csv
  79_threshold_curve.csv  79_donor_table.csv  79_FigS1_graph_controls.png/.pdf  79_FigS2_threshold.png/.pdf
运行时间: 3 折 × 3 种子 × (4 个训练图 + 3 个固定轮数) ≈ 63 次训练, RTX 4090 上约 15–25 分钟。
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score as AC

OUT = C.OUT
SEEDS = [0, 1, 2]
TRAIN_G = ["real", "outdeg", "strict", "rand"]
TEST_G = ["real", "strict", "rand", "none"]
FIXED_EP = 100
THRESH = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

C.log("=" * 70); C.log("79. 图对照完整版 (DLPFC, leave-one-individual-out)"); C.log("=" * 70)
DATA, have = C.load_dlpfc()

# ---------------- B. 度序列核查 ----------------
deg_rows = []
for s in have[:3] + have[-3:]:
    coo = DATA[s]["coo"]; n = len(coo)
    dr = C.degree_vector(C.e_real(coo), n)
    for g in ["outdeg", "strict", "rand"]:
        dg = C.degree_vector(C.edges_for(coo, g, seed=0), n)
        deg_rows.append(dict(section=s, graph=g, n_nodes=n, edges_real=int(dr.sum()), edges_rand=int(dg.sum()),
                             deg_sd_real=dr.std(), deg_sd_rand=dg.std(),
                             max_abs_deg_diff=int(np.abs(dg - dr).max()), mean_abs_deg_diff=float(np.abs(dg - dr).mean()),
                             frac_nodes_same_degree=float((dg == dr).mean())))
DEG = pd.DataFrame(deg_rows); DEG.to_csv(os.path.join(OUT, "79_degree_check.csv"), index=False)
print("\n[B] 度序列核查 (逐点度 = SAGE 均值聚合时的邻居数)")
print(DEG.groupby("graph")[["max_abs_deg_diff", "mean_abs_deg_diff", "frac_nodes_same_degree", "deg_sd_real", "deg_sd_rand"]]
      .mean().round(3).to_string())

# ---------------- A/C/D/E 主循环 ----------------
rows = []; comp_rows = []; thr_rows = []
for held in C.SUBJECTS:
    f = C.build_fold(DATA, have, held)
    # 无图 logistic (逐桶对照)
    clf = LogisticRegression(max_iter=2000).fit(f["Etr"], f["ytr"])
    for b in f["te"]:
        p = clf.predict(b["X"])
        rows.append(dict(held=held, section=b["section"], seed=-1, model="logistic", train_graph="none",
                         test_graph="none", protocol="early_stop", **C.eval_section(b["y"], p, b["pur"], bins=True)))
    for sd in SEEDS:
        preds_keep = {}
        for g in TRAIN_G:
            m = C.train_sage(f["Etr"], f["trs_coo"], f["ytr"], f["nc"], sd, g)
            for tg in TEST_G:
                for b in f["te"]:
                    p = C.sage_proba(m, b["X"], b["coo"], test_graph=tg, seed=sd).argmax(1)
                    rows.append(dict(held=held, section=b["section"], seed=sd, model="sage", train_graph=g,
                                     test_graph=tg, protocol="early_stop", **C.eval_section(b["y"], p, b["pur"], bins=True)))
                    if tg == "real" and g in ("real", "rand", "strict"):
                        preds_keep[(g, b["section"])] = p
        for g in ["real", "strict", "rand"]:
            m = C.train_sage(f["Etr"], f["trs_coo"], f["ytr"], f["nc"], sd, g, fixed_epochs=FIXED_EP)
            for b in f["te"]:
                p = C.sage_proba(m, b["X"], b["coo"], test_graph="real").argmax(1)
                rows.append(dict(held=held, section=b["section"], seed=sd, model="sage", train_graph=g,
                                 test_graph="real", protocol=f"fixed_{FIXED_EP}ep", **C.eval_section(b["y"], p, b["pur"], bins=True)))
        # E: 阈值曲线 (real vs rand / strict, 测试图均为 real)
        for b in f["te"]:
            pr = preds_keep[("real", b["section"])]
            for ctrl in ["rand", "strict"]:
                pc = preds_keep[(ctrl, b["section"])]
                for t in THRESH:
                    mk = b["pur"] < t
                    if mk.sum() >= 10:
                        thr_rows.append(dict(held=held, section=b["section"], seed=sd, control=ctrl, threshold=t,
                                             n=int(mk.sum()), gain=AC(b["y"][mk], pr[mk]) - AC(b["y"][mk], pc[mk])))
        # D: 逐桶类别组成 (只记一次: seed 0)
        if sd == 0:
            for b in f["te"]:
                for i, lab in enumerate(C.BLAB):
                    mb = (b["pur"] >= C.EDGES[i]) & (b["pur"] < C.EDGES[i + 1])
                    cnt = np.bincount(b["y"][mb], minlength=f["nc"])
                    comp_rows.append(dict(held=held, section=b["section"], bin=lab, n=int(mb.sum()),
                                          **{f"frac_{c}": (cnt[j] / max(mb.sum(), 1)) for j, c in enumerate(f["classes"])}))
        C.log(f"  留 {held} seed {sd} 完成")

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "79_graph_controls_persection.csv"), index=False)
COMP = pd.DataFrame(comp_rows); COMP.to_csv(os.path.join(OUT, "79_perbin_composition.csv"), index=False)
THR = pd.DataFrame(thr_rows); THR.to_csv(os.path.join(OUT, "79_threshold_curve.csv"), index=False)

# ---------------- 汇总 ----------------
pd.set_option("display.width", 220)
S = (R[R.model == "sage"].groupby(["protocol", "train_graph", "test_graph", "held", "section"], as_index=False)
     [["bAcc", "acc", "acc_boundary", "acc_core"]].mean())
print("\n" + "=" * 90); print("[A] 训练图 × 测试图 (早停协议; 切片均值 ± 切片间 sd; 括号内为 3 个个体各自的均值)"); print("=" * 90)
E = S[S.protocol == "early_stop"]
mat = E.pivot_table(index="train_graph", columns="test_graph", values="bAcc", aggfunc="mean").reindex(index=TRAIN_G, columns=TEST_G)
print(mat.round(3).to_string())
key = lambda tg, gg: E[(E.train_graph == tg) & (E.test_graph == gg)].set_index("section").sort_index()


def donor_means(T):
    return ";".join(f"{v:.3f}" for v in T.groupby("held")["bAcc"].mean().values)


for tg in TRAIN_G:
    for gg in TEST_G:
        T = key(tg, gg)
        print(f"  train={tg:7s} test={gg:7s} bAcc={T.bAcc.mean():.3f}±{T.bAcc.std():.3f}  (个体: {donor_means(T)})")

COMPS = [("real/real − strict/real (严格保度训练图)", ("real", "real"), ("strict", "real")),
         ("real/real − outdeg/real (固定出度训练图, 原 Table S2)", ("real", "real"), ("outdeg", "real")),
         ("real/real − rand/real", ("real", "real"), ("rand", "real")),
         ("strict/real − rand/real (度序列的贡献)", ("strict", "real"), ("rand", "real")),
         ("outdeg/real − strict/real", ("outdeg", "real"), ("strict", "real")),
         ("real/real − real/strict (推理阶段空间结构)", ("real", "real"), ("real", "strict")),
         ("real/real − real/rand (推理阶段空间结构)", ("real", "real"), ("real", "rand")),
         ("real/real − real/none (推理阶段去掉邻居)", ("real", "real"), ("real", "none")),
         ("strict/strict − rand/rand", ("strict", "strict"), ("rand", "rand"))]
st_rows = []
print("\n" + "=" * 110)
print("[F] 关键比较: 效应量 + 个体层面方向 (主证据) | 切片层面检验 (探索性: 12 张切片嵌套于 3 个个体, 不独立)")
print("=" * 110)
for name, A_, B_ in COMPS:
    a, b = key(*A_), key(*B_)
    d = (a.bAcc - b.bAcc.loc[a.index]).values
    s = C.paired_summary(d, groups=a["held"].values)
    s.update(comparison=name); st_rows.append(s)
    print(f"  {name:48s} Δ={s['mean_diff']:+.3f}  个体均值 [{s['group_means']}] ({s['groups_positive']} 为正)  "
          f"切片 {s['n_positive']}/12  95%CI[{s['ci95_lo']:+.3f},{s['ci95_hi']:+.3f}]  Wilcoxon p={s['p_wilcoxon']:.4f}")
print("  注: 只有 3 个个体时, 个体层面双侧精确符号翻转检验的最小 p = 0.25; 切片层面 p 值只描述这 3 个个体内部的一致性。")

print("\n[C] 验证集敏感性 (测试图 real): 早停 vs 固定 100 轮")
for g in ["real", "strict", "rand"]:
    e1 = S[(S.protocol == "early_stop") & (S.train_graph == g) & (S.test_graph == "real")].bAcc.mean()
    e2 = S[(S.protocol == f"fixed_{FIXED_EP}ep") & (S.train_graph == g) & (S.test_graph == "real")].bAcc.mean()
    print(f"  train={g:7s}  早停 {e1:.3f}   固定{FIXED_EP}轮 {e2:.3f}")
F1 = S[(S.protocol == f"fixed_{FIXED_EP}ep") & (S.test_graph == "real")]
a, b = F1[F1.train_graph == "real"].set_index("section"), F1[F1.train_graph == "strict"].set_index("section")
d = (a.bAcc - b.bAcc.loc[a.index]).values; s = C.paired_summary(d, groups=a["held"].values)
s.update(comparison=f"固定{FIXED_EP}轮: real − strict"); st_rows.append(s)
print(f"  固定{FIXED_EP}轮 real − strict: Δ={s['mean_diff']:+.3f} 个体均值 [{s['group_means']}] 切片 {s['n_positive']}/12")
pd.DataFrame(st_rows).to_csv(os.path.join(OUT, "79_donor_table.csv"), index=False)

print("\n[D] 逐纯度桶 (real 训练 + real 测试 SAGE vs 无图 logistic; 切片均值)")
B = R[((R.model == "sage") & (R.train_graph == "real") & (R.test_graph == "real") & (R.protocol == "early_stop")) | (R.model == "logistic")]
for mdl in ["sage", "logistic"]:
    sub = B[B.model == mdl]
    line = "  ".join(f"{lab}: n={sub[f'n_{lab}'].mean():.0f} acc={sub[f'acc_{lab}'].mean():.3f} bAcc={sub[f'bacc_{lab}'].mean():.3f}"
                     for lab in C.BLAB)
    print(f"  {mdl:8s} {line}")
cc = COMP.groupby("bin")[[c for c in COMP.columns if c.startswith("frac_")]].mean().reindex(C.BLAB)
print("  各桶类别组成 (切片平均):"); print(cc.round(2).to_string())

# ---------------- 图 ----------------
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    DONOR_C = {"subj1": "#4C72B0", "subj2": "#DD8452", "subj3": "#55A868"}
    conds = [("rand", "real", "fully random"), ("outdeg", "real", "out-degree\nfixed"), ("strict", "real", "strict\ndegree-preserving"),
             ("real", "real", "real graph")]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    secs = list(key("real", "real").index)
    jit = {sec: (k_ % 4 - 1.5) * 0.08 + (k_ // 4 - 1) * 0.02 for k_, sec in enumerate(secs)}
    for j, (tg, gg, lab) in enumerate(conds):
        T = key(tg, gg)
        ax.bar(j, T.bAcc.mean(), color="#CFCFE6" if tg != "real" else "#5B4B8A", width=0.62, zorder=1)
        for sec, r in T.iterrows():
            ax.scatter(j + jit[sec], r.bAcc, s=14, color=DONOR_C[r.held], zorder=3, edgecolor="white", lw=0.4)
        ax.text(j, T.bAcc.max() + 0.03, f"{T.bAcc.mean():.2f}", ha="center", fontsize=8, fontweight="bold")
    for sec in secs:
        ys = [key(tg, gg).loc[sec, "bAcc"] for tg, gg, _ in conds]
        ax.plot([j + jit[sec] for j in range(4)], ys, color="0.8", lw=0.5, zorder=2)
    ax.set_xticks(range(4)); ax.set_xticklabels([c[2] for c in conds]); ax.set_ylabel("Balanced accuracy (per section)")
    ax.set_ylim(0, max(0.75, key("real", "real").bAcc.max() + 0.10))
    for dn, col in DONOR_C.items(): ax.scatter([], [], color=col, s=14, label=dn.replace("subj", "donor "))
    ax.legend(frameon=False, fontsize=7, loc="lower right"); ax.set_title("Training-graph controls (test graph = real)", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(os.path.join(OUT, f"79_FigS1_graph_controls.{ext}"), dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for ctrl, col, lab in [("rand", "#5B4B8A", "real − fully random"), ("strict", "#C44E52", "real − strict degree-preserving")]:
        T = THR[THR.control == ctrl].groupby(["section", "held", "threshold"], as_index=False).gain.mean()
        mu = T.groupby("threshold").gain.mean(); lo, hi = [], []
        for t in THRESH:
            sub = T[T.threshold == t]; ci = C.hier_boot_ci(sub.gain.values, sub.held.values, n_boot=4000)
            lo.append(ci[0]); hi.append(ci[1])
        ax.plot(THRESH, mu.reindex(THRESH).values, "-o", color=col, ms=4, label=lab)
        ax.fill_between(THRESH, lo, hi, color=col, alpha=0.15, lw=0)
    ax.axhline(0, color="0.5", ls=":", lw=0.8); ax.invert_xaxis()
    ax.set_xlabel("Boundary subset: neighborhood purity <"); ax.set_ylabel("Accuracy gain (test graph = real)")
    ax.legend(frameon=False, fontsize=7); fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(os.path.join(OUT, f"79_FigS2_threshold.{ext}"), dpi=300)
    plt.close(fig)
    print("\n[E] 阈值曲线 (切片均值):")
    print(THR.groupby(["control", "threshold"]).gain.mean().unstack(0).round(3).to_string())
except Exception as e:
    print("画图失败 (不影响 CSV):", repr(e))
print("\n[已存] 79_*.csv 与 79_FigS1/79_FigS2 图")
