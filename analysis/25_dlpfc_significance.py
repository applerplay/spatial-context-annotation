"""
75. 关键结论的配对显著性检验 (需与 dlpfc_common.py 放在同一目录)

A. DLPFC (重跑, 与 55b/44b/66b 同协议: leave-one-individual-out, train-only 预处理)
   逐【测试切片】记录 bAcc (3 seeds 取均值), 统计单位 = 切片 (n=12, 嵌套于 3 个个体)
   比较:
     C1 real − degree-preserving     (Table S2 主因果对照)
     C2 real − fully random
     C3 degree-preserving − random   (预期不显著: 度分布无贡献)
     C4 real − no graph (logistic)
     C5 mm-SAGE − expr-SAGE          (UNI 增量, 预期显著为负)
     C6 aggregated − raw logistic    (Table S6 跨个体迁移)
     C7 de-indiv legit − real        (预期不显著)
     C8 de-indiv oracle − real       (Fig 4D "even oracle hurts")
   检验: Wilcoxon 符号秩(精确) + 精确符号翻转置换 + 两级自助法 95% CI + 个体方向一致数; Holm 校正

B. 心脏: 读 67_kuppe_paired.csv (逐切片 real vs shuffled), n=7
C. 全身: 读 12_results.csv, 按折配对 sage vs sage_shuf (n=4 张切片, 每折 3 种子取均值)
D. 切片级 "标签一致性 → 空间增益" 相关 (心脏 7 + 全身 4 + DLPFC 12 = 23 张切片)

输出: 75_dlpfc_persection.csv / 75_significance.csv / 75_consistency_vs_gain.csv
"""
import os, glob, re, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as BA

OUT = C.OUT
SEEDS = [0, 1, 2]
KD = "/mnt/e/spatial_diff/dataset/kuppe_heart"
PRED = os.path.join(OUT, "preds")

# ======================= A. DLPFC 重跑 =======================
C.log("=" * 70); C.log("A. DLPFC 逐切片重跑 (leave-one-individual-out)"); C.log("=" * 70)
DATA, have = C.load_dlpfc(with_uni=True)
rows = []
pooled = {}          # 每折合并 4 张切片的 bAcc, 用于与 Table S2 核对

def add(cond, fold, seed, preds_by_sec):
    ys = []; ps = []
    for b in fold["te"]:
        p = preds_by_sec[b["section"]]
        rows.append(dict(held=fold["held"], section=b["section"], seed=seed, cond=cond,
                         bAcc=BA(b["y"], p), consistency=float(b["pur"].mean())))
        ys.append(b["y"]); ps.append(p)
    pooled.setdefault(cond, []).append(BA(np.concatenate(ys), np.concatenate(ps)))

for held in C.SUBJECTS:
    f = C.build_fold(DATA, have, held, with_uni=True)
    fd = C.build_fold(DATA, have, held, deindiv=True)
    # --- 无图 logistic 与 聚合特征 logistic (确定性, 与种子无关, 记为 seed=-1) ---
    clf = LogisticRegression(max_iter=2000).fit(f["Etr"], f["ytr"])
    add("nograph", f, -1, {b["section"]: clf.predict(b["X"]) for b in f["te"]})
    Xagg_tr = np.vstack([C.aggregate(f["Etr"][f["sec_tr"] == s], DATA[s]["coo"]) for s in f["trs"]])
    # sec_tr 顺序与 Etr 行顺序一致(均按 trs 顺序拼接), 聚合后重新按同顺序拼接
    clf_a = LogisticRegression(max_iter=2000).fit(Xagg_tr, f["ytr"])
    add("agg_logistic", f, -1, {b["section"]: clf_a.predict(C.aggregate(b["X"], b["coo"])) for b in f["te"]})
    for sd in SEEDS:
        for g in ["real", "degpres", "rand"]:
            m = C.train_sage(f["Etr"], f["trs_coo"], f["ytr"], f["nc"], sd, g)
            add(g, f, sd, {b["section"]: C.sage_proba(m, b["X"], b["coo"]).argmax(1) for b in f["te"]})
        Xm = np.hstack([f["Etr"], f["Utr"]])
        m = C.train_sage(Xm, f["trs_coo"], f["ytr"], f["nc"], sd, "real")
        add("mm_sage", f, sd, {b["section"]: C.sage_proba(m, np.hstack([b["X"], b["U"]]), b["coo"]).argmax(1)
                               for b in f["te"]})
        m = C.train_sage(fd["Etr"], fd["trs_coo"], fd["ytr"], fd["nc"], sd, "real")
        add("deindiv_legit", fd, sd, {b["section"]: C.sage_proba(m, b["X"], b["coo"]).argmax(1) for b in fd["te"]})
        add("deindiv_oracle", fd, sd, {b["section"]: C.sage_proba(m, b["X_oracle"], b["coo"]).argmax(1)
                                       for b in fd["te"]})
    C.log(f"  留 {held} 完成")

R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "75_dlpfc_persection.csv"), index=False)

print("\n" + "=" * 70); print("核对: 每折合并 bAcc 均值 (应与 Table S2 / S6 / Fig4D 一致)"); print("=" * 70)
EXPECT = dict(real=0.531, degpres=0.341, rand=0.335, nograph=0.374, mm_sage=0.425,
              agg_logistic=0.501, deindiv_legit=0.535, deindiv_oracle=0.450)
for k, v in pooled.items():
    print(f"  {k:16s} {np.mean(v):.3f} ± {np.std(v):.3f}   (论文值 {EXPECT.get(k, float('nan')):.3f})")

# 切片级(种子取均值)
S = R.groupby(["held", "section", "cond"], as_index=False)["bAcc"].mean()
W = S.pivot_table(index=["held", "section"], columns="cond", values="bAcc").reset_index()
COMP = [("C1 real − degree-preserving", "real", "degpres"),
        ("C2 real − fully random", "real", "rand"),
        ("C3 degree-preserving − random", "degpres", "rand"),
        ("C4 real − no graph", "real", "nograph"),
        ("C5 mm-SAGE − expr-SAGE (UNI)", "mm_sage", "real"),
        ("C6 aggregated − raw (logistic)", "agg_logistic", "nograph"),
        ("C7 de-indiv legit − real", "deindiv_legit", "real"),
        ("C8 de-indiv oracle − real", "deindiv_oracle", "real")]
stats = []
for name, a, b in COMP:
    d = (W[a] - W[b]).values
    s = C.paired_summary(d, groups=W["held"].values)
    s.update(dataset="DLPFC", comparison=name, unit="section (n=12, nested in 3 individuals)")
    stats.append(s)
padj = C.holm([s["p_wilcoxon"] for s in stats])
for s, p in zip(stats, padj): s["p_wilcoxon_holm"] = float(p)

# ======================= B. 心脏 =======================
C.log("\nB. 心脏 (67_kuppe_paired.csv)")
heart_rows = []
fp = os.path.join(OUT, "67_kuppe_paired.csv")
if os.path.exists(fp):
    H = pd.read_csv(fp)
    d = (H["real"] - H["shuffled"]).values
    s = C.paired_summary(d); s.update(dataset="Heart", comparison="real − shuffled",
                                      unit=f"section (n={len(d)}, 1 section per patient)")
    s["p_wilcoxon_holm"] = np.nan; stats.append(s)
    heart_rows = list(zip(H["test_slice"].astype(str), d))
else:
    C.log("  未找到 67_kuppe_paired.csv, 跳过")

# ======================= C. 全身 =======================
C.log("C. 全身 (12_results.csv)")
wb_rows = []
fp = os.path.join(OUT, "12_results.csv")
if os.path.exists(fp):
    T = pd.read_csv(fp)
    T = T[T["task"] == "Subregion"]
    C.log(f"  12_results 中的模型: {sorted(T['model'].unique())}; 折: {sorted(T['fold'].unique())}")
    for a, b, name in [("sage", "sage_shuf", "real − shuffled"), ("sage", "mlp", "real graph − MLP")]:
        A_ = T[T["model"] == a].groupby("fold")["balanced_acc"].mean()
        B_ = T[T["model"] == b].groupby("fold")["balanced_acc"].mean()
        folds = sorted(set(A_.index) & set(B_.index))
        d = (A_[folds] - B_[folds]).values
        s = C.paired_summary(d); s.update(dataset="Whole-body", comparison=name,
                                          unit=f"section (n={len(d)}; min attainable two-sided p = {2/2**len(d):.3f})")
        s["p_wilcoxon_holm"] = np.nan; stats.append(s)
        if name == "real − shuffled": wb_rows = list(zip(folds, d))
else:
    C.log("  未找到 12_results.csv, 跳过")

ST = pd.DataFrame(stats)
cols = ["dataset", "comparison", "unit", "n", "mean_diff", "sd_diff", "cohen_dz", "n_positive",
        "groups_positive", "group_means", "ci95_lo", "ci95_hi", "p_wilcoxon", "p_wilcoxon_holm",
        "p_signflip", "p_ttest"]
ST = ST[[c for c in cols if c in ST.columns]]
ST.to_csv(os.path.join(OUT, "75_significance.csv"), index=False)

# ======================= D. 切片级 一致性 → 增益 =======================
C.log("D. 切片级 标签一致性 → 空间增益 (23 张切片)")
pts = []
# DLPFC: real − rand (与心脏/全身的 shuffled 对照同义)
for _, r in W.iterrows():
    cons = R[(R.section == r["section"]) & (R.cond == "real")]["consistency"].iloc[0]
    pts.append(dict(dataset="DLPFC", section=r["section"], consistency=cons, gain=r["real"] - r["rand"]))
# 心脏: 从 h5ad 计算每张切片的同标签邻居比例(k=15)
if heart_rows and os.path.isdir(KD):
    import scanpy as sc
    for f_ in sorted(glob.glob(f"{KD}/*.h5ad")):
        name = os.path.basename(f_).replace(".h5ad", "")
        g = dict(heart_rows).get(name)
        if g is None: continue
        ad = sc.read_h5ad(f_)
        coo = np.asarray(ad.obsm["X_spatial"] if "X_spatial" in ad.obsm else ad.obsm["spatial"], float)
        y = ad.obs["cell_type_original"].astype(str).values
        pts.append(dict(dataset="Heart", section=name, consistency=float(C.purity(coo, y).mean()), gain=g))
    nh = sum(p["dataset"] == "Heart" for p in pts)
    C.log(f"  心脏匹配到 {nh}/{len(heart_rows)} 张切片" + ("" if nh == len(heart_rows) else
          f"  !! 名称不匹配, 67 中为 {[h for h, _ in heart_rows][:3]}..., h5ad 为 "
          f"{[os.path.basename(x) for x in sorted(glob.glob(KD + '/*.h5ad'))][:3]}..."))
# 全身: meta_Subregion_{sec}.npz 中评测节点的纯度
for sec, g in wb_rows:
    fp = os.path.join(PRED, f"meta_Subregion_{sec}.npz")
    if os.path.exists(fp):
        z = np.load(fp, allow_pickle=True)
        pts.append(dict(dataset="Whole-body", section=sec, consistency=float(np.mean(z["purity"])), gain=g))
    else:
        C.log(f"  !! 未找到 {fp} (12_results 的 fold 值 = {sec!r}), 该切片不进入 D 部分")
PT = pd.DataFrame(pts)
PT.to_csv(os.path.join(OUT, "75_consistency_vs_gain.csv"), index=False)

from scipy.stats import spearmanr
def perm_spearman(x, y, n=20000, seed=0):
    rho = spearmanr(x, y).correlation
    rng = np.random.default_rng(seed)
    null = np.array([spearmanr(x, rng.permutation(y)).correlation for _ in range(n)])
    return rho, float((np.abs(null) >= abs(rho) - 1e-12).mean())

# ======================= 打印 =======================
pd.set_option("display.width", 200)
print("\n" + "=" * 100); print("显著性汇总 (统计单位 = 切片; DLPFC 已 Holm 校正)"); print("=" * 100)
for _, r in ST.iterrows():
    extra = f" | 个体方向一致 {r['groups_positive']} (个体均值 {r['group_means']})" if isinstance(r.get("groups_positive"), str) else ""
    holm_s = f" Holm p={r['p_wilcoxon_holm']:.4f}" if pd.notna(r.get("p_wilcoxon_holm")) else ""
    print(f"[{r['dataset']:10s}] {r['comparison']:34s} Δ={r['mean_diff']:+.3f} "
          f"95%CI[{r['ci95_lo']:+.3f},{r['ci95_hi']:+.3f}] dz={r['cohen_dz']:+.2f} "
          f"正向 {r['n_positive']}/{r['n']}  Wilcoxon p={r['p_wilcoxon']:.4f}{holm_s} "
          f"sign-flip p={r['p_signflip']:.4f}{extra}")

if len(PT) >= 5:
    rho, p = perm_spearman(PT["consistency"].values, PT["gain"].values)
    print(f"\n切片级 一致性→增益: 全部 {len(PT)} 张切片 Spearman ρ={rho:+.2f}, 置换 p={p:.4f}")
    for ds in PT["dataset"].unique():
        sub = PT[PT.dataset == ds]
        print(f"   {ds:10s} n={len(sub):2d}  一致性 {sub.consistency.mean():.2f} "
              f"[{sub.consistency.min():.2f}–{sub.consistency.max():.2f}]  增益 {sub.gain.mean():+.3f}")
    sub = PT[PT.dataset == "DLPFC"]
    if len(sub) >= 5:
        r2, p2 = perm_spearman(sub["consistency"].values, sub["gain"].values)
        print(f"   DLPFC 内部 (n={len(sub)}, 一致性范围窄, 仅作探索) ρ={r2:+.2f}, 置换 p={p2:.4f}")

print("\n[已存] 75_dlpfc_persection.csv / 75_significance.csv / 75_consistency_vs_gain.csv")
print("读法: C1/C2/C4/C6 应显著为正; C5 应显著为负; C3、C7 应不显著; C8 为负则支持 'even oracle hurts'。")
print("      心脏 real−shuffled 应不显著且 95% CI 覆盖 0 (支持'在低一致性组织中消失')。")
print("      全身 n=4 时双侧精确检验最小可达 p=0.125, 只能报告方向一致性(4/4)与效应量, 不能声称显著。")
