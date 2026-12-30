# -*- coding: utf-8 -*-
"""
98. 论文用的补充统计与结果完整性检查 (2026-11-30 添加; 只读已有结果表, 不训练; 几秒)

A. 脊髓预设比较的正式检验列 (S13 Table, S15 Table)
   稿件写的是: 按小鼠配对 (n = 67), 双侧 Wilcoxon 符号秩检验正态近似 (无连续性校正; 与 93 号相同:
   scipy.stats.wilcoxon(d, method="approx")), 并在各自的预设家族内做 Holm 校正:
     S13 (85 号三项主要比较): 真图 − 严格保度、真图 − logistic、真图 − MLP
     S15 (89 号两项主要比较): GCN 真图 − 严格保度、GAT 真图 − 严格保度
   85 / 89 号的汇总表用共享函数的默认检验 (优先精确检验), 在 n = 67 时 p 下溢为 0, 不是论文所用的列。
B. 23 张切片敏感性: 心脏 (96 号) 与全鼠 (95 号) 增益不变, DLPFC 的增益改用 真图 − 严格保度
   (79 号, 测试图为真实图), 与同标签邻居比例 (97 号) 的 Spearman ρ 及置换 p (20,000 次, 同 97 号)。
C. 完整性检查: 95 号原协议 36 行 + 训练折内协议 48 行; 96 号 7 位患者 × 2 条件 × 3 种子;
   97 号五个组织的单位数 12 / 67 / 4 / 6 / 7 与脊髓 345 个阵列样本; 91 号 Nicheformer 表示不是冒烟测试的产物。
   (2026-12-01 加强: 95 / 96 按 切片 × 模型或图 × 种子 检查键唯一且网格完整; 脊髓逐鼠配对须为 67 对;
    论文所用的两个 Nicheformer v2 元数据 JSON 必须存在、可解析且 smoke 为 False, 缺失或解析失败即报错)
   任何一项不满足即报错退出。
D. (2026-12-01) 随机置换 p 值按 (b + 1) / (N + 1) 重新报告 (由已存 p 精确还原 b); 原协议模型集合写死; 断言 n_genes_used = 153; JSON 显式 UTF-8。
输出 (OUT_DIR; 已存在则加时间戳): 98_spinal_paper_tests.csv、98_rho_strict_sensitivity.csv、98_perm_p_plus1.csv、98_checks.txt
运行: python 98_paper_statistics.py   (只需 numpy / pandas / scipy)
"""
import os, sys, json, time, glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr

OUT = os.environ.get("OUT_DIR", "/mnt/e/whole_body/outputs")
def out_path(name):
    p = os.path.join(OUT, name)
    if os.path.exists(p): p = p.replace(".csv", f"_{time.strftime('%Y%m%d_%H%M%S')}.csv").replace(".txt", f"_{time.strftime('%Y%m%d_%H%M%S')}.txt")
    return p
def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj
LOG = []
def P(*a): s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)

# ---------------- C. 完整性 ----------------
def full_grid(df, keys, levels, what):
    """每个键组合恰好一行: 无重复, 且与预期的完整网格一致 (重复一条、缺另一条也会报错)"""
    dup = df.duplicated(keys).sum(); assert dup == 0, f"{what}: {dup} 行键重复 {keys}"
    got = set(map(tuple, df[keys].astype(str).values))
    exp = set(pd.MultiIndex.from_product([[str(x) for x in l] for l in levels]).tolist())
    assert got == exp, f"{what}: 缺 {sorted(exp - got)[:5]} 多 {sorted(got - exp)[:5]}"
    return len(df)
SECS = ["CTRL_1", "CTRL_2", "LPS_1", "LPS_2"]
E = pd.read_csv(os.path.join(OUT, "95_wb_eval.csv"))
n_orig = full_grid(E[E.protocol == "original"], ["section", "model", "seed"],
                   [SECS, ["mlp", "sage", "sage_shuf"], [0, 1, 2]], "95 原协议")
n_fw = full_grid(E[E.protocol == "foldwise_hvg"], ["section", "model", "seed"],
                 [SECS, ["mlp", "sage", "sage_rand", "sage_shuf"], [0, 1, 2]], "95 训练折内协议")
assert n_orig == 36 and n_fw == 48 and set(E.protocol) == {"original", "foldwise_hvg"}, (n_orig, n_fw)
R95 = pd.read_csv(os.path.join(OUT, "95_wb_results.csv"))
assert full_grid(R95, ["fold", "model", "seed"], [SECS, ["mlp", "sage", "sage_rand", "sage_shuf"], [0, 1, 2]], "95 结果") == 48
H = pd.read_csv(os.path.join(OUT, "96_heart_runs.csv"))
assert full_grid(H, ["test_slice", "graph", "seed"], [sorted(H.test_slice.unique()), ["rand", "real"], [0, 1, 2]], "96") == 42
assert H.test_slice.nunique() == 7 and H.test_patient.nunique() == 7
D = pd.read_csv(os.path.join(OUT, "97_label_stats.csv"), dtype={"section": str, "unit": str})
U = D[D.dataset != "Spinal cord (k=15)"].groupby(["dataset", "unit"]).size().groupby(level=0).size().to_dict()
assert U == {"DLPFC": 12, "Spinal cord": 67, "Whole-body": 4, "Breast": 6, "Heart": 7}, U
SC = D[D.dataset == "Spinal cord"]
assert len(SC) == 345 and not SC.duplicated(["unit", "section"]).any() and SC.n_spots.sum() == 77654
P(f"完整性: 95 原协议 {n_orig} 行 / 训练折内 {n_fw} 行 (键唯一、网格完整); 96 {len(H)} 行 (7 片 × 2 图 × 3 种子); "
  f"97 单位 {U}; 脊髓 345 个阵列样本, 77,654 点")
# 论文用的两种 Nicheformer v2 汇聚方式: 元数据必须存在、可解析且 smoke 为 False
for name in ["NicheformerV2", "NicheformerV2Tok"]:
    f = os.path.join(OUT, f"91_fm_embeddings_{name}_meta.json")
    assert os.path.exists(f), f"缺少 {f}"
    with open(f, encoding="utf-8") as fh: js = json.load(fh)          # 解析失败直接报错; 显式 UTF-8 (Windows 默认编码读中文会失败)
    assert js.get("smoke") is False, f"{f}: smoke = {js.get('smoke')!r}, 不是正式运行的表示"
    assert js.get("gene_map") == "v2", f"{f}: gene_map = {js.get('gene_map')!r}"
    assert js.get("n_genes_used") == 153, f"{f}: n_genes_used = {js.get('n_genes_used')!r}, 论文报告 153"
    P(f"  {os.path.basename(f)}: smoke = False, gene_map = v2, n_genes_used = {js.get('n_genes_used')}")

# ---------------- A. 脊髓正式检验列 ----------------
def paired(tab, a, b):
    s = tab[a] - tab[b]; s = s.dropna(); return s.values
rows = []
A85 = pd.read_csv(os.path.join(OUT, "85_sc_permouse_full_all_k8.csv"), dtype={"mouse": str})
A85 = A85[A85.variant == "raw"].pivot_table(index="mouse", columns="model", values="bAcc")
fam = [("S13", "real − strictly degree-preserving", paired(A85, "expr-SAGE[real]", "expr-SAGE[strict]")),
       ("S13", "real − logistic regression", paired(A85, "expr-SAGE[real]", "expr-logistic")),
       ("S13", "real − MLP", paired(A85, "expr-SAGE[real]", "expr-MLP"))]
B89 = pd.read_csv(os.path.join(OUT, "89_gnn_perunit_spinal_full_all_k8.csv"), dtype={"unit": str})
B89 = B89.assign(key=B89.arch + ":" + B89.model).pivot_table(index="unit", columns="key", values="bAcc")
fam += [("S15", "GCN: real − strictly degree-preserving", paired(B89, "gcn:real", "gcn:strict")),
        ("S15", "GAT: real − strictly degree-preserving", paired(B89, "gat:real", "gat:strict"))]
for tab_, name, d in fam:
    assert len(d) == 67, f"{tab_} {name}: {len(d)} 对, 应为 67 只小鼠"
    w = wilcoxon(d, method="approx")
    rows.append(dict(table=tab_, comparison=name, n_mice=len(d), mean_diff=d.mean(), n_positive=int((d > 0).sum()),
                     statistic=w.statistic, p_wilcoxon_normal_approx=w.pvalue))
T = pd.DataFrame(rows)
for t_ in ["S13", "S15"]:
    m = T.table == t_; T.loc[m, "p_holm_within_table"] = holm(T.loc[m, "p_wilcoxon_normal_approx"].values)
T["test"] = "two-sided Wilcoxon signed-rank, normal approximation without continuity correction (scipy method='approx'); Holm within table"
T.to_csv(out_path("98_spinal_paper_tests.csv"), index=False)
P("\nA. 脊髓正式检验列 (n = 67 只小鼠)")
for _, r in T.iterrows():
    P(f"  [{r.table}] {r.comparison:42s} Δ = {r.mean_diff:+.4f} ({r.n_positive}/{r.n_mice})  p = {r.p_wilcoxon_normal_approx:.3g}  Holm p = {r.p_holm_within_table:.3g}")

# ---------------- B. ρ 敏感性 ----------------
R79 = pd.read_csv(os.path.join(OUT, "79_graph_controls_persection.csv"), dtype={"section": str})
R79 = R79[(R79.protocol == "early_stop") & (R79.model == "sage") & (R79.test_graph == "real")]
g = R79.groupby(["section", "train_graph"]).bAcc.mean().unstack()
A = D[D.dataset.isin(["DLPFC", "Heart", "Whole-body"])].copy()
strict = (g["real"] - g["strict"]).to_dict()
A["gain_strict_dlpfc"] = [strict[s] if ds == "DLPFC" else gn for ds, s, gn in zip(A.dataset, A.section, A.gain)]
def perm(x, y, n=20000):
    x = np.asarray(x, float); y = np.asarray(y, float); r = spearmanr(x, y).correlation; rng = np.random.default_rng(0)
    null = np.array([spearmanr(x, rng.permutation(y)).correlation for _ in range(n)])
    return r, float((np.abs(null) >= abs(r) - 1e-12).mean())
S = []
for lab, col in [("main (DLPFC real − fully random)", "gain"), ("DLPFC real − strictly degree-preserving", "gain_strict_dlpfc")]:
    r, p = perm(A.homophily, A[col]); S.append(dict(analysis="23 sections, same-label neighbor fraction", dlpfc_gain=lab, rho=r, p_perm=p, n=len(A)))
    d_ = A[A.dataset == "DLPFC"]; r2, p2 = perm(d_.homophily, d_[col])
    S.append(dict(analysis="within DLPFC (12 sections)", dlpfc_gain=lab, rho=r2, p_perm=p2, n=len(d_)))
S = pd.DataFrame(S); S.to_csv(out_path("98_rho_strict_sensitivity.csv"), index=False)
P("\nB. 23 张切片: DLPFC 增益改用 真图 − 严格保度")
for _, r in S.iterrows(): P(f"  {r.analysis:42s} {r.dlpfc_gain:42s} ρ = {r.rho:+.4f}  置换 p = {r.p_perm:.4f}  n = {r.n}")
# ---------------- D. 随机置换 p 值改用 (b + 1) / (N + 1) (2026-12-01; Phipson & Smyth 2010) ----------------
# 97 号与本脚本 B 节按 b / N 报告 (b = |置换 ρ| ≥ |观测 ρ| 的次数, N = 20,000), b = 0 时 p = 0。
# 这里从已存的 p 精确还原 b (p × N 为整数), 不重跑置换; ρ 不变。DLPFC 完整枚举的符号翻转检验不在此列。
NP = 20000
C97 = pd.read_csv(os.path.join(OUT, "97_correlations.csv"))
C97 = C97[C97.p_perm.notna()].assign(source="97_correlations.csv")
SB = S.assign(source="98_rho_strict_sensitivity.csv", subset=S.analysis, statistic="homophily (" + S.dlpfc_gain + ")")
PP = pd.concat([C97[["source", "analysis", "subset", "statistic", "rho", "p_perm", "n"]],
                SB[["source", "analysis", "subset", "statistic", "rho", "p_perm", "n"]]], ignore_index=True)
b = PP.p_perm * NP; assert np.allclose(b, np.round(b)), "p × N 不是整数"
PP["b_exceed"] = np.round(b).astype(int); PP["p_perm_plus1"] = (PP.b_exceed + 1) / (NP + 1)
PP.to_csv(out_path("98_perm_p_plus1.csv"), index=False)
P("\nD. 随机置换 p 值 (b + 1) / (N + 1), N = 20,000 (仅列出主要行)")
for _, r in PP[PP.subset.isin(["all", "23 sections, same-label neighbor fraction"])].iterrows():
    P(f"  {r.analysis[:40]:40s} {str(r.statistic)[:46]:46s} ρ = {r.rho:+.4f}  b = {r.b_exceed:5d}  p = {r.p_perm:.5f} → {r.p_perm_plus1:.5f}")
open(out_path("98_checks.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
P(f"\n[已存] {OUT}/98_*")
