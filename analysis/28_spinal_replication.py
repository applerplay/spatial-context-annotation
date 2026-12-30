"""
85. 结构化组织中、个体数充足的独立复现: Maniatis et al. 2019 (Science 364:89) 小鼠腰段脊髓 Spatial Transcriptomics
    67 只小鼠, 348 张切片 (SOD1-WT 24 只 / SOD1-G93A 32 只 / ATG7 cKO;SOD1 11 只; P30–P120)。
    每个 spot 有人工标注的解剖区域 (AAR: 腹角、背角、中央灰质、中央管、各白质束、边缘等),
    标注叠加在 H&E 图像上完成 (原文致谢 "manual anatomical annotation"; 正文未说明是否完全不参考表达)。
目的: 在一个解剖结构高度刻板、个体数充足的组织里检验 DLPFC 的主要发现 (真图 > 严格保度图) 能否复现,
      统计单位 = 小鼠 (n 最多 67), 不再受 3 个个体的限制。

=== 预先设定 (在看到任何结果之前写定, 请勿在看到结果后改动) ===
主要比较 (Holm 校正, 3 个):  ① 真图 − 严格保度图   ② 真图 − 无图 logistic   ③ 真图 − 同骨架 MLP
主要设置:  LABEL_SET=full (作者标注的全部 AAR, 去掉 Undefined), COHORT=all, K=8
           (ST 阵列为方格、点距约 200 µm; K=8 即一圈 8 邻域, 物理半径约 280 µm, 与 Visium K=15 的约 200–300 µm 相近)
次要/敏感性:  LABEL_SET=coarse (5 类: 腹角 / 背角 / 中央灰质+中央管 / 白质 / 边缘); COHORT=wt (只用野生型); K=4 与 K=15
预设假设 H2 (来自乳腺癌队列的观察, 在这里作为事前检验):
           空间增益 (真图 − 严格保度) 与 "表达分类器的跨个体迁移程度" (logistic bAcc) 正相关 (Spearman, 单位 = 小鼠)
同配性:    逐小鼠的原始与校正同配性 vs 增益 (Spearman, 单位 = 小鼠), 检验 "标签一致性能否预测组织内增益"

数据 (https://als-st.nygenome.org/ 页面上的 4 个压缩包, 只需要前 3 个):
   count_matrices.zip (约 292 MB)  annotations.zip (约 1.4 MB)  metadata.zip (约 12 KB)
   images.zip (约 3.3 GB) 本脚本不需要; 以后若做形态学 (标签独立性) 检验再下载。
   解压到同一目录, 设 ALS_DIR=该目录 (默认 /mnt/e/spatial_diff/dataset/als_st_mouse), 脚本递归查找文件。
运行:  python 85_spinalcord_replication.py 2>&1 | tee 85_main_log.txt
       LABEL_SET=coarse python 85_spinalcord_replication.py 2>&1 | tee 85_coarse_log.txt
       COHORT=wt        python 85_spinalcord_replication.py 2>&1 | tee 85_wt_log.txt
       K=15             python 85_spinalcord_replication.py 2>&1 | tee 85_k15_log.txt
       K=4              python 85_spinalcord_replication.py 2>&1 | tee 85_k4_log.txt
可选:  NFOLD=10 (按小鼠分组的折数; COHORT=wt 时默认留一只小鼠), SEEDS=0,1,2, MIN_COUNTS=100, ONLY_INSPECT=1 (只读数据、打印概况)
输出:  85_sc_inspect_<tag>.txt  85_sc_persection_<tag>.csv  85_sc_permouse_<tag>.csv  85_sc_summary_<tag>.csv  85_sc_homophily_<tag>.csv
       <tag> = <LABEL_SET>_<COHORT>_k<K>
"""
import os, sys, re, glob, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA

ALS = os.environ.get("ALS_DIR", "/mnt/e/spatial_diff/dataset/als_st_mouse")
OUT = C.OUT
LABEL_SET = os.environ.get("LABEL_SET", "full")
COHORT = os.environ.get("COHORT", "all")
K = int(os.environ.get("K", "8"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
MIN_COUNTS = int(os.environ.get("MIN_COUNTS", "100"))
MIN_SPOTS_SECTION = 30
TAG = f"{LABEL_SET}_{COHORT}_k{K}"
log_lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log_lines.append(s)


# ---------- 让 dlpfc_common 的所有图构建使用本脚本的 K (原函数的默认参数在定义时绑定为 15) ----------
def edges_for_k(coo, gtype, seed=0):
    if gtype == "real": return C.e_real(coo, k=K)
    if gtype in ("degpres", "outdeg"): return C.e_degpres(coo, k=K, seed=seed)
    if gtype == "strict": return C.e_strict_degpres(coo, k=K, seed=seed)
    if gtype == "rand": return C.e_rand(coo, k=K, seed=seed)
    if gtype == "none": return np.zeros((2, 0), dtype=np.int64)
    raise ValueError(gtype)
C.edges_for = edges_for_k          # block_edges / train_sage / sage_proba 都通过模块全局名调用 edges_for


def coarse(lab):
    """预先设定的 5 类合并 (LABEL_SET=coarse)。"""
    l = lab.lower()
    if l == "vent_horn": return "Ventral horn"
    if l == "dors_horn": return "Dorsal horn"
    if l in ("med_grey", "cent_can"): return "Medial grey"
    if l.endswith("_white"): return "White matter"
    if l.endswith("_edge"): return "Edge"
    return "Drop"


# ======================= 1. 元数据 =======================
allf = [f for f in glob.glob(os.path.join(ALS, "**", "*"), recursive=True)
        if os.path.isfile(f) and "__MACOSX" not in f and not os.path.basename(f).startswith("._")]
P(f"ALS_DIR={ALS}: 共 {len(allf)} 个文件")
f_names = [f for f in allf if os.path.basename(f) == "mouse_sample_names_sra.tsv"]
if not f_names:
    sys.exit("未找到 metadata/mouse_sample_names_sra.tsv: 请把 metadata.zip / annotations.zip / count_matrices.zip 解压到 ALS_DIR")
meta = pd.read_csv(f_names[0], sep="\t", dtype=str)
def geno(b):
    b = str(b)
    return "ATG7" if "ATG7" in b else ("G93A" if "G93A" in b else ("WT" if "WT" in b else b))
meta["genotype"] = meta["breed"].map(geno); meta["mouse"] = meta["isolate"].astype(str)
meta["arr_id"] = meta["sample_name"].str.replace(r"_\d+$", "", regex=True)
cnt_files = {re.sub(r"_stdata_aligned_counts_IDs\.txt$", "", os.path.basename(f)): f
             for f in allf if f.endswith("_stdata_aligned_counts_IDs.txt")}
ann_files = {re.sub(r"\.tsv\.annotations\.tsv$", "", os.path.basename(f)): f
             for f in allf if f.endswith(".annotations.tsv")}
meta["has_counts"] = meta["sample_name"].isin(cnt_files); meta["has_ann"] = meta["arr_id"].isin(ann_files)
P(f"  元数据: {len(meta)} 张切片, {meta.mouse.nunique()} 只小鼠; 有计数矩阵 {meta.has_counts.sum()}, 有标注 {meta.has_ann.sum()}")
P(meta.groupby(["genotype", "age"]).agg(sections=("sample_name", "size"), mice=("mouse", "nunique")).to_string())
if COHORT == "wt": meta = meta[meta.genotype == "WT"]
elif COHORT != "all": sys.exit(f"未知 COHORT={COHORT}")
meta = meta[meta.has_counts & meta.has_ann].reset_index(drop=True)


# ======================= 2. 读取计数 + 标注 =======================
def read_counts(fp):
    df = pd.read_csv(fp, sep="\t", index_col=0)          # 表头比数据行少一列 → 第一列自动成为基因名索引
    df = df.loc[~df.index.duplicated()]
    xy = np.array([[float(v) for v in str(c).split("_")[:2]] for c in df.columns])
    return df.T, xy                                       # spots × genes


_ann_cache = {}
def read_ann(arr):
    if arr not in _ann_cache:
        a = pd.read_csv(ann_files[arr], sep="\t")
        labcols = [c for c in a.columns if c not in ("Slide", "Array", "xPos", "yPos")]
        M = a[labcols].values
        lab = np.where(M.sum(1) == 1, np.array(labcols, dtype=object)[M.argmax(1)], "Undefined")
        _ann_cache[arr] = (a[["xPos", "yPos"]].values.astype(float), lab)
    return _ann_cache[arr]


DATA = {}; skipped = []; n_unmatched = 0
for _, r in meta.iterrows():
    s = r.sample_name
    X, xy = read_counts(cnt_files[s])
    axy, alab = read_ann(r["arr_id"])
    # 按坐标匹配 (先精确到 0.01, 再允许 0.1 以内的最近邻)
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1).fit(axy); dist, idx = nn.kneighbors(xy)
    ok = dist[:, 0] < 0.1; n_unmatched += int((~ok).sum())
    lab = np.where(ok, alab[idx[:, 0]], "Undefined").astype(object)
    if LABEL_SET == "coarse": lab = np.array([coarse(l) for l in lab], dtype=object)
    elif LABEL_SET != "full": sys.exit(f"未知 LABEL_SET={LABEL_SET}")
    tot = X.values.sum(1)
    keep = (lab != "Undefined") & (lab != "Drop") & (tot >= MIN_COUNTS)
    if keep.sum() < MIN_SPOTS_SECTION:
        skipped.append(s); continue
    DATA[s] = dict(X=X.iloc[keep], coo=xy[keep], y=lab[keep], mouse=r.mouse, genotype=r.genotype, age=r.age, sex=r.sex)
P(f"  读入 {len(DATA)} 张切片 ({len({d['mouse'] for d in DATA.values()})} 只小鼠); 跳过 {len(skipped)} 张 (<{MIN_SPOTS_SECTION} 个有标签点); "
  f"坐标未匹配的点 {n_unmatched}")
P(f"  每张切片点数: 中位数 {np.median([len(d['y']) for d in DATA.values()]):.0f} "
  f"(范围 {min(len(d['y']) for d in DATA.values())}–{max(len(d['y']) for d in DATA.values())})")

tab = pd.crosstab(pd.Series(np.concatenate([d["y"] for d in DATA.values()]), name="label"),
                  pd.Series(np.concatenate([[d["genotype"]] * len(d["y"]) for d in DATA.values()]), name="genotype"))
P("\n  标签 × 基因型 点数:"); P(tab.to_string())
sec_has = pd.Series({c: np.mean([c in set(d["y"]) for d in DATA.values()]) for c in tab.index})
KEEP = sorted(sec_has[sec_has >= 0.5].index)          # 预设: 至少在一半切片中出现的类别
P(f"\n  各类别出现的切片比例: " + ", ".join(f"{c} {v:.2f}" for c, v in sec_has.sort_values(ascending=False).items()))
P(f"  保留类别 (出现在 ≥50% 切片中): {KEEP}")
for s in list(DATA):
    d = DATA[s]; mk = np.isin(d["y"], KEEP)
    d["X"] = d["X"].iloc[mk]; d["coo"] = d["coo"][mk]; d["y"] = d["y"][mk]
    if len(d["y"]) < MIN_SPOTS_SECTION: del DATA[s]

# 坐标单位检查: 最近邻距离 (ST 阵列单位, 点距约 1)
nnd = []
for d in list(DATA.values())[:50]:
    from sklearn.neighbors import NearestNeighbors
    dd, _ = NearestNeighbors(n_neighbors=2).fit(d["coo"]).kneighbors(d["coo"]); nnd.append(np.median(dd[:, 1]))
P(f"  最近邻距离中位数 = {np.median(nnd):.2f} (阵列单位); K = {K}")
# 严格保度检查: 逐点度数应与真图完全相同
dmax = []
for d in list(DATA.values())[:30]:
    n = len(d["coo"])
    dmax.append(int(np.abs(C.degree_vector(edges_for_k(d["coo"], "real"), n) - C.degree_vector(edges_for_k(d["coo"], "strict", 0), n)).max()))
P(f"  严格保度图 vs 真图 逐点度差的最大值 (前 30 张切片): {max(dmax)} (应为 0)")
open(os.path.join(OUT, f"85_sc_inspect_{TAG}.txt"), "w").write("\n".join(log_lines))
if os.environ.get("ONLY_INSPECT") == "1": sys.exit(0)


# ======================= 3. 表达预处理 =======================
import scanpy as sc, anndata as adlib
genes = sorted(set.intersection(*[set(d["X"].columns) for d in DATA.values()]))
for s, d in DATA.items():
    a = adlib.AnnData(X=sp.csr_matrix(d["X"][genes].values.astype(np.float32)))
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    d["expr"] = a.X.tocsr(); d["pur"] = C.purity(d["coo"], d["y"], k=K); del d["X"]
P(f"\n  共同基因 {len(genes)}")

# ======================= 4. 按小鼠分组交叉验证 =======================
mice = pd.DataFrame([(d["mouse"], d["genotype"], d["age"]) for d in DATA.values()],
                    columns=["mouse", "genotype", "age"]).drop_duplicates("mouse")
mice = mice.sort_values(["genotype", "age", "mouse"]).reset_index(drop=True)
NFOLD = int(os.environ.get("NFOLD", str(len(mice) if COHORT == "wt" else 10)))
mice["fold"] = np.arange(len(mice)) % NFOLD           # 按基因型×年龄排序后轮流分配 → 各折组成均衡
FOLD_OF = dict(zip(mice.mouse, mice.fold))
P(f"  {len(mice)} 只小鼠, {NFOLD} 折 (按小鼠分组; 测试小鼠的任何切片都不参与训练与预处理)")


def make_fold(k):
    trs = [s for s, d in DATA.items() if FOLD_OF[d["mouse"]] != k]
    tes = [s for s, d in DATA.items() if FOLD_OF[d["mouse"]] == k]
    Xtr = sp.vstack([DATA[s]["expr"] for s in trs]).tocsr(); hv = C.hvg_idx(Xtr)
    Etr = Xtr[:, hv].toarray(); scl = StandardScaler().fit(Etr); pca = PCA(100, random_state=C.SEED).fit(scl.transform(Etr))
    Pj = lambda X: pca.transform(scl.transform(X)).astype(np.float32)
    ytr_raw = np.concatenate([DATA[s]["y"] for s in trs]); le = LabelEncoder().fit(ytr_raw)
    f = dict(trs=trs, Etr=Pj(Etr), ytr=le.transform(ytr_raw), nc=len(le.classes_), trs_coo=[DATA[s]["coo"] for s in trs], te=[])
    for s in tes:
        d = DATA[s]; ke = np.isin(d["y"], le.classes_)
        y = le.transform(d["y"][ke]); coo = d["coo"][ke]
        f["te"].append(dict(section=s, X=Pj(d["expr"][:, hv].toarray()[ke]), y=y, coo=coo, pur=C.purity(coo, y, k=K)))
    return f


rows = []
def rec(b, model, seed, P_):
    d = DATA[b["section"]]
    for variant, PP in [("raw", P_), ("+smooth", C.spatial_smooth(P_, b["coo"], k=K))]:
        rows.append(dict(section=b["section"], mouse=d["mouse"], genotype=d["genotype"], age=d["age"],
                         model=model, variant=variant, seed=seed, **C.eval_section(b["y"], PP.argmax(1), b["pur"], bins=True)))


import torch
for k in range(NFOLD):
    f = make_fold(k)
    clf = LogisticRegression(max_iter=3000).fit(f["Etr"], f["ytr"])
    for b in f["te"]:
        Pl = np.zeros((len(b["y"]), f["nc"])); Pl[:, clf.classes_] = clf.predict_proba(b["X"]); rec(b, "expr-logistic", -1, Pl)
    for sd in SEEDS:
        for g in ["real", "strict", "outdeg", "rand"]:
            m = C.train_sage(f["Etr"], f["trs_coo"], f["ytr"], f["nc"], sd, g)
            for b in f["te"]:
                rec(b, f"expr-SAGE[{g}]", sd, C.sage_proba(m, b["X"], b["coo"]))
                if g == "real":
                    rec(b, "expr-SAGE[real|test none]", sd, C.sage_proba(m, b["X"], b["coo"], test_graph="none"))
                    rec(b, "expr-SAGE[real|test strict]", sd, C.sage_proba(m, b["X"], b["coo"], test_graph="strict", seed=sd))
                if g == "rand":
                    rec(b, "expr-SAGE[rand|test real]", sd, C.sage_proba(m, b["X"], b["coo"], test_graph="real"))
        m = C.train_sage(f["Etr"], f["trs_coo"], f["ytr"], f["nc"], sd, arch="mlp")
        for b in f["te"]:
            with torch.no_grad():
                Pm = torch.softmax(m(torch.tensor(b["X"]).to(C.device())), 1).cpu().numpy()
            rec(b, "expr-MLP", sd, Pm)
    C.log(f"  折 {k + 1}/{NFOLD} 完成 (测试 {len(f['te'])} 张切片, {f['nc']} 类)")

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, f"85_sc_persection_{TAG}.csv"), index=False)
# 先在切片内对种子取平均, 再在小鼠内对切片取平均 → 每只小鼠一个数
S = R.groupby(["model", "variant", "mouse", "section"], as_index=False)[["bAcc", "acc", "acc_boundary", "acc_core"]].mean()
M = S.groupby(["model", "variant", "mouse"], as_index=False)[["bAcc", "acc", "acc_boundary", "acc_core"]].mean()
M = M.merge(mice[["mouse", "genotype", "age"]], on="mouse"); M.to_csv(os.path.join(OUT, f"85_sc_permouse_{TAG}.csv"), index=False)
tabm = lambda m, v="raw": M[(M.model == m) & (M.variant == v)].set_index("mouse").sort_index()
tabs = lambda m, v="raw": S[(S.model == m) & (S.variant == v)].set_index("section").sort_index()

P("\n" + "=" * 110)
P(f"小鼠脊髓 ST 复现 ({LABEL_SET}, {COHORT}, K={K}; 统计单位 = 小鼠, n = {M.mouse.nunique()})"); P("=" * 110)
for m in sorted(M.model.unique()):
    for v in ["raw", "+smooth"]:
        T = tabm(m, v)
        P(f"  {m:30s} {v:8s} bAcc={T.bAcc.mean():.3f}±{T.bAcc.std():.3f}  边界<.5={T.acc_boundary.mean():.3f}  核心≥.95={T.acc_core.mean():.3f}")

COMPS = [("① 真图 − 严格保度", ("expr-SAGE[real]", "raw"), ("expr-SAGE[strict]", "raw"), True),
         ("② 真图 − 无图 logistic", ("expr-SAGE[real]", "raw"), ("expr-logistic", "raw"), True),
         ("③ 真图 − 同骨架 MLP", ("expr-SAGE[real]", "raw"), ("expr-MLP", "raw"), True),
         ("真图 − 固定出度", ("expr-SAGE[real]", "raw"), ("expr-SAGE[outdeg]", "raw"), False),
         ("真图 − 全随机", ("expr-SAGE[real]", "raw"), ("expr-SAGE[rand]", "raw"), False),
         ("严格保度 − 全随机", ("expr-SAGE[strict]", "raw"), ("expr-SAGE[rand]", "raw"), False),
         ("真图训练, 推理去掉邻居 − 真图", ("expr-SAGE[real|test none]", "raw"), ("expr-SAGE[real]", "raw"), False),
         ("真图训练, 推理用严格保度图 − 真图", ("expr-SAGE[real|test strict]", "raw"), ("expr-SAGE[real]", "raw"), False),
         ("随机图训练, 推理用真图 − 真图", ("expr-SAGE[rand|test real]", "raw"), ("expr-SAGE[real]", "raw"), False),
         ("logistic 加空间平滑", ("expr-logistic", "+smooth"), ("expr-logistic", "raw"), False),
         ("SAGE 加空间平滑", ("expr-SAGE[real]", "+smooth"), ("expr-SAGE[real]", "raw"), False)]
summ = []
P(f"\n  配对比较 (单位 = 小鼠; CI 为小鼠层面自助法; 主要比较 ①–③ 做 Holm 校正):")
for name, A_, B_, primary in COMPS:
    a, b_ = tabm(*A_), tabm(*B_)
    if not len(a) or not len(b_): continue
    common = a.index.intersection(b_.index)
    d = (a.bAcc.loc[common] - b_.bAcc.loc[common]).values; s = C.paired_summary(d)
    g = a.loc[common, "genotype"].values
    s.update(comparison=name, primary=primary,
             by_genotype="; ".join(f"{u}: {d[g == u].mean():+.3f} ({(d[g == u] > 0).sum()}/{(g == u).sum()})" for u in sorted(set(g))))
    # 切片层面 (两级自助: 小鼠 → 切片), 供参考
    asec, bsec = tabs(*A_), tabs(*B_); cs = asec.index.intersection(bsec.index)
    dsec = (asec.bAcc.loc[cs] - bsec.bAcc.loc[cs]).values
    lo, hi = C.hier_boot_ci(dsec, asec.loc[cs, "mouse"].values, n_boot=2000)
    s.update(section_mean=float(dsec.mean()), section_ci_lo=lo, section_ci_hi=hi,
             section_positive=f"{(dsec > 0).sum()}/{len(dsec)}")
    summ.append(s)
SM = pd.DataFrame(summ)
pm = SM.primary.values
SM["p_holm_primary"] = np.nan
SM.loc[pm, "p_holm_primary"] = C.holm(SM.loc[pm, "p_wilcoxon"].values)
for _, s in SM.iterrows():
    P(f"    {s['comparison']:34s} Δ={s['mean_diff']:+.3f}  95%CI[{s['ci95_lo']:+.3f},{s['ci95_hi']:+.3f}]  正向 {s['n_positive']}/{s['n']}  "
      f"Wilcoxon p={s['p_wilcoxon']:.2g}" + (f"  Holm p={s['p_holm_primary']:.2g}" if s["primary"] else "") +
      f"  dz={s['cohen_dz']:+.2f}")
    P(f"        按基因型: {s['by_genotype']};  切片层面 Δ={s['section_mean']:+.3f} [{s['section_ci_lo']:+.3f},{s['section_ci_hi']:+.3f}] 正向 {s['section_positive']}")
SM.to_csv(os.path.join(OUT, f"85_sc_summary_{TAG}.csv"), index=False)

# 按年龄 (疾病进程) 看主要增益
P("\n  主要增益按 基因型 × 年龄:")
a, b1, b2 = tabm("expr-SAGE[real]"), tabm("expr-SAGE[strict]"), tabm("expr-logistic")
G = a[["genotype", "age"]].copy(); G["real_minus_strict"] = a.bAcc - b1.bAcc.loc[a.index]; G["real_minus_logistic"] = a.bAcc - b2.bAcc.loc[a.index]
P(G.groupby(["genotype", "age"]).agg(n=("real_minus_strict", "size"), real_minus_strict=("real_minus_strict", "mean"),
                                      pos_strict=("real_minus_strict", lambda x: f"{(x > 0).sum()}/{len(x)}"),
                                      real_minus_logistic=("real_minus_logistic", "mean")).round(3).to_string())

# 逐纯度桶 (切片内邻域纯度): 真图 vs 严格保度 vs logistic
P("\n  逐纯度桶准确率 (单位 = 小鼠的均值):")
for mname in ["expr-logistic", "expr-MLP", "expr-SAGE[strict]", "expr-SAGE[real]"]:
    Rm = R[(R.model == mname) & (R.variant == "raw")]
    vals = [Rm.groupby("mouse")[f"acc_{lab}"].mean().mean() for lab in C.BLAB]
    P(f"    {mname:20s} " + "  ".join(f"{lab}:{v:.3f}" for lab, v in zip(C.BLAB, vals)))
nb = {lab: int(R[(R.model == 'expr-logistic')][f"n_{lab}"].sum()) for lab in C.BLAB}
P("    点数: " + "  ".join(f"{k}:{v}" for k, v in nb.items()))

# 同配性 & 迁移程度 vs 增益 (单位 = 小鼠)
from scipy.stats import spearmanr
hrows = []
for mo in sorted(M.mouse.unique()):
    secs = [s for s, d in DATA.items() if d["mouse"] == mo]
    h = float(np.mean([DATA[s]["pur"].mean() for s in secs]))
    yy = np.concatenate([DATA[s]["y"] for s in secs]); p = pd.Series(yy).value_counts(normalize=True).values; hr = float((p ** 2).sum())
    hrows.append(dict(mouse=mo, genotype=DATA[secs[0]]["genotype"], age=DATA[secs[0]]["age"], n_sections=len(secs),
                      homophily=h, adjusted=(h - hr) / (1 - hr),
                      logistic_bAcc=b2.bAcc.get(mo, np.nan), real_bAcc=a.bAcc.get(mo, np.nan),
                      gain_real_minus_strict=a.bAcc.get(mo, np.nan) - b1.bAcc.get(mo, np.nan)))
H = pd.DataFrame(hrows); H.to_csv(os.path.join(OUT, f"85_sc_homophily_{TAG}.csv"), index=False)
P(f"\n  同配性: 原始 {H.homophily.mean():.3f} (范围 {H.homophily.min():.3f}–{H.homophily.max():.3f}); "
  f"校正 {H.adjusted.mean():.3f} ({H.adjusted.min():.3f}–{H.adjusted.max():.3f})")
for xname, lab in [("homophily", "原始同配性"), ("adjusted", "校正同配性"), ("logistic_bAcc", "H2: logistic 迁移程度")]:
    r = spearmanr(H[xname], H.gain_real_minus_strict)
    P(f"    Spearman({lab}, 真图−严格保度 增益) = {r.correlation:+.2f}, p = {r.pvalue:.2g}  (n = {len(H)} 只小鼠)")
open(os.path.join(OUT, f"85_sc_inspect_{TAG}.txt"), "w").write("\n".join(log_lines))
P(f"\n[已存] 85_sc_*_{TAG}.csv / 85_sc_inspect_{TAG}.txt")
