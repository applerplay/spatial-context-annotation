"""
93. 脊髓严格保度对照的敏感性分析: 随机交换限制在每张物理切片之内
背景: 85 号以数据门户的 sample (一个阵列捕获区, 计数文件一份) 为单位建图。核查发现多数 sample 含 3–4 张物理切片
      (同一只小鼠)。真图 (k = 8) 几乎只连同一张切片内的点; 85 号的严格保度图在整个 sample 内做双边交换,
      随机边可以跨物理切片 (但不跨小鼠、不跨 sample)。
本脚本:
  1) 物理切片 = 计数文件中全部 (过滤前) spot 在阵列坐标上的连通块 (相邻判据: 距离 ≤ 1.5 个阵列单位, 即含对角相邻);
     过滤后的 spot 沿用所属连通块的编号。
  2) 新对照 strictpiece: 与 85 号相同的 Maslov–Sneppen 双边交换 (每条边 10 次), 但只交换两端都在同一物理切片内的边,
     并且两条边属于同一物理切片; 真图中跨切片的少数边保持不动。每个点的度与真图逐点相同。
  3) 同一批次、同一折 (与 85 号相同: 按小鼠十折, 按基因型 × 年龄排序轮流分配)、同样 3 个种子,
     重跑 GraphSAGE: 真图 / 严格保度 (sample 内, 同 85 号) / 严格保度 (物理切片内)。测试图均为真图。
  4) 诊断: 逐 sample 统计物理切片数, 以及三种图中跨物理切片的边所占比例。
预先设定 (运行前写定): 主要比较 = 真图 − strictpiece (单位 = 小鼠, n = 67); 次要 = strict − strictpiece。
不改 85 号脚本和 dlpfc_common.py; 数据读取、过滤、预处理、分折逐段照抄 85 号。
运行 (WSL, spatial_diff 环境, 约 30–60 分钟, 未实测):
    cd /mnt/e/whole_body/scripts && python 93_spinal_strict_within_section.py 2>&1 | tee 93_log.txt
输出: 93_sc_{diag,persection,permouse,summary}_<tag>.csv  93_sc_log_<tag>.txt   (<tag> 同 85 号, 默认 full_all_k8)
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
    if gtype == "strictpiece": return e_strict_within(coo, PIECE_OF[coo.tobytes()], k=K, seed=seed)
    if gtype == "none": return np.zeros((2, 0), dtype=np.int64)
    raise ValueError(gtype)
C.edges_for = edges_for_k          # block_edges / train_sage / sage_proba 都通过模块全局名调用 edges_for

# ---------- 93 号新增: 物理切片内的严格保度交换 ----------
PIECE_OF = {}                      # key = 训练切片坐标数组的字节串 → 每个 spot 的物理切片编号
def piece_labels(xy_all, radius=1.5):
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pr = cKDTree(xy_all).query_pairs(radius, output_type="ndarray")
    A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(xy_all), len(xy_all)))
    return connected_components(A, directed=False)[1]


def knn_pairs(xy, k):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(xy))).fit(xy)
    _, idx = nn.kneighbors(xy); idx = idx[:, 1:]
    return np.repeat(np.arange(len(xy)), idx.shape[1]).astype(np.int64), idx.reshape(-1).astype(np.int64)


def e_strict_within(xy, piece, k=K, seed=0, swaps_per_edge=10):
    """与 C.e_strict_degpres 相同的双边交换, 但只在同一物理切片内的边之间交换。"""
    a, b = knn_pairs(xy, k); rng = np.random.default_rng(seed)
    same = piece[a] == piece[b]
    for g in np.unique(piece[a][same]):
        ids = np.where(same & (piece[a] == g))[0]; m = len(ids)
        if m < 2: continue
        nsw = int(swaps_per_edge * m)
        i1 = ids[rng.integers(0, m, nsw)]; i2 = ids[rng.integers(0, m, nsw)]; flip = rng.random(nsw) < 0.5
        for t in range(nsw):
            p, q = i1[t], i2[t]
            if p == q: continue
            u, v = a[p], b[p]
            x, y = (b[q], a[q]) if flip[t] else (a[q], b[q])
            if u == y or x == v: continue
            b[p] = y; a[q] = x; b[q] = v
    return np.vstack([np.concatenate([a, b]), np.concatenate([b, a])])


def cross_frac(ei, piece):
    return float((piece[ei[0]] != piece[ei[1]]).mean()) if ei.shape[1] else float("nan")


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
    pc_all = piece_labels(xy)                       # 93 号: 过滤前的物理切片编号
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
    DATA[s] = dict(X=X.iloc[keep], coo=xy[keep], y=lab[keep], mouse=r.mouse, genotype=r.genotype, age=r.age, sex=r.sex, piece=pc_all[keep])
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
    d["X"] = d["X"].iloc[mk]; d["coo"] = d["coo"][mk]; d["y"] = d["y"][mk]; d["piece"] = d["piece"][mk]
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




# ======================= 93 号: 物理切片与跨切片边的诊断 =======================
for s, d in DATA.items(): PIECE_OF[d["coo"].tobytes()] = d["piece"]
assert len(PIECE_OF) == len(DATA), "两个 sample 的坐标数组完全相同, 无法区分"
drows = []
for s, d in DATA.items():
    n = len(d["coo"]); pcs, cnt = np.unique(d["piece"], return_counts=True)
    er = edges_for_k(d["coo"], "real"); es = edges_for_k(d["coo"], "strict", 0); ew = edges_for_k(d["coo"], "strictpiece", 0)
    dv = C.degree_vector
    drows.append(dict(section=s, mouse=d["mouse"], n_spots=n, n_pieces=len(pcs), n_pieces_ge20=int((cnt >= 20).sum()),
                      cross_real=cross_frac(er, d["piece"]), cross_strict=cross_frac(es, d["piece"]),
                      cross_strictpiece=cross_frac(ew, d["piece"]),
                      degdiff_strictpiece=int(np.abs(dv(er, n) - dv(ew, n)).max()),
                      overlap_real_strict=float(len(set(map(tuple, er.T)) & set(map(tuple, es.T))) / max(er.shape[1], 1)),
                      overlap_real_strictpiece=float(len(set(map(tuple, er.T)) & set(map(tuple, ew.T))) / max(er.shape[1], 1))))
D = pd.DataFrame(drows); D.to_csv(os.path.join(OUT, f"93_sc_diag_{TAG}.csv"), index=False)
P(f"\n  诊断 ({len(D)} 个 sample): 物理切片数 (≥20 个点) 分布 {D.n_pieces_ge20.value_counts().sort_index().to_dict()}")
P(f"  跨物理切片的边比例 (sample 均值; 中位数): 真图 {D.cross_real.mean():.4f} ({D.cross_real.median():.4f}); "
  f"严格保度 (sample 内) {D.cross_strict.mean():.4f} ({D.cross_strict.median():.4f}); "
  f"严格保度 (切片内) {D.cross_strictpiece.mean():.4f} ({D.cross_strictpiece.median():.4f})")
P(f"  切片内严格保度图与真图逐点度差的最大值: {D.degdiff_strictpiece.max()} (应为 0)")
P(f"  与真图重合的边比例: sample 内 {D.overlap_real_strict.mean():.4f}; 切片内 {D.overlap_real_strictpiece.mean():.4f}")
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
rows = []
for k in range(NFOLD):
    f = make_fold(k)
    for sd in SEEDS:
        for g in ["real", "strict", "strictpiece"]:
            m = C.train_sage(f["Etr"], f["trs_coo"], f["ytr"], f["nc"], sd, g)
            for b in f["te"]:
                rec(b, f"expr-SAGE[{g}]", sd, C.sage_proba(m, b["X"], b["coo"]))
    C.log(f"  折 {k + 1}/{NFOLD} 完成 (测试 {len(f['te'])} 个 sample, {f['nc']} 类)")

R = pd.DataFrame(rows); R = R[R.variant == "raw"]
R.to_csv(os.path.join(OUT, f"93_sc_persection_{TAG}.csv"), index=False)
S = R.groupby(["model", "mouse", "section"], as_index=False)["bAcc"].mean()
M = S.groupby(["model", "mouse"], as_index=False)["bAcc"].mean()
M.to_csv(os.path.join(OUT, f"93_sc_permouse_{TAG}.csv"), index=False)
T = M.pivot(index="mouse", columns="model", values="bAcc")
from scipy.stats import wilcoxon
P("\n" + "=" * 100); P(f"93 号: 物理切片内的严格保度对照 ({TAG}; 单位 = 小鼠, n = {len(T)})"); P("=" * 100)
for c in ["expr-SAGE[real]", "expr-SAGE[strict]", "expr-SAGE[strictpiece]"]:
    P(f"  {c:26s} bAcc = {T[c].mean():.3f} ± {T[c].std():.3f}")
summ = []
for name, a_, b_, prim in [("① 真图 − 严格保度 (切片内)", "expr-SAGE[real]", "expr-SAGE[strictpiece]", True),
                           ("真图 − 严格保度 (sample 内, 同 85 号)", "expr-SAGE[real]", "expr-SAGE[strict]", False),
                           ("严格保度 (sample 内) − 严格保度 (切片内)", "expr-SAGE[strict]", "expr-SAGE[strictpiece]", False)]:
    d = (T[a_] - T[b_]).values; s = C.paired_summary(d)
    s.update(comparison=name, primary=prim, p_wilcoxon_approx=float(wilcoxon(d, method="approx").pvalue))
    summ.append(s)
    P(f"  {name:40s} Δ = {s['mean_diff']:+.3f}  95% CI [{s['ci95_lo']:+.3f}, {s['ci95_hi']:+.3f}]  正向 {s['n_positive']}/{s['n']}  "
      f"Wilcoxon p (正态近似) = {s['p_wilcoxon_approx']:.2g}")
pd.DataFrame(summ).to_csv(os.path.join(OUT, f"93_sc_summary_{TAG}.csv"), index=False)
P(f"  对照: 85 号同一比较为 +0.174 [+0.156, +0.191], 62/67")
open(os.path.join(OUT, f"93_sc_log_{TAG}.txt"), "w").write("\n".join(log_lines))
P(f"\n[已存] 93_sc_*_{TAG}.csv")