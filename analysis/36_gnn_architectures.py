"""
89. 图模型架构对照: 空间增益是否只属于 GraphSAGE? —— 在 GCN 与 GAT 上重做图对照
    将图对照扩展到 GraphSAGE 以外的架构。
    不修改 85 号脚本与 dlpfc_common.py; 数据读取、分折、预处理逐段照抄 85 号 (脊髓) 或直接调用 dlpfc_common (DLPFC),
    训练循环直接复用 dlpfc_common.train_sage (只把其中的网络类替换为 GCN / GAT)。

=== 预先设定 (在看到任何结果之前写定, 请勿在看到结果后改动) ===
数据与协议:  DATASET=spinal (默认): 与 85 号主设置完全相同 —— LABEL_SET=full, COHORT=all, K=8, 按小鼠分 10 折
                 (按基因型×年龄排序后轮流分配), 种子 0,1,2, HVG 2000 / StandardScaler / PCA(100) 只在训练小鼠上拟合,
                 15% 随机验证点早停 (patience 30), 统计单位 = 小鼠 (n = 67)。
             DATASET=dlpfc: 与 79 号相同 —— 留一个体 3 折, k = 15, 统计单位 = 切片 (n = 12, 嵌套于 3 个供体; 供体层面
                 精确检验的最小 p = 0.25, 只作描述)。
架构 (ARCHS, 默认 sage,gcn,gat; 三者同骨架: 2 层图卷积, hidden 128, ReLU, 第一层后 dropout 0.3, 线性输出层):
             sage = SAGEConv (mean 聚合; 自身与邻居均值各有一套权重)       —— 重跑, 用于同批次比较并核对 85 号可复现
             gcn  = GCNConv  (对称归一化, 自动加自环; 自身与邻居共用一套权重, 即加权平均后再变换)
             gat  = GATConv  (4 头 × 32 = 128, 拼接; 自动加自环; 注意力加权平均, 自身与邻居共用一套权重)
训练图 ∈ {real, strict(严格保度, 双边交换), rand(全随机)};  推理对照: real 训练 → 测试图 none / strict; rand 训练 → 测试图 real。
另有无图 logistic 与同骨架 MLP (与 85 号相同) 作为同批次基线。

主要比较 (每个新架构一个, 共 2 个, Holm 校正):  ① GCN: 真图 − 严格保度图   ② GAT: 真图 − 严格保度图
   预期: 两者都 > 0 (若 85 号的结论是 "空间结构" 而不是 "SAGE 的性质")。
次要比较 (不做多重校正, 只作描述):  各架构的 真图 − logistic、真图 − MLP、真图训练推理去掉邻居 − 真图、严格保度 − 全随机;
   SAGE 重跑的 真图 − 严格保度 (应与 85 号的 +0.174 接近)。
预设假设 H3 (来自 87 号 "上下文 vs 平滑" 的结论):  GCN / GAT 把自身与邻居混在一起再用同一套权重变换, 相当于在特征层面做
   (加权) 平滑, 没有 SAGE 那种 "自身 + 邻居均值分开加权" 的上下文结构。脊髓中特征平滑有害 (87 号: smooth − self = −0.03),
   因此预期  SAGE 真图 > GCN 真图  且  SAGE 真图 > GAT 真图  (单位 = 小鼠, 双侧 Wilcoxon)。
   若 H3 不成立, 如实报告; 它不影响主要比较的解读。

数据: 脊髓同 85 号 (ALS_DIR, 默认 /mnt/e/spatial_diff/dataset/als_st_mouse); DLPFC 同 79 号 (dlpfc_common 中的路径)。
运行 (WSL, spatial_diff 环境; 与 dlpfc_common.py 放在同一目录):
    cd /mnt/e/whole_body/scripts
    python 89_gnn_arch_controls.py 2>&1 | tee 89_spinal_log.txt                    # 主分析: 脊髓
    DATASET=dlpfc python 89_gnn_arch_controls.py 2>&1 | tee 89_dlpfc_log.txt      # 第二个组织: DLPFC
可选环境变量: ARCHS=gcn,gat (跳过 SAGE 重跑)  SEEDS=0,1,2  NFOLD=10  K  LABEL_SET  COHORT  MIN_COUNTS=100  MAX_EPOCHS(仅冒烟测试)
运行时间 (估计): 脊髓 每折 30 次训练 × 10 折, RTX 4090 上约 30–60 分钟; DLPFC 约 20–40 分钟 (严格保度图的构建在 CPU 上, 占大头)。
冒烟测试 (2026-11-16, 云端 CPU, torch 2.5.1 / PyG 2.8.1): 脊髓 9 只小鼠 × 3 折 × 1 种子 × 15 轮、DLPFC 12 张切片 × 1 种子 × 10 轮,
    两条路径均跑通并写出全部输出; 这些数字只用于检查流程, 不能作为结果。
输出 (OUT 目录, 不覆盖任何已有文件):
    89_gnn_persection_<tag>.csv  89_gnn_perunit_<tag>.csv  89_gnn_summary_<tag>.csv  89_gnn_log_<tag>.txt
    <tag> = spinal_<LABEL_SET>_<COHORT>_k<K>  或  dlpfc_k<K>
"""
import os, sys, re, glob, time, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA

DATASET = os.environ.get("DATASET", "spinal")
OUT = os.environ.get("OUT_DIR", C.OUT)
ALS = os.environ.get("ALS_DIR", "/mnt/e/spatial_diff/dataset/als_st_mouse")
LABEL_SET = os.environ.get("LABEL_SET", "full")
COHORT = os.environ.get("COHORT", "all")
K = int(os.environ.get("K", "8" if DATASET == "spinal" else "15"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
ARCHS = [a.strip() for a in os.environ.get("ARCHS", "sage,gcn,gat").split(",") if a.strip()]
MIN_COUNTS = int(os.environ.get("MIN_COUNTS", "100"))
MIN_SPOTS_SECTION = 30
GRAPHS = ["real", "strict", "rand"]
TAG = f"spinal_{LABEL_SET}_{COHORT}_k{K}" if DATASET == "spinal" else f"dlpfc_k{K}"
UNIT = "mouse" if DATASET == "spinal" else "section"
assert DATASET in ("spinal", "dlpfc"), DATASET
assert set(ARCHS) <= {"sage", "gcn", "gat"}, ARCHS
os.makedirs(OUT, exist_ok=True)
for f in [f"89_gnn_persection_{TAG}.csv", f"89_gnn_perunit_{TAG}.csv", f"89_gnn_summary_{TAG}.csv"]:
    if os.path.exists(os.path.join(OUT, f)) and os.environ.get("OVERWRITE") != "1":
        sys.exit(f"{f} 已存在; 为避免覆盖, 请先改名或设 OVERWRITE=1")
log_lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log_lines.append(s)


# ---------- 图构建使用本脚本的 K (同 85 号) ----------
def edges_for_k(coo, gtype, seed=0):
    if gtype == "real": return C.e_real(coo, k=K)
    if gtype in ("degpres", "outdeg"): return C.e_degpres(coo, k=K, seed=seed)
    if gtype == "strict": return C.e_strict_degpres(coo, k=K, seed=seed)
    if gtype == "rand": return C.e_rand(coo, k=K, seed=seed)
    if gtype == "none": return np.zeros((2, 0), dtype=np.int64)
    raise ValueError(gtype)
C.edges_for = edges_for_k


# ---------- 三种同骨架图网络; 通过替换 C._sage_class 复用 C.train_sage 的训练循环 ----------
def _arch_class(arch):
    import torch.nn as nn, torch.nn.functional as F
    from torch_geometric.nn import SAGEConv, GCNConv, GATConv

    def conv(i, o):
        if arch == "sage": return SAGEConv(i, o)
        if arch == "gcn": return GCNConv(i, o)                       # 默认 add_self_loops=True, normalize=True
        if arch == "gat": return GATConv(i, o // 4, heads=4)          # 4 头拼接 → o 维; 默认 add_self_loops=True
        raise ValueError(arch)

    class Net(nn.Module):
        def __init__(self, ind, nc, hid=128):
            super().__init__(); self.dp = nn.Dropout(0.3)
            self.a = conv(ind, hid); self.b = conv(hid, hid); self.o = nn.Linear(hid, nc)

        def forward(self, x, ei):
            h = F.relu(self.a(x, ei)); h = self.dp(h); h = F.relu(self.b(h, ei)); return self.o(h)
    return Net


CUR = {"arch": "sage"}
C._sage_class = lambda: _arch_class(CUR["arch"])

# 冒烟测试用: 限制最大轮数 (正式运行不要设置; 不设置时与 dlpfc_common.train_sage 完全相同)
if os.environ.get("MAX_EPOCHS"):
    import builtins
    _range = builtins.range; _cap = int(os.environ["MAX_EPOCHS"])
    def _train_capped(*a, **k):
        builtins.range = lambda *r: _range(min(r[0], _cap)) if r == (200,) else _range(*r)
        try: return _orig_train(*a, **k)
        finally: builtins.range = _range
    _orig_train = C.train_sage; C.train_sage = _train_capped
    P(f"[冒烟测试] MAX_EPOCHS={_cap}")


# ======================= 数据 =======================
def coarse(lab):
    l = lab.lower()
    if l == "vent_horn": return "Ventral horn"
    if l == "dors_horn": return "Dorsal horn"
    if l in ("med_grey", "cent_can"): return "Medial grey"
    if l.endswith("_white"): return "White matter"
    if l.endswith("_edge"): return "Edge"
    return "Drop"


def load_spinal():
    """逐段照抄 85 号第 1–3 节 (元数据、计数与标注、预处理)。"""
    from sklearn.neighbors import NearestNeighbors
    allf = [f for f in glob.glob(os.path.join(ALS, "**", "*"), recursive=True)
            if os.path.isfile(f) and "__MACOSX" not in f and not os.path.basename(f).startswith("._")]
    f_names = [f for f in allf if os.path.basename(f) == "mouse_sample_names_sra.tsv"]
    if not f_names: sys.exit("未找到 metadata/mouse_sample_names_sra.tsv (ALS_DIR 设置同 85 号)")
    meta = pd.read_csv(f_names[0], sep="\t", dtype=str)
    geno = lambda b: "ATG7" if "ATG7" in str(b) else ("G93A" if "G93A" in str(b) else ("WT" if "WT" in str(b) else str(b)))
    meta["genotype"] = meta["breed"].map(geno); meta["mouse"] = meta["isolate"].astype(str)
    meta["arr_id"] = meta["sample_name"].str.replace(r"_\d+$", "", regex=True)
    cnt_files = {re.sub(r"_stdata_aligned_counts_IDs\.txt$", "", os.path.basename(f)): f
                 for f in allf if f.endswith("_stdata_aligned_counts_IDs.txt")}
    ann_files = {re.sub(r"\.tsv\.annotations\.tsv$", "", os.path.basename(f)): f
                 for f in allf if f.endswith(".annotations.tsv")}
    meta["has_counts"] = meta["sample_name"].isin(cnt_files); meta["has_ann"] = meta["arr_id"].isin(ann_files)
    if COHORT == "wt": meta = meta[meta.genotype == "WT"]
    elif COHORT != "all": sys.exit(f"未知 COHORT={COHORT}")
    meta = meta[meta.has_counts & meta.has_ann].reset_index(drop=True)

    ann_cache = {}
    def read_ann(arr):
        if arr not in ann_cache:
            a = pd.read_csv(ann_files[arr], sep="\t")
            labcols = [c for c in a.columns if c not in ("Slide", "Array", "xPos", "yPos")]
            M = a[labcols].values
            lab = np.where(M.sum(1) == 1, np.array(labcols, dtype=object)[M.argmax(1)], "Undefined")
            ann_cache[arr] = (a[["xPos", "yPos"]].values.astype(float), lab)
        return ann_cache[arr]

    DATA = {}
    for _, r in meta.iterrows():
        s = r.sample_name
        df = pd.read_csv(cnt_files[s], sep="\t", index_col=0); df = df.loc[~df.index.duplicated()]
        xy = np.array([[float(v) for v in str(c).split("_")[:2]] for c in df.columns]); X = df.T
        axy, alab = read_ann(r["arr_id"])
        dist, idx = NearestNeighbors(n_neighbors=1).fit(axy).kneighbors(xy)
        ok = dist[:, 0] < 0.1
        lab = np.where(ok, alab[idx[:, 0]], "Undefined").astype(object)
        if LABEL_SET == "coarse": lab = np.array([coarse(l) for l in lab], dtype=object)
        elif LABEL_SET != "full": sys.exit(f"未知 LABEL_SET={LABEL_SET}")
        keep = (lab != "Undefined") & (lab != "Drop") & (X.values.sum(1) >= MIN_COUNTS)
        if keep.sum() < MIN_SPOTS_SECTION: continue
        DATA[s] = dict(X=X.iloc[keep], coo=xy[keep], y=lab[keep], unit=r.mouse, genotype=r.genotype, age=r.age)
    sec_has = pd.Series({c: np.mean([c in set(d["y"]) for d in DATA.values()])
                         for c in sorted(set(np.concatenate([d["y"] for d in DATA.values()])))})
    KEEP = sorted(sec_has[sec_has >= 0.5].index)        # 预设 (同 85 号): 至少在一半切片中出现的类别
    for s in list(DATA):
        d = DATA[s]; mk = np.isin(d["y"], KEEP)
        d["X"] = d["X"].iloc[mk]; d["coo"] = d["coo"][mk]; d["y"] = d["y"][mk]
        if len(d["y"]) < MIN_SPOTS_SECTION: del DATA[s]
    import scanpy as sc, anndata as adlib
    genes = sorted(set.intersection(*[set(d["X"].columns) for d in DATA.values()]))
    for s, d in DATA.items():
        a = adlib.AnnData(X=sp.csr_matrix(d["X"][genes].values.astype(np.float32)))
        sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
        d["expr"] = a.X.tocsr(); del d["X"]
    P(f"  脊髓: {len(DATA)} 张切片, {len({d['unit'] for d in DATA.values()})} 只小鼠, {len(KEEP)} 类, 共同基因 {len(genes)}")
    return DATA


def spinal_folds(DATA):
    """同 85 号第 4 节: 按基因型×年龄×小鼠排序后轮流分配到 NFOLD 折。"""
    mice = pd.DataFrame([(d["unit"], d["genotype"], d["age"]) for d in DATA.values()],
                        columns=["mouse", "genotype", "age"]).drop_duplicates("mouse")
    mice = mice.sort_values(["genotype", "age", "mouse"]).reset_index(drop=True)
    nfold = int(os.environ.get("NFOLD", str(len(mice) if COHORT == "wt" else 10)))
    mice["fold"] = np.arange(len(mice)) % nfold
    fold_of = dict(zip(mice.mouse, mice.fold))

    def make_fold(k):
        trs = [s for s, d in DATA.items() if fold_of[d["unit"]] != k]
        tes = [s for s, d in DATA.items() if fold_of[d["unit"]] == k]
        Xtr = sp.vstack([DATA[s]["expr"] for s in trs]).tocsr(); hv = C.hvg_idx(Xtr)
        Etr = Xtr[:, hv].toarray(); scl = StandardScaler().fit(Etr)
        pca = PCA(100, random_state=C.SEED).fit(scl.transform(Etr))
        Pj = lambda X: pca.transform(scl.transform(X)).astype(np.float32)
        ytr_raw = np.concatenate([DATA[s]["y"] for s in trs]); le = LabelEncoder().fit(ytr_raw)
        f = dict(Etr=Pj(Etr), ytr=le.transform(ytr_raw), nc=len(le.classes_), trs_coo=[DATA[s]["coo"] for s in trs], te=[])
        for s in tes:
            d = DATA[s]; ke = np.isin(d["y"], le.classes_)
            y = le.transform(d["y"][ke]); coo = d["coo"][ke]
            f["te"].append(dict(section=s, X=Pj(d["expr"][:, hv].toarray()[ke]), y=y, coo=coo, pur=C.purity(coo, y, k=K)))
        return f
    return nfold, make_fold, mice


def dlpfc_folds():
    DATA, have = C.load_dlpfc()
    held = list(C.SUBJECTS)
    def make_fold(i):
        f = C.build_fold(DATA, have, held[i])
        for b in f["te"]: b["pur"] = C.purity(b["coo"], b["y"], k=K)
        return f
    meta = {s: dict(unit=s, genotype=C.SEC2SUBJ[s], age="") for s in have}   # 统计单位 = 切片; 供体放在 genotype 列
    return len(held), make_fold, meta


if DATASET == "spinal":
    DATA = load_spinal(); NF, make_fold, MICE = spinal_folds(DATA)
    INFO = {s: dict(unit=d["unit"], genotype=d["genotype"], age=d["age"]) for s, d in DATA.items()}
else:
    NF, make_fold, INFO = dlpfc_folds()
P(f"  {DATASET}: {NF} 折; K = {K}; 架构 {ARCHS}; 训练图 {GRAPHS}; 种子 {SEEDS}; 统计单位 = {UNIT}")


# ======================= 训练与评估 =======================
import torch
rows = []
def rec(b, arch, model, seed, P_):
    i = INFO[b["section"]]
    rows.append(dict(section=b["section"], unit=i["unit"], genotype=i["genotype"], age=i["age"], arch=arch, model=model,
                     seed=seed, **C.eval_section(b["y"], P_.argmax(1), b["pur"], bins=True)))

t0 = time.time()
for k in range(NF):
    f = make_fold(k)
    clf = LogisticRegression(max_iter=3000).fit(f["Etr"], f["ytr"])
    for b in f["te"]:
        Pl = np.zeros((len(b["y"]), f["nc"])); Pl[:, clf.classes_] = clf.predict_proba(b["X"]); rec(b, "-", "logistic", -1, Pl)
    for sd in SEEDS:
        m = C.train_sage(f["Etr"], f["trs_coo"], f["ytr"], f["nc"], sd, arch="mlp")
        for b in f["te"]:
            with torch.no_grad():
                rec(b, "-", "MLP", sd, torch.softmax(m(torch.tensor(b["X"]).to(C.device())), 1).cpu().numpy())
        for arch in ARCHS:
            CUR["arch"] = arch
            for g in GRAPHS:
                m = C.train_sage(f["Etr"], f["trs_coo"], f["ytr"], f["nc"], sd, g)
                for b in f["te"]:
                    rec(b, arch, g, sd, C.sage_proba(m, b["X"], b["coo"]))
                    if g == "real":
                        rec(b, arch, "real|test none", sd, C.sage_proba(m, b["X"], b["coo"], test_graph="none"))
                        rec(b, arch, "real|test strict", sd, C.sage_proba(m, b["X"], b["coo"], test_graph="strict", seed=sd))
                    if g == "rand":
                        rec(b, arch, "rand|test real", sd, C.sage_proba(m, b["X"], b["coo"], test_graph="real"))
    C.log(f"  折 {k + 1}/{NF} 完成 (测试 {len(f['te'])} 张切片, {f['nc']} 类; 已用 {(time.time() - t0) / 60:.1f} 分钟)")

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, f"89_gnn_persection_{TAG}.csv"), index=False)
# 先在切片内对种子取平均, 再在统计单位内对切片取平均 (同 85 号)
S = R.groupby(["arch", "model", "unit", "section"], as_index=False)[["bAcc", "acc", "acc_boundary", "acc_core"]].mean()
U = S.groupby(["arch", "model", "unit"], as_index=False)[["bAcc", "acc", "acc_boundary", "acc_core"]].mean()
U = U.merge(pd.DataFrame(INFO.values()).drop_duplicates("unit"), on="unit")
U.to_csv(os.path.join(OUT, f"89_gnn_perunit_{TAG}.csv"), index=False)
tab = lambda a, m: U[(U.arch == a) & (U.model == m)].set_index("unit").sort_index()

P("\n" + "=" * 110)
P(f"架构对照 ({TAG}; 统计单位 = {UNIT}, n = {U.unit.nunique()})"); P("=" * 110)
for a, m in [("-", "logistic"), ("-", "MLP")] + [(a, m) for a in ARCHS for m in
             ["real", "strict", "rand", "real|test none", "real|test strict", "rand|test real"]]:
    T = tab(a, m)
    if len(T): P(f"  {a:5s} {m:18s} bAcc={T.bAcc.mean():.3f}±{T.bAcc.std():.3f}  边界<.5={T.acc_boundary.mean():.3f}  核心≥.95={T.acc_core.mean():.3f}")

COMPS = []
for a in [x for x in ("gcn", "gat") if x in ARCHS]:
    COMPS.append((f"{a.upper()}: 真图 − 严格保度", (a, "real"), (a, "strict"), "primary"))
for a in ARCHS:
    if a == "sage":
        COMPS.append(("SAGE(重跑): 真图 − 严格保度", (a, "real"), (a, "strict"), "secondary"))
    COMPS += [(f"{a.upper()}: 真图 − logistic", (a, "real"), ("-", "logistic"), "secondary"),
              (f"{a.upper()}: 真图 − MLP", (a, "real"), ("-", "MLP"), "secondary"),
              (f"{a.upper()}: 真图 − 全随机", (a, "real"), (a, "rand"), "secondary"),
              (f"{a.upper()}: 严格保度 − 全随机", (a, "strict"), (a, "rand"), "secondary"),
              (f"{a.upper()}: 推理去掉邻居 − 真图", (a, "real|test none"), (a, "real"), "secondary"),
              (f"{a.upper()}: 推理用严格保度图 − 真图", (a, "real|test strict"), (a, "real"), "secondary")]
if "sage" in ARCHS:
    for a in [x for x in ("gcn", "gat") if x in ARCHS]:
        COMPS.append((f"H3: SAGE 真图 − {a.upper()} 真图", ("sage", "real"), (a, "real"), "H3"))
        COMPS.append((f"SAGE 增益 − {a.upper()} 增益 (真图−严格保度)", None, a, "secondary"))

summ = []
for name, A_, B_, kind in COMPS:
    if A_ is None:                                   # 增益之差: (SAGE real − strict) − (arch real − strict)
        gs = tab("sage", "real").bAcc - tab("sage", "strict").bAcc
        ga = tab(B_, "real").bAcc - tab(B_, "strict").bAcc
        common = gs.index.intersection(ga.index); d = (gs.loc[common] - ga.loc[common]).values
    else:
        a, b_ = tab(*A_), tab(*B_)
        if not len(a) or not len(b_): continue
        common = a.index.intersection(b_.index); d = (a.bAcc.loc[common] - b_.bAcc.loc[common]).values
    s = C.paired_summary(d)
    if DATASET == "dlpfc":                           # 切片嵌套于供体: 用两级自助法 CI 并给出各供体均值
        grp = np.array([INFO[u]["genotype"] for u in common]); s.update(C.paired_summary(d, grp))
    s.update(comparison=name, kind=kind)
    summ.append(s)
SM = pd.DataFrame(summ)
SM["p_holm_primary"] = np.nan
pm = (SM.kind == "primary").values
if pm.any(): SM.loc[pm, "p_holm_primary"] = C.holm(SM.loc[pm, "p_wilcoxon"].values)
P(f"\n  配对比较 (单位 = {UNIT}; 主要比较做 Holm 校正; H3 与其余为预设的次要比较):")
for _, s in SM.iterrows():
    P(f"    [{s['kind']:9s}] {s['comparison']:38s} Δ={s['mean_diff']:+.3f}  95%CI[{s['ci95_lo']:+.3f},{s['ci95_hi']:+.3f}]  "
      f"正向 {s['n_positive']}/{s['n']}  Wilcoxon p={s['p_wilcoxon']:.2g}" +
      (f"  Holm p={s['p_holm_primary']:.2g}" if s["kind"] == "primary" else "") +
      (f"  各供体 {s['group_means']}" if "group_means" in s and isinstance(s.get("group_means"), str) else ""))
SM.to_csv(os.path.join(OUT, f"89_gnn_summary_{TAG}.csv"), index=False)

if DATASET == "spinal" and "sage" in ARCHS:
    ref = os.path.join(OUT, "85_sc_permouse_full_all_k8.csv")
    if TAG == "spinal_full_all_k8" and os.path.exists(ref):
        r85 = pd.read_csv(ref); r85 = r85[r85.variant == "raw"].set_index(["model", "mouse"]).bAcc
        P("\n  与 85 号的一致性 (SAGE 重跑 vs 85 号, 小鼠均值):")
        for m89, m85 in [("real", "expr-SAGE[real]"), ("strict", "expr-SAGE[strict]")]:
            T = tab("sage", m89).bAcc; T.index = T.index.astype(str)
            o = r85.xs(m85, level="model"); o.index = o.index.astype(str); c = T.index.intersection(o.index)
            P(f"    {m89:7s} 89 号 {T.loc[c].mean():.3f}  85 号 {o.loc[c].mean():.3f}  逐小鼠最大差 {np.abs(T.loc[c] - o.loc[c]).max():.3f}")

open(os.path.join(OUT, f"89_gnn_log_{TAG}.txt"), "w").write("\n".join(log_lines))
P(f"\n[已存] 89_gnn_*_{TAG}.csv / 89_gnn_log_{TAG}.txt  (用时 {(time.time() - t0) / 60:.1f} 分钟)")
