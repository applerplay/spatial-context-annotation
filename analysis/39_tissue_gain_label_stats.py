# -*- coding: utf-8 -*-
"""
97. 五个组织的空间增益与标签统计 (Fig 5 / S14; 2026-11-30 添加, 取代 86 号的汇总; 86 号不改)

与 86 号相比只改两处:
 1. 空间增益统一为 [真实训练图, 真实测试图] − [完全随机训练图 (dlpfc_common.e_rand), 真实测试图] 的 balanced accuracy:
      DLPFC   79_graph_controls_persection.csv  (early_stop, sage, test_graph = real; train real − rand; 种子先平均)
      心脏     96_heart_paired.csv                (real − rand; 取代 67 号训练与测试都随机的对照)
      全鼠     95_wb_eval.csv                     (训练折内 HVG 协议; sage − sage_rand; 取代 12 号训练与测试都随机的对照)
      乳腺癌   78_breast_homophily_mapB.csv       (gain_real_minus_rand, 已是该定义)
      脊髓     85_sc_persection_full_all_k8.csv   (expr-SAGE[real] − expr-SAGE[rand], 已是该定义)
 2. 脊髓的标签统计只用 85 号模型实际使用的点: 86 号漏了 85 号的总计数过滤 (MIN_COUNTS = 100), 多算了 215 个点。
    这里按 85 号的读取与过滤顺序重建点集, 并逐个阵列样本核对点数与 85_sc_persection 的 n 相同。
其余 (同标签邻居比例、类别校正同配性、LI 的定义与 kNN 图, 各组织的点集与 k) 与 86 号相同, metrics() 原样照抄。

相关分析:
  A. 前三个组织 23 张切片 (DLPFC 12 + 心脏 7 + 全鼠 4): 全部、DLPFC 内、心脏内、依次去掉一个组织;
     指标 = 同标签邻居比例、校正同配性、LI, 另报 75 号的 consistency 列 (与原文 ρ = 0.81 的定义相同)
  B. 五个组织 96 个单位 (DLPFC / 全鼠按切片, 心脏 / 乳腺癌按患者, 脊髓按小鼠平均, k = 8)
  C. 脊髓组织内 (67 只小鼠): 与 真图 − 随机 及 真图 − 严格保度 的 Spearman
  置换检验 20,000 次 (与 75 / 86 号相同: default_rng(0), 双侧 |ρ_null| ≥ |ρ|)
输出 (已存在则加时间戳): 97_label_stats.csv (逐切片, 列同 86 号另加 gain_source)、97_tissue_summary.csv、97_correlations.csv
运行 (spatial_diff, CPU 几分钟; 需先跑完 95、96):  python 97_tissue_gain_label_stats.py
可选: WB_EVAL=..., HEART_PAIRED=... 指定 95 / 96 的输出文件 (默认 OUT_DIR 下的 95_wb_eval.csv、96_heart_paired.csv)
"""
import os, sys, re, glob, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
if os.environ.get("CONDA_DEFAULT_ENV") not in ("spatial_diff", "spatial_diff_reconstruct") and os.environ.get("ALLOW_ENV") != "1":   # 12-02: 也接受重建环境
    sys.exit(f"请在 spatial_diff 环境中运行 (当前: {os.environ.get('CONDA_DEFAULT_ENV')}); 结果依赖 numpy / pandas / scanpy / sklearn 的版本, "
             "须与原分析相同。测试时可设 ALLOW_ENV=1")
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

OUT = os.environ.get("OUT_DIR", C.OUT); PRED = os.path.join(OUT, "preds")
FEAT = os.environ.get("FEAT_DIR", C.FEAT)
KD = os.environ.get("KD_DIR", "/mnt/e/spatial_diff/dataset/kuppe_heart")
H5AD_WB = os.environ.get("H5AD", "/mnt/e/whole_body/data/GSE248904_All_Samples.h5ad")
WU = os.environ.get("WU_DIR", "/mnt/e/spatial_diff/dataset/Wu2021_BreastCancer")   # 实际数据目录 (86 号默认的 wu2021_breast 不存在)
ALS = os.environ.get("ALS_DIR", "/mnt/e/spatial_diff/dataset/als_st_mouse")
WB_EVAL = os.environ.get("WB_EVAL", os.path.join(OUT, "95_wb_eval.csv"))
HEART_PAIRED = os.environ.get("HEART_PAIRED", os.path.join(OUT, "96_heart_paired.csv"))
MIN_COUNTS = 100; MIN_SPOTS_SECTION = 30          # 同 85 号默认
NPERM = int(os.environ.get("NPERM", "20000"))


def out_path(name):
    p = os.path.join(OUT, name)
    if os.path.exists(p): p = p.replace(".csv", f"_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    return p


# ---------------- 86 号的标签统计, 原样 ----------------
def knn_edges(coo, k):
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(coo))).fit(coo)
    _, idx = nn.kneighbors(coo); idx = idx[:, 1:]
    return np.repeat(np.arange(len(coo)), idx.shape[1]), idx.reshape(-1), idx


def metrics(y, coo, k):
    y = np.asarray(y).astype(str)
    a, b, idx = knn_edges(coo, k)
    h = float((y[idx] == y[:, None]).mean())
    p = pd.Series(y).value_counts(normalize=True).values; hr = float((p ** 2).sum())
    cls, yi = np.unique(y, return_inverse=True); nc = len(cls)
    J = np.zeros((nc, nc)); np.add.at(J, (yi[a], yi[b]), 1); np.add.at(J, (yi[b], yi[a]), 1)
    J /= J.sum(); pb = J.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        num = np.nansum(np.where(J > 0, J * np.log(J), 0)); den = np.nansum(np.where(pb > 0, pb * np.log(pb), 0))
    li = float(2 - num / den) if den != 0 else np.nan
    return dict(homophily=h, adjusted=(h - hr) / (1 - hr), LI=li, n_classes=nc, n_spots=len(y), k=k)


# ---------------- 统一定义的增益 ----------------
G = {}
R79 = pd.read_csv(os.path.join(OUT, "79_graph_controls_persection.csv"), dtype={"section": str})
R79 = R79[(R79.protocol == "early_stop") & (R79.model == "sage") & (R79.test_graph == "real")]
g = R79.groupby(["section", "train_graph"]).bAcc.mean().unstack()
for s, v in (g["real"] - g["rand"]).items(): G[("DLPFC", s)] = v
H = pd.read_csv(HEART_PAIRED)
for _, r in H.iterrows(): G[("Heart", str(r["test_slice"]))] = r["real"] - r["rand"]
E = pd.read_csv(WB_EVAL); E = E[E.protocol == "foldwise_hvg"]
g = E.groupby(["section", "model"]).bAcc.mean().unstack()
for s, v in (g["sage"] - g["sage_rand"]).items(): G[("Whole-body", s)] = v
gB = pd.read_csv(os.path.join(OUT, "78_breast_homophily_mapB.csv"), dtype={"patient": str}).set_index("patient")["gain_real_minus_rand"].to_dict()
R85 = pd.read_csv(os.path.join(OUT, "85_sc_persection_full_all_k8.csv"), dtype={"mouse": str, "section": str})
R85 = R85[R85.variant == "raw"]
g = R85.groupby(["section", "model"]).bAcc.mean().unstack()
gS = (g["expr-SAGE[real]"] - g["expr-SAGE[rand]"]).to_dict(); gS_strict = (g["expr-SAGE[real]"] - g["expr-SAGE[strict]"]).to_dict()
n85 = R85.groupby("section").n.max().to_dict(); mouse_of = R85.drop_duplicates("section").set_index("section")["mouse"].to_dict()
SRC = {"DLPFC": "79 (sage, real − rand training graph, real test graph)", "Heart": "96 (real − rand training graph)",
       "Whole-body": "95 (fold-wise HVG; sage − sage_rand)", "Breast": "78 mapB (real − rand)",
       "Spinal cord": "85 full_all_k8 (real − rand)", "Spinal cord (k=15)": "85 full_all_k8 (real − rand)"}

rows = []
# DLPFC
for s in C.ALL:
    fp = os.path.join(FEAT, f"{s}_meta.csv")
    if not os.path.exists(fp): continue
    df = pd.read_csv(fp); df = df[pd.notna(df["layer_guess_reordered"])]
    rows.append(dict(dataset="DLPFC", section=s, unit=s, gain=G.get(("DLPFC", s), np.nan),
                     **metrics(df["layer_guess_reordered"].values, df[["pxl_row", "pxl_col"]].values.astype(float), 15)))
# 心脏
if os.path.isdir(KD):
    import anndata as adlib
    for f_ in sorted(glob.glob(f"{KD}/*.h5ad")):
        name = os.path.basename(f_).replace(".h5ad", "")
        ad = adlib.read_h5ad(f_); coo = np.asarray(ad.obsm["X_spatial"] if "X_spatial" in ad.obsm else ad.obsm["spatial"], float)
        rows.append(dict(dataset="Heart", section=name, unit=name, gain=G.get(("Heart", name), np.nan),
                         **metrics(ad.obs["cell_type_original"].astype(str).values, coo, 15)))
# 全鼠 (12 号的评估点与坐标)
if os.path.exists(H5AD_WB):
    import anndata as adlib
    obs = adlib.read_h5ad(H5AD_WB, backed="r").obs
    coords = np.column_stack([obs["x_scaled_image"].values, obs["y_scaled_image"].values]).astype(float)
    for s in ["CTRL_1", "CTRL_2", "LPS_1", "LPS_2"]:
        fp = os.path.join(PRED, f"meta_Subregion_{s}.npz")
        if not os.path.exists(fp): continue
        z = np.load(fp, allow_pickle=True)
        rows.append(dict(dataset="Whole-body", section=s, unit=s, gain=G.get(("Whole-body", s), np.nan),
                         **metrics(z["yev"], coords[z["ev_nodes"]], 15)))
# 乳腺癌 (86 号原样)
def mapB(c):
    c = str(c).lower()
    if "cancer" in c or "dcis" in c or "carcinoma" in c: return "Tumor"
    if "lymphocyte" in c or "tls" in c: return "Immune"
    if "stroma" in c or "adipose" in c or "normal" in c or "duct" in c or "gland" in c: return "Stroma/Normal"
    return "Drop"
def norm_bc(b):
    m = re.search(r"([ACGT]{12,20}-\d+)", str(b)); return m.group(1) if m else str(b)
if os.path.isdir(WU):
    allf = [f for f in glob.glob(os.path.join(WU, "**", "*"), recursive=True) if os.path.isfile(f)]
    for sid in ["1142243F", "1160920F", "CID4290", "CID4465", "CID44971", "CID4535"]:
        fs = [f for f in allf if sid in f]
        meta = [f for f in fs if re.search(r"metadata.*\.csv$", os.path.basename(f), re.I)]
        pos = [f for f in fs if re.search(r"tissue_positions.*\.csv$", os.path.basename(f))]
        if not (meta and pos): continue
        md = pd.read_csv(meta[0]); bcre = re.compile(r"[ACGT]{12,20}-\d+")
        bc_col = next((c for c in md.columns if md[c].astype(str).str.contains(bcre).mean() > 0.9), None)
        md.index = [norm_bc(b) for b in (md[bc_col] if bc_col else md.index)]
        lab = md["Classification"].map(mapB)
        P_ = pd.read_csv(pos[0], header=None)
        if not str(P_.iloc[0, 1]).strip().lstrip("-").isdigit(): P_ = pd.read_csv(pos[0])
        P_ = P_.iloc[:, :6]; P_.columns = ["barcode", "in_tissue", "r", "c", "pr", "pc"]; P_["barcode"] = P_["barcode"].map(norm_bc)
        P_ = P_.set_index("barcode"); common = [b for b in lab.index if b in P_.index]
        lab = lab.loc[common]; P_ = P_.loc[common]; keep = (lab != "Drop").values & (P_["in_tissue"].values == 1)
        rows.append(dict(dataset="Breast", section=sid, unit=sid, gain=gB.get(sid, np.nan),
                         **metrics(lab.values[keep], P_[["pr", "pc"]].values[keep].astype(float), 15)))
for ds in ["DLPFC", "Heart", "Whole-body", "Breast"]: print(f"{ds}: {sum(r['dataset'] == ds for r in rows)} 张")

# ---------------- 脊髓: 按 85 号的读取与过滤重建点集 ----------------
allf = [f for f in glob.glob(os.path.join(ALS, "**", "*"), recursive=True)
        if os.path.isfile(f) and "__MACOSX" not in f and not os.path.basename(f).startswith("._")]
cnt_files = {re.sub(r"_stdata_aligned_counts_IDs\.txt$", "", os.path.basename(f)): f for f in allf if f.endswith("_stdata_aligned_counts_IDs.txt")}
ann_files = {re.sub(r"\.tsv\.annotations\.tsv$", "", os.path.basename(f)): f for f in allf if f.endswith(".annotations.tsv")}
def read_counts(fp):                                       # 85 号, 原样
    df = pd.read_csv(fp, sep="\t", index_col=0); df = df.loc[~df.index.duplicated()]
    xy = np.array([[float(v) for v in str(c).split("_")[:2]] for c in df.columns])
    return df.T, xy
_ann = {}
def read_ann(arr):                                         # 85 号, 原样
    if arr not in _ann:
        a = pd.read_csv(ann_files[arr], sep="\t"); labcols = [c for c in a.columns if c not in ("Slide", "Array", "xPos", "yPos")]
        M = a[labcols].values; lab = np.where(M.sum(1) == 1, np.array(labcols, dtype=object)[M.argmax(1)], "Undefined")
        _ann[arr] = (a[["xPos", "yPos"]].values.astype(float), lab)
    return _ann[arr]
SP = {}
for s in sorted(gS):
    arr = re.sub(r"_\d+$", "", s)
    if s not in cnt_files or arr not in ann_files: continue
    X, xy = read_counts(cnt_files[s]); axy, alab = read_ann(arr)
    dist, idx = NearestNeighbors(n_neighbors=1).fit(axy).kneighbors(xy)
    lab = np.where(dist[:, 0] < 0.1, alab[idx[:, 0]], "Undefined").astype(object)
    keep = (lab != "Undefined") & (lab != "Drop") & (X.values.sum(1) >= MIN_COUNTS)
    if keep.sum() < MIN_SPOTS_SECTION: continue
    SP[s] = (lab[keep], xy[keep])
sec_has = pd.Series({c: np.mean([c in set(v[0]) for v in SP.values()]) for c in sorted({c for v in SP.values() for c in v[0]})})
KEEP = sorted(sec_has[sec_has >= 0.5].index)                # 85 号: 至少在一半切片中出现的类别
KEEP86 = sorted({"Cent_Can", "Dors_Edge", "Dors_Horn", "Dors_Med_White", "Lat_Edge", "Med_Grey", "Med_Lat_White",
                 "Vent_Edge", "Vent_Horn", "Vent_Lat_White", "Vent_Med_White"})
assert KEEP == KEEP86, f"保留类别与 85 / 86 号不同: {KEEP}"
mism = []
for s, (lab, xy) in SP.items():
    mk = np.isin(lab, KEEP); lab, xy = lab[mk], xy[mk]
    if len(lab) < MIN_SPOTS_SECTION: continue
    if len(lab) != n85.get(s, -1): mism.append((s, len(lab), n85.get(s)))
    for kk in (8, 15):
        rows.append(dict(dataset="Spinal cord" if kk == 8 else "Spinal cord (k=15)", section=s, unit=mouse_of[s],
                         gain=gS[s], gain_vs_strict=gS_strict[s], **metrics(lab, xy, kk)))
nsp = sum(r["dataset"] == "Spinal cord" for r in rows)
print(f"脊髓: {nsp} 个阵列样本, 共 {sum(r['n_spots'] for r in rows if r['dataset'] == 'Spinal cord'):,} 点 "
      f"(85 号模型: {sum(n85.values()):,} 点, {len(n85)} 个样本); 点数不符的样本 {len(mism)} 个")
if mism: sys.exit(f"点集与 85 号不一致, 前几个: {mism[:5]}")

D = pd.DataFrame(rows); D["gain_source"] = D.dataset.map(SRC)
D.to_csv(out_path("97_label_stats.csv"), index=False)
old86 = os.path.join(OUT, "86_label_informativeness.csv")
if os.path.exists(old86):
    O = pd.read_csv(old86, dtype={"section": str}).set_index(["dataset", "section"])
    J = D.set_index(["dataset", "section"]).join(O, rsuffix="_86", how="inner")
    print("\n与 86 号相比 (逐组织均值):")
    print(J.groupby(level=0)[["n_spots", "n_spots_86", "homophily", "homophily_86", "adjusted", "adjusted_86", "LI", "LI_86", "gain", "gain_86"]]
          .mean().round(4).to_string())


# ---------------- 统计 ----------------
def perm(x, y, n=NPERM):                                   # 75 / 86 号相同
    x = np.asarray(x, float); y = np.asarray(y, float); ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]
    r = spearmanr(x, y).correlation; rng = np.random.default_rng(0)
    null = np.array([spearmanr(x, rng.permutation(y)).correlation for _ in range(n)])
    return r, float((np.abs(null) >= abs(r) - 1e-12).mean()), len(x)
def boot_ci(x, n=10000, seed=0):                          # 按单位有放回抽样
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    m = np.random.default_rng(seed).choice(x, (n, len(x)), replace=True).mean(1)
    return np.percentile(m, [2.5, 97.5])

# Fig 5A 的单位: DLPFC / 全鼠按切片, 心脏 / 乳腺癌按患者, 脊髓 (k = 8) 按小鼠平均
D5 = D[D.dataset != "Spinal cord (k=15)"]
U = D5.groupby(["dataset", "unit"], as_index=False)[["gain", "homophily", "adjusted", "LI"]].mean()
TS = []
for ds in ["DLPFC", "Spinal cord", "Whole-body", "Breast", "Heart"]:
    u = U[U.dataset == ds]; sct = D[D.dataset == ds]
    if u.empty: continue
    lo, hi = boot_ci(u.gain.values)
    TS.append(dict(dataset=ds, n_units=len(u), gain_mean_units=u.gain.mean(), ci95_lo=lo, ci95_hi=hi, n_positive=int((u.gain > 0).sum()),
                   n_sections=len(sct), gain_mean_sections=sct.gain.mean(), homophily=sct.homophily.mean(),
                   adjusted=sct.adjusted.mean(), LI=sct.LI.mean(), n_classes=sct.n_classes.mean()))
TS = pd.DataFrame(TS); TS.to_csv(out_path("97_tissue_summary.csv"), index=False)

CR = []
def add(analysis, subset, col, x, y):
    r, p, n = perm(x, y); CR.append(dict(analysis=analysis, subset=subset, statistic=col, rho=r, p_perm=p, n=n))
A = D[D.dataset.isin(["DLPFC", "Heart", "Whole-body"])].copy()
c75 = os.path.join(OUT, "75_consistency_vs_gain.csv")
if os.path.exists(c75):
    cons = pd.read_csv(c75, dtype={"section": str}).set_index(["dataset", "section"])["consistency"]
    A["consistency75"] = [cons.get((d, s), np.nan) for d, s in zip(A.dataset, A.section)]
cols = ["homophily", "adjusted", "LI"] + (["consistency75"] if "consistency75" in A else [])
for col in cols:
    add("A: first three tissues (sections)", "all", col, A[col], A.gain)
    for ds in ["DLPFC", "Heart"]:
        a = A[A.dataset == ds]; add("A: first three tissues (sections)", f"within {ds}", col, a[col], a.gain)
    for ds in ["DLPFC", "Heart", "Whole-body"]:
        a = A[A.dataset != ds]; add("A: first three tissues (sections)", f"without {ds}", col, a[col], a.gain)
for col in ["homophily", "adjusted", "LI"]:
    add("B: five tissues (units)", "all", col, U[col], U.gain)
S_ = D[D.dataset == "Spinal cord"].groupby("unit").mean(numeric_only=True)
for col in ["homophily", "adjusted", "LI"]:
    for tgt in ["gain", "gain_vs_strict"]:
        r = spearmanr(S_[col], S_[tgt])
        CR.append(dict(analysis="C: within spinal cord (mice)", subset=f"vs {tgt}", statistic=col, rho=r.correlation,
                       p_perm=np.nan, p_asymptotic=r.pvalue, n=len(S_)))
CR = pd.DataFrame(CR); CR.to_csv(out_path("97_correlations.csv"), index=False)

pd.set_option("display.width", 220)
print("\n" + "=" * 100); print("97 号: 各组织空间增益 (真实训练图 − 完全随机训练图, 测试图均为真实图)"); print("=" * 100)
print(TS.round(4).to_string(index=False))
print("\n相关 (Spearman; 置换 p, 20,000 次)")
print(CR.round(4).to_string(index=False))
print(f"\n[已存] {OUT}/97_label_stats.csv / 97_tissue_summary.csv / 97_correlations.csv")
