"""
86. 标签信息量 (label informativeness, LI; Platonov et al. 2023, NeurIPS 36) vs 同配性 —— 不训练, 几分钟
动机: 85 (小鼠脊髓) 的校正同配性只有约 0.30, 与心脏 (0.21) 接近, 却有很大的空间增益 (真图 − 严格保度 +0.17);
      乳腺癌同配性很高 (校正 0.45–0.84) 增益却小。说明 "同标签邻居比例" 不是空间增益的好指标。
      GNN 并不要求邻居同标签, 只要求邻居的组成对中心点标签有信息量 (例如 "紧挨腹角的白质 = 腹侧白质")。
      LI 衡量的正是这一点: 一条边一端的标签能告诉我们多少另一端的标签 (互信息 / 熵), 异配但有规律的结构 LI 也会高。
做法: 对所有数据集逐切片计算 原始同配性 h、校正同配性、LI (同一 kNN 图: Visium/全身 k = 15, 脊髓 k = 8, 另报脊髓 k = 15),
      与各自的空间增益 (真图 − 随机图, 与 75 相同定义) 对比:
        A. 原 23 张切片 (DLPFC 12 + 心脏 7 + 全身 4): LI 与校正同配性哪个与增益相关更强 (置换 Spearman)
        B. 五个组织的均值对照 (DLPFC / 全身 / 心脏 / 乳腺癌 / 脊髓): 描述性
        C. 脊髓组织内 (逐小鼠, n = 67): LI 能否预测组织内增益
LI 定义 (边层面, Platonov 2023 式 LI_edge): 对无向边两端标签的联合分布 p(c1,c2) 与度加权边缘分布 p̄(c),
      LI = 2 − Σ p(c1,c2) log p(c1,c2) / Σ p̄(c) log p̄(c)  (= 互信息 / 熵; 0 = 邻居标签无信息, 1 = 完全决定)
需要: 75_consistency_vs_gain.csv, 78_breast_homophily_mapB.csv, 85_sc_persection_full_all_k8.csv (均在 outputs);
      原始数据路径与 75/78/85 相同 (WU_DIR / ALS_DIR 环境变量同 78/85)。缺哪个数据集就跳过哪个。
输出: 86_label_informativeness.csv (逐切片)  86_li_tissue_summary.csv
"""
import os, sys, re, glob, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

OUT = C.OUT; PRED = os.path.join(OUT, "preds")
KD = "/mnt/e/spatial_diff/dataset/kuppe_heart"
H5AD_WB = "/mnt/e/whole_body/data/GSE248904_All_Samples.h5ad"
WU = os.environ.get("WU_DIR", "/mnt/e/spatial_diff/dataset/wu2021_breast")
ALS = os.environ.get("ALS_DIR", "/mnt/e/spatial_diff/dataset/als_st_mouse")


def knn_edges(coo, k):
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(coo))).fit(coo)
    _, idx = nn.kneighbors(coo); idx = idx[:, 1:]
    return np.repeat(np.arange(len(coo)), idx.shape[1]), idx.reshape(-1), idx


def metrics(y, coo, k):
    y = np.asarray(y).astype(str)
    a, b, idx = knn_edges(coo, k)
    h = float((y[idx] == y[:, None]).mean())
    p = pd.Series(y).value_counts(normalize=True).values; hr = float((p ** 2).sum())
    # LI: 无向边 (两个方向都计入) 的标签联合分布
    cls, yi = np.unique(y, return_inverse=True); nc = len(cls)
    J = np.zeros((nc, nc)); np.add.at(J, (yi[a], yi[b]), 1); np.add.at(J, (yi[b], yi[a]), 1)
    J /= J.sum(); pb = J.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        num = np.nansum(np.where(J > 0, J * np.log(J), 0)); den = np.nansum(np.where(pb > 0, pb * np.log(pb), 0))
    li = float(2 - num / den) if den != 0 else np.nan
    return dict(homophily=h, adjusted=(h - hr) / (1 - hr), LI=li, n_classes=nc, n_spots=len(y), k=k)


rows = []
G75 = pd.read_csv(os.path.join(OUT, "75_consistency_vs_gain.csv"), dtype={"section": str})
gain75 = {(r.dataset, r.section): r.gain for r in G75.itertuples()}

# ---------------- DLPFC ----------------
for s in C.ALL:
    fp = os.path.join(C.FEAT, f"{s}_meta.csv")
    if not os.path.exists(fp): continue
    df = pd.read_csv(fp); df = df[pd.notna(df["layer_guess_reordered"])]
    rows.append(dict(dataset="DLPFC", section=s, unit=C.SEC2SUBJ.get(s, s) if hasattr(C, "SEC2SUBJ") else s,
                     gain=gain75.get(("DLPFC", s), np.nan),
                     **metrics(df["layer_guess_reordered"].values, df[["pxl_row", "pxl_col"]].values.astype(float), 15)))
print(f"DLPFC: {sum(r['dataset'] == 'DLPFC' for r in rows)} 张")

# ---------------- 心脏 ----------------
if os.path.isdir(KD):
    import scanpy as sc
    for f_ in sorted(glob.glob(f"{KD}/*.h5ad")):
        name = os.path.basename(f_).replace(".h5ad", "")
        ad = sc.read_h5ad(f_); coo = np.asarray(ad.obsm["X_spatial"] if "X_spatial" in ad.obsm else ad.obsm["spatial"], float)
        rows.append(dict(dataset="Heart", section=name, unit=name, gain=gain75.get(("Heart", name), np.nan),
                         **metrics(ad.obs["cell_type_original"].astype(str).values, coo, 15)))
print(f"心脏: {sum(r['dataset'] == 'Heart' for r in rows)} 张")

# ---------------- 全身图谱 (与 12 号实验相同的评测节点与坐标) ----------------
if os.path.exists(H5AD_WB):
    import anndata as adlib
    obs = adlib.read_h5ad(H5AD_WB, backed="r").obs
    coords = np.column_stack([obs["x_scaled_image"].values, obs["y_scaled_image"].values]).astype(float)
    for s in ["CTRL_1", "CTRL_2", "LPS_1", "LPS_2"]:
        fp = os.path.join(PRED, f"meta_Subregion_{s}.npz")
        if not os.path.exists(fp): continue
        z = np.load(fp, allow_pickle=True)
        rows.append(dict(dataset="Whole-body", section=s, unit=s, gain=gain75.get(("Whole-body", s), np.nan),
                         **metrics(z["yev"], coords[z["ev_nodes"]], 15)))
print(f"全身: {sum(r['dataset'] == 'Whole-body' for r in rows)} 张")

# ---------------- 乳腺癌 (78, mapB 标签) ----------------
def mapB(c):
    c = str(c).lower()
    if "cancer" in c or "dcis" in c or "carcinoma" in c: return "Tumor"
    if "lymphocyte" in c or "tls" in c: return "Immune"
    if "stroma" in c or "adipose" in c or "normal" in c or "duct" in c or "gland" in c: return "Stroma/Normal"
    return "Drop"
def norm_bc(b):
    m = re.search(r"([ACGT]{12,20}-\d+)", str(b)); return m.group(1) if m else str(b)
fb = os.path.join(OUT, "78_breast_homophily_mapB.csv")
if os.path.isdir(WU) and os.path.exists(fb):
    gB = pd.read_csv(fb, dtype={"patient": str}).set_index("patient")["gain_real_minus_rand"].to_dict()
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
print(f"乳腺癌: {sum(r['dataset'] == 'Breast' for r in rows)} 张")

# ---------------- 小鼠脊髓 (85, full 标签) ----------------
fs85 = os.path.join(OUT, "85_sc_persection_full_all_k8.csv")
if os.path.isdir(ALS) and os.path.exists(fs85):
    R85 = pd.read_csv(fs85, dtype={"mouse": str}); R85 = R85[R85.variant == "raw"]
    g = R85.groupby(["section", "model"]).bAcc.mean().unstack()
    gS = (g["expr-SAGE[real]"] - g["expr-SAGE[rand]"]).to_dict()
    gS_strict = (g["expr-SAGE[real]"] - g["expr-SAGE[strict]"]).to_dict()
    mouse_of = R85.drop_duplicates("section").set_index("section")["mouse"].to_dict()
    allf = [f for f in glob.glob(os.path.join(ALS, "**", "*"), recursive=True) if os.path.isfile(f) and "__MACOSX" not in f]
    cnt = {re.sub(r"_stdata_aligned_counts_IDs\.txt$", "", os.path.basename(f)): f for f in allf if f.endswith("_stdata_aligned_counts_IDs.txt")}
    ann = {re.sub(r"\.tsv\.annotations\.tsv$", "", os.path.basename(f)): f for f in allf if f.endswith(".annotations.tsv")}
    KEEP = {"Cent_Can", "Dors_Edge", "Dors_Horn", "Dors_Med_White", "Lat_Edge", "Med_Grey", "Med_Lat_White",
            "Vent_Edge", "Vent_Horn", "Vent_Lat_White", "Vent_Med_White"}      # 与 85 主分析保留的 11 类一致
    for s in gS:
        arr = re.sub(r"_\d+$", "", s)
        if s not in cnt or arr not in ann: continue
        with open(cnt[s]) as fh: hdr = fh.readline().rstrip("\n").split("\t")
        xy = np.array([[float(v) for v in c.split("_")[:2]] for c in hdr if "_" in c])
        a = pd.read_csv(ann[arr], sep="\t"); labcols = [c for c in a.columns if c not in ("Slide", "Array", "xPos", "yPos")]
        M = a[labcols].values; alab = np.where(M.sum(1) == 1, np.array(labcols, dtype=object)[M.argmax(1)], "Undefined")
        d, i = NearestNeighbors(n_neighbors=1).fit(a[["xPos", "yPos"]].values).kneighbors(xy)
        lab = np.where(d[:, 0] < 0.1, alab[i[:, 0]], "Undefined"); keep = np.isin(lab, list(KEEP))
        if keep.sum() < 30: continue
        for kk in (8, 15):
            rows.append(dict(dataset="Spinal cord" if kk == 8 else "Spinal cord (k=15)", section=s, unit=mouse_of[s],
                             gain=gS[s], gain_vs_strict=gS_strict[s], **metrics(lab[keep], xy[keep], kk)))
print(f"脊髓: {sum(r['dataset'] == 'Spinal cord' for r in rows)} 张")

D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "86_label_informativeness.csv"), index=False)


def perm(x, y, n=20000):
    x = np.asarray(x, float); y = np.asarray(y, float); ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]
    r = spearmanr(x, y).correlation; rng = np.random.default_rng(0)
    null = np.array([spearmanr(x, rng.permutation(y)).correlation for _ in range(n)])
    return r, float((np.abs(null) >= abs(r) - 1e-12).mean()), len(x)


pd.set_option("display.width", 200)
print("\n" + "=" * 100); print("B. 五个组织的均值 (增益 = 真图 − 随机图; 脊髓 k = 8 为主, k = 15 供比较)"); print("=" * 100)
T = D.groupby("dataset").agg(n=("section", "size"), homophily=("homophily", "mean"), adjusted=("adjusted", "mean"),
                             LI=("LI", "mean"), n_classes=("n_classes", "mean"), gain=("gain", "mean"))
order = [x for x in ["DLPFC", "Whole-body", "Spinal cord", "Spinal cord (k=15)", "Breast", "Heart"] if x in T.index]
T = T.loc[order]; print(T.round(3).to_string()); T.to_csv(os.path.join(OUT, "86_li_tissue_summary.csv"))

print("\n" + "=" * 100); print("A. 原 23 张切片 (DLPFC + 心脏 + 全身): 哪个指标与增益相关更强"); print("=" * 100)
A = D[D.dataset.isin(["DLPFC", "Heart", "Whole-body"])]
for col in ["homophily", "adjusted", "LI"]:
    r, p, n = perm(A[col], A.gain); print(f"  {col:10s} ρ = {r:+.2f} (置换 p = {p:.4f}, n = {n})")
A2 = D[D.dataset.isin(["DLPFC", "Heart", "Whole-body", "Breast", "Spinal cord"])]
A2 = pd.concat([A2[A2.dataset != "Spinal cord"],
                A2[A2.dataset == "Spinal cord"].groupby("unit", as_index=False).mean(numeric_only=True).assign(dataset="Spinal cord")])
print("\n  加入乳腺癌 (6 位患者) 与脊髓 (按小鼠平均, 67 只) 后:")
for col in ["homophily", "adjusted", "LI"]:
    r, p, n = perm(A2[col], A2.gain); print(f"  {col:10s} ρ = {r:+.2f} (置换 p = {p:.4f}, n = {n})")
print("  (各组织内的单位数差异很大, 脊髓 67 个点会主导合并相关; 以 B 的组织均值和 A 的原 23 张为主)")

print("\n" + "=" * 100); print("C. 组织内: 脊髓逐小鼠 (n = 67)"); print("=" * 100)
S = D[D.dataset == "Spinal cord"].groupby("unit").mean(numeric_only=True)
if len(S):
    for col in ["homophily", "adjusted", "LI"]:
        r1 = spearmanr(S[col], S.gain); r2 = spearmanr(S[col], S.gain_vs_strict)
        print(f"  {col:10s} vs 真图−随机 ρ = {r1.correlation:+.2f} (p = {r1.pvalue:.2g});  vs 真图−严格保度 ρ = {r2.correlation:+.2f} (p = {r2.pvalue:.2g})")
print("\n读法: 若 LI 把脊髓排在心脏之上 (而校正同配性做不到), 并且在原 23 张切片上与增益的相关不弱于校正同配性,")
print("      则应以邻居标签的信息量而非同标签比例描述该性质: 有规律的异配结构同样能被图模型利用。")
print("[已存] 86_label_informativeness.csv / 86_li_tissue_summary.csv")
