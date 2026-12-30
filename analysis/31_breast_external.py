"""
78. 外部独立验证: Wu et al. 2021 乳腺癌 Visium (Zenodo 4739739, CC BY 4.0)
    6 位患者, 每人 1 张切片; 每个 spot 有病理医生基于 H&E 的注释 (不参考表达)。
统计单位为患者（n=6），双侧精确 Wilcoxon 检验最小可达 p = 0.03125。
标签来源为组织学注释。
逐患者比较同配性与空间增益。
另报告图对照与空间平滑结果。

数据准备: 把 Zenodo 上的 filtered_count_matrices.tar.gz / metadata.tar.gz / spatial.tar.gz 解压到同一目录,
          设 WU_DIR=该目录 (默认 /mnt/e/spatial_diff/dataset/wu2021_breast)。脚本会递归查找文件, 不要求固定的子目录名。
运行:     python 78_breast_external.py 2>&1 | tee 78_log.txt
可选环境变量:
  LABEL_MODE = raw (默认, 用注释原文) | primary (只取 '+' 前的第一个成分) | mapB (33 号脚本中预先设定的 Tumor/Immune/Stroma+Normal; 推荐)
  MIN_PATIENTS = 3 (一个类别至少在几位患者中出现 ≥ MIN_SPOTS 个点才保留), MIN_SPOTS = 30
  MORPH = 1 开启 UNI 形态分支 (需 timm + UNI2-h 权重, 见 uni_extract.py)。脚本会先检查图像分辨率:
          spatial 中的 tissue_hires_image 通常只有约 3–4 µm/px, 远低于 UNI 训练时的 ~0.5 µm/px;
          分辨率不足时只报告、不把它当作形态学结论 (可用 HIRES_IMG="样本ID:路径,..." 提供与 tissue_positions 同坐标系的全分辨率 H&E;
          FOV_UM = 视野物理尺寸, 默认 73, 请按 80_fov.csv 中 DLPFC 128 px 的实测 µm 设置)。
输出: 78_inspect.txt 78_breast_persample.csv 78_breast_summary.csv 78_breast_homophily.csv
"""
import os, sys, re, glob, json, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA

WU = os.environ.get("WU_DIR", "/mnt/e/spatial_diff/dataset/wu2021_breast")
OUT = C.OUT
IDS = ["1142243F", "1160920F", "CID4290", "CID4465", "CID44971", "CID4535"]
LABEL_MODE = os.environ.get("LABEL_MODE", "raw")
MIN_PAT = int(os.environ.get("MIN_PATIENTS", "3")); MIN_SPOTS = int(os.environ.get("MIN_SPOTS", "30"))
MORPH = os.environ.get("MORPH", "0") == "1"
SEEDS = [0, 1, 2]
DROP = re.compile(r"artefact|artifact|uncertain|exclude|^drop$|^nan$|^none$|^$", re.I)


def mapB(c):
    """作者在 33_label_harmonize_explore.py 中预先设定的方案 B (在看到 78 结果之前):
    Tumor / Immune / Stroma/Normal, 坏死、伪影、不确定 → Drop"""
    c = str(c).lower()
    if "cancer" in c or "dcis" in c or "carcinoma" in c: return "Tumor"
    if "lymphocyte" in c or "tls" in c: return "Immune"
    if "stroma" in c or "adipose" in c or "normal" in c or "duct" in c or "gland" in c: return "Stroma/Normal"
    return "Drop"
log_lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log_lines.append(s)


# ======================= 1. 发现文件 =======================
allf = [f for f in glob.glob(os.path.join(WU, "**", "*"), recursive=True) if os.path.isfile(f)]
P(f"WU_DIR={WU}: 共 {len(allf)} 个文件")
if not allf:
    sys.exit("未找到文件: 请解压 Zenodo 4739739 的 filtered_count_matrices / metadata / spatial 到 WU_DIR")
def files_of(sid): return [f for f in allf if sid in f]
samples = {}
for sid in IDS:
    fs = files_of(sid)
    meta = [f for f in fs if re.search(r"metadata.*\.csv$", os.path.basename(f), re.I)]
    pos = [f for f in fs if re.search(r"tissue_positions.*\.csv$", os.path.basename(f))]
    sfj = [f for f in fs if os.path.basename(f) == "scalefactors_json.json"]
    hires = [f for f in fs if re.search(r"tissue_hires_image\.png$", f)]
    h5 = [f for f in fs if f.endswith(".h5")]
    mtx = [f for f in fs if re.search(r"matrix\.mtx(\.gz)?$", f)]
    samples[sid] = dict(meta=meta, pos=pos, sf=sfj, hires=hires, h5=h5, mtx=mtx)
    P(f"  {sid}: metadata={len(meta)} positions={len(pos)} scalefactors={len(sfj)} hires={len(hires)} h5={len(h5)} mtx={len(mtx)}")


def norm_bc(b):
    b = str(b); m = re.search(r"([ACGT]{12,20}-\d+)", b)
    return m.group(1) if m else b


def _open_any(fp):
    """按文件内容判断是否 gzip (Zenodo 上部分 .gz 文件实际未压缩)。"""
    import gzip
    with open(fp, "rb") as fh: magic = fh.read(2)
    return gzip.open(fp, "rt") if magic == b"\x1f\x8b" else open(fp, "rt")


def load_counts(info):
    import scanpy as sc, anndata as adlib, scipy.io as sio
    if info["h5"]:
        ad = sc.read_10x_h5(info["h5"][0])
    elif info["mtx"]:
        d = os.path.dirname(info["mtx"][0])
        fs = os.listdir(d)
        f_bc = next(os.path.join(d, f) for f in fs if "barcode" in f.lower())
        f_ft = next(os.path.join(d, f) for f in fs if re.search(r"feature|gene", f, re.I))
        with _open_any(info["mtx"][0]) as fh: M = sio.mmread(fh).tocsr()
        with _open_any(f_bc) as fh: bcs = [l.strip().split("\t")[0] for l in fh if l.strip()]
        with _open_any(f_ft) as fh: ft = [l.rstrip("\n").split("\t") for l in fh if l.strip()]
        genes = [r[1] if len(r) > 1 else r[0] for r in ft]
        if M.shape == (len(genes), len(bcs)): M = M.T.tocsr()
        elif M.shape != (len(bcs), len(genes)):
            raise ValueError(f"矩阵形状 {M.shape} 与 barcodes {len(bcs)} / features {len(genes)} 不符")
        ad = adlib.AnnData(X=M.astype(np.float32))
        ad.obs_names = bcs; ad.var_names = genes
    else:
        raise FileNotFoundError("没有 .h5 或 matrix.mtx")
    ad.var_names_make_unique(); ad.obs_names = [norm_bc(b) for b in ad.obs_names]
    return ad


def load_positions(fp):
    df = pd.read_csv(fp, header=None)
    if not str(df.iloc[0, 1]).strip().lstrip("-").isdigit():      # 有表头 (spaceranger ≥2.0)
        df = pd.read_csv(fp)
    df = df.iloc[:, :6]; df.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]
    df["barcode"] = df["barcode"].map(norm_bc); return df.set_index("barcode")


# ======================= 2. 读取 + 标签检查 =======================
DATA = {}; label_col = None
for sid, info in samples.items():
    if not (info["meta"] and info["pos"] and (info["h5"] or info["mtx"])):
        P(f"  !! {sid} 文件不全, 跳过"); continue
    md = pd.read_csv(info["meta"][0])
    bcre = re.compile(r"[ACGT]{12,20}-\d+")
    bc_col = next((c for c in md.columns if md[c].astype(str).str.contains(bcre).mean() > 0.9), None)
    md.index = [norm_bc(b) for b in (md[bc_col] if bc_col else md.index)]
    cands = [c for c in md.columns if re.search(r"classif|annot|patholog|histo", c, re.I)]
    if label_col is None:
        P(f"\n  元数据列 ({sid}): {list(md.columns)}"); P(f"  候选注释列: {cands}")
        if not cands: sys.exit("No pathology annotation column found. Check the metadata columns listed above.")
        label_col = cands[0]; P(f"  使用注释列: {label_col}")
    lab = md[label_col].astype(str).str.strip()
    if LABEL_MODE == "primary": lab = lab.str.split("+").str[0].str.strip()
    elif LABEL_MODE == "mapB": lab = lab.map(mapB)
    lab = lab.str.replace(r"\s+", " ", regex=True)
    ad = load_counts(info); pos = load_positions(info["pos"][0])
    common = [b for b in ad.obs_names if b in md.index and b in pos.index]
    ad = ad[common].copy(); lab = lab.loc[common].values; pos = pos.loc[common]
    keep = np.array([not DROP.search(x) for x in lab]) & (pos["in_tissue"].values == 1)
    ad = ad[keep].copy(); lab = lab[keep]; pos = pos[keep]
    sf = json.load(open(info["sf"][0])) if info["sf"] else {}
    DATA[sid] = dict(ad=ad, y=lab.astype(object), coo=pos[["pxl_row", "pxl_col"]].values.astype(float), sf=sf,
                     hires=info["hires"][0] if info["hires"] else None)
    P(f"  {sid}: {ad.n_obs} spots, {ad.n_vars} genes, {len(set(lab))} 类")

tab = pd.crosstab(pd.Series(np.concatenate([d["y"] for d in DATA.values()]), name="label"),
                  pd.Series(np.concatenate([[s] * len(d["y"]) for s, d in DATA.items()]), name="patient"))
P("\n  标签 × 患者 计数:"); P(tab.to_string())
present = (tab >= MIN_SPOTS).sum(1)
KEEP = sorted(present[present >= MIN_PAT].index)
P(f"\n  保留类别 (在 ≥{MIN_PAT} 位患者中各 ≥{MIN_SPOTS} 点): {KEEP}")
if len(KEEP) < 3: sys.exit("保留类别少于 3 个: 试试 LABEL_MODE=primary 或降低 MIN_PATIENTS")
for s, d in DATA.items():
    mk = np.isin(d["y"], KEEP)
    d["ad"] = d["ad"][mk].copy(); d["y"] = d["y"][mk]; d["coo"] = d["coo"][mk]
    sfp = d["sf"]; dia = sfp.get("spot_diameter_fullres", np.nan); hs = sfp.get("tissue_hires_scalef", np.nan)
    d["um_per_px_full"] = 55.0 / dia if dia else np.nan
    d["um_per_px_hires"] = 55.0 / (dia * hs) if dia and hs else np.nan
P("\n  图像分辨率: " + "; ".join(f"{s} 全分辨率 {d['um_per_px_full']:.2f} µm/px, hires {d['um_per_px_hires']:.2f} µm/px" for s, d in DATA.items()))
open(os.path.join(OUT, f"78_inspect_{LABEL_MODE}.txt"), "w").write("\n".join(log_lines))

# ======================= 3. 表达预处理 =======================
import scanpy as sc
genes = sorted(set.intersection(*[set(d["ad"].var_names) for d in DATA.values()]))
for s, d in DATA.items():
    ad = d["ad"][:, genes].copy(); sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
    d["expr"] = ad.X.tocsr().astype(np.float32) if sp.issparse(ad.X) else sp.csr_matrix(ad.X.astype(np.float32))
    d["pur_all"] = C.purity(d["coo"], d["y"])
P(f"\n  共同基因 {len(genes)}; 患者 {list(DATA)}")

# ======================= 4. 可选: UNI 特征 =======================
UNI = {}
if MORPH:
    import uni_extract as UX
    hi_map = dict(x.split(":", 1) for x in os.environ.get("HIRES_IMG", "").split(",") if ":" in x)
    model, tf, dev = UX.load_uni()
    for s, d in DATA.items():
        fp = os.path.join(OUT, f"78_uni_{s}.npy")
        if os.path.exists(fp): UNI[s] = np.load(fp); continue
        if s in hi_map:          # 全分辨率 H&E: 与 tissue_positions 的 pxl 坐标同一坐标系
            img = UX.open_image(hi_map[s]); rows_, cols_ = d["coo"][:, 0], d["coo"][:, 1]; um = d["um_per_px_full"]
        elif d["hires"]:
            img = UX.open_image(d["hires"]); hs = d["sf"]["tissue_hires_scalef"]
            rows_, cols_ = d["coo"][:, 0] * hs, d["coo"][:, 1] * hs; um = d["um_per_px_hires"]
        else:
            P(f"  {s}: 无图像, 跳过形态"); continue
        patch = max(8, int(round(float(os.environ.get("FOV_UM", "73")) / um)))   # 与 DLPFC 相同的物理视野; 以 80_fov.csv 的实测值设置 FOV_UM
        P(f"  {s}: UNI 提取, {um:.2f} µm/px, 视野 {patch} px" + ("  ⚠ 分辨率远低于 UNI 训练分辨率, 形态结果仅供参考" if um > 1.5 else ""))
        UNI[s], _ = UX.extract(img, rows_, cols_, patch, model, tf, dev); np.save(fp, UNI[s])
    MORPH = len(UNI) == len(DATA)

# ======================= 5. leave-one-patient-out =======================
def fold(held):
    trs = [s for s in DATA if s != held]
    Xtr = sp.vstack([DATA[s]["expr"] for s in trs]).tocsr(); hv = C.hvg_idx(Xtr)
    Etr = Xtr[:, hv].toarray(); scl = StandardScaler().fit(Etr); pca = PCA(100, random_state=C.SEED).fit(scl.transform(Etr))
    Pj = lambda X: pca.transform(scl.transform(X)).astype(np.float32)
    ytr_raw = np.concatenate([DATA[s]["y"] for s in trs]); le = LabelEncoder().fit(ytr_raw)
    f = dict(held=held, trs=trs, Etr=Pj(Etr), ytr=le.transform(ytr_raw), nc=len(le.classes_), classes=le.classes_,
             trs_coo=[DATA[s]["coo"] for s in trs])
    d = DATA[held]; ke = np.isin(d["y"], le.classes_)
    y = le.transform(d["y"][ke]); coo = d["coo"][ke]
    f["te"] = dict(section=held, X=Pj(d["expr"][:, hv].toarray()[ke]), y=y, coo=coo, pur=C.purity(coo, y))
    if MORPH:
        Utr = np.vstack([UNI[s] for s in trs]); us = StandardScaler().fit(Utr); up = PCA(100, random_state=C.SEED).fit(us.transform(Utr))
        PU = lambda X: up.transform(us.transform(X)).astype(np.float32)
        f["Utr"] = PU(Utr); f["te"]["U"] = PU(UNI[held][ke])
    return f


rows = []
def rec(f, model, seed, P_):
    b = f["te"]
    for variant, PP in [("raw", P_), ("+smooth", C.spatial_smooth(P_, b["coo"]))]:
        rows.append(dict(patient=f["held"], model=model, variant=variant, seed=seed,
                         **C.eval_section(b["y"], PP.argmax(1), b["pur"], bins=True)))


for held in DATA:
    f = fold(held); b = f["te"]
    clf = LogisticRegression(max_iter=3000).fit(f["Etr"], f["ytr"])
    Pl = np.zeros((len(b["y"]), f["nc"])); Pl[:, clf.classes_] = clf.predict_proba(b["X"]); rec(f, "expr-logistic", -1, Pl)
    if MORPH:
        clf = LogisticRegression(max_iter=3000).fit(f["Utr"], f["ytr"])
        Pu = np.zeros((len(b["y"]), f["nc"])); Pu[:, clf.classes_] = clf.predict_proba(b["U"]); rec(f, "uni-logistic", -1, Pu)
    for sd in SEEDS:
        for g in ["real", "outdeg", "strict", "rand"]:
            m = C.train_sage(f["Etr"], f["trs_coo"], f["ytr"], f["nc"], sd, g)
            rec(f, f"expr-SAGE[{g}]", sd, C.sage_proba(m, b["X"], b["coo"]))
            if g == "real":
                rec(f, "expr-SAGE[real|test none]", sd, C.sage_proba(m, b["X"], b["coo"], test_graph="none"))
                Pe = C.sage_proba(m, b["X"], b["coo"])
        m = C.train_sage(f["Etr"], f["trs_coo"], f["ytr"], f["nc"], sd, arch="mlp")
        import torch
        with torch.no_grad():
            Pm = torch.softmax(m(torch.tensor(b["X"]).to(C.device())), 1).cpu().numpy()
        rec(f, "expr-MLP", sd, Pm)
        if MORPH:
            m = C.train_sage(f["Utr"], f["trs_coo"], f["ytr"], f["nc"], sd); Pu_s = C.sage_proba(m, b["U"], b["coo"]); rec(f, "uni-SAGE", sd, Pu_s)
            m = C.train_sage(np.hstack([f["Etr"], f["Utr"]]), f["trs_coo"], f["ytr"], f["nc"], sd)
            rec(f, "expr+uni-SAGE", sd, C.sage_proba(m, np.hstack([b["X"], b["U"]]), b["coo"]))
            rec(f, "late-fusion", sd, 0.5 * Pe + 0.5 * Pu_s)
    C.log(f"  留 {held} 完成 (测试 {len(b['y'])} spots, {f['nc']} 类)")

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, f"78_breast_persample_{LABEL_MODE}.csv"), index=False)
S = R.groupby(["model", "variant", "patient"], as_index=False)[["bAcc", "acc", "acc_boundary", "acc_core"]].mean()
tab = lambda m, v="raw": S[(S.model == m) & (S.variant == v)].set_index("patient").sort_index()

P("\n" + "=" * 100); P("外部验证 (乳腺癌, 6 位患者, 病理注释; 统计单位 = 患者)"); P("=" * 100)
for m in S.model.unique():
    for v in ["raw", "+smooth"]:
        T = tab(m, v)
        P(f"  {m:28s} {v:8s} bAcc={T.bAcc.mean():.3f}±{T.bAcc.std():.3f}  边界<.5={T.acc_boundary.mean():.3f}  核心={T.acc_core.mean():.3f}  "
          f"逐患者: {' '.join(f'{x:.2f}' for x in T.bAcc.values)}")
COMPS = [("真图 − 无图 logistic", ("expr-SAGE[real]", "raw"), ("expr-logistic", "raw")),
         ("真图 − 同骨架 MLP", ("expr-SAGE[real]", "raw"), ("expr-MLP", "raw")),
         ("真图 − 严格保度", ("expr-SAGE[real]", "raw"), ("expr-SAGE[strict]", "raw")),
         ("真图 − 固定出度", ("expr-SAGE[real]", "raw"), ("expr-SAGE[outdeg]", "raw")),
         ("真图 − 全随机", ("expr-SAGE[real]", "raw"), ("expr-SAGE[rand]", "raw")),
         ("严格保度 − 全随机", ("expr-SAGE[strict]", "raw"), ("expr-SAGE[rand]", "raw")),
         ("推理时去掉邻居 (real|none − real)", ("expr-SAGE[real|test none]", "raw"), ("expr-SAGE[real]", "raw")),
         ("logistic 加空间平滑", ("expr-logistic", "+smooth"), ("expr-logistic", "raw")),
         ("SAGE 加空间平滑", ("expr-SAGE[real]", "+smooth"), ("expr-SAGE[real]", "raw"))]
if MORPH:
    COMPS += [("UNI 单模态 SAGE − expr-SAGE", ("uni-SAGE", "raw"), ("expr-SAGE[real]", "raw")),
              ("拼接 expr+UNI − expr-SAGE", ("expr+uni-SAGE", "raw"), ("expr-SAGE[real]", "raw")),
              ("后期融合 − expr-SAGE", ("late-fusion", "raw"), ("expr-SAGE[real]", "raw")),
              ("UNI-logistic − expr-logistic", ("uni-logistic", "raw"), ("expr-logistic", "raw"))]
summ = []
P("\n  配对比较 (n=6 位患者; 精确 Wilcoxon 双侧最小 p = 0.031):")
for name, A_, B_ in COMPS:
    a, b_ = tab(*A_), tab(*B_)
    if not len(a) or not len(b_): continue
    d = (a.bAcc - b_.bAcc.loc[a.index]).values; s = C.paired_summary(d)
    s.update(comparison=name); summ.append(s)
    P(f"    {name:32s} Δ={s['mean_diff']:+.3f}  95%CI[{s['ci95_lo']:+.3f},{s['ci95_hi']:+.3f}]  正向 {s['n_positive']}/{s['n']}  "
      f"Wilcoxon p={s['p_wilcoxon']:.3f}  符号翻转 p={s['p_signflip']:.3f}")
pd.DataFrame(summ).to_csv(os.path.join(OUT, f"78_breast_summary_{LABEL_MODE}.csv"), index=False)

# 同配性 (原始与校正) vs 增益
hrows = []
for s, d in DATA.items():
    h = float(d["pur_all"].mean()); p = pd.Series(d["y"]).value_counts(normalize=True).values; hr = float((p ** 2).sum())
    g = tab("expr-SAGE[real]").bAcc.get(s, np.nan) - tab("expr-SAGE[rand]").bAcc.get(s, np.nan)
    hrows.append(dict(patient=s, homophily=h, adjusted=(h - hr) / (1 - hr), n_classes=len(p), gain_real_minus_rand=g))
H = pd.DataFrame(hrows); H.to_csv(os.path.join(OUT, f"78_breast_homophily_{LABEL_MODE}.csv"), index=False)
from scipy.stats import spearmanr
P("\n  同配性 vs 空间增益 (6 位患者, 组织内):"); P(H.round(3).to_string(index=False))
P(f"    Spearman(原始, 增益) = {spearmanr(H.homophily, H.gain_real_minus_rand).correlation:+.2f}; "
  f"Spearman(校正, 增益) = {spearmanr(H.adjusted, H.gain_real_minus_rand).correlation:+.2f}  (n=6, 仅作描述)")
open(os.path.join(OUT, f"78_inspect_{LABEL_MODE}.txt"), "w").write("\n".join(log_lines))
P(f"\n[已存] 78_breast_*_{LABEL_MODE}.csv / 78_inspect_{LABEL_MODE}.txt")
