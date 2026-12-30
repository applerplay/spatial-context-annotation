# -*- coding: utf-8 -*-
"""五个未见探针结果的队列: 读取与类别规则 (协议 16)。
每个 load_* 返回 (切片列表, k)。切片 = dict(X=log1p 归一化表达 csr, xy, y, unit=个体, name)
半盲: heart / breast / wholebody —— 点、标签、归一化与归档的图对照脚本 (96 / 78 mapB / 95) 相同。
全盲: her2 / crc —— 见 blind_loaders.py (看过文件格式之后写, 只处理读取); 类别规则 class_rule 在本文件中先写死。"""
import os, re, glob, gzip, numpy as np, pandas as pd, scipy.sparse as sp

SD = os.environ.get("SD_DIR", "/mnt/e/spatial_diff/dataset")
WB = os.environ.get("WB_DIR", "/mnt/e/whole_body")

# ---------------- 全盲队列的类别规则 (看到任何标签之前写死) ----------------
NOT_TISSUE = re.compile(r"undetermined|undefined|uncertain|unknown|unclassified|unlabel|not annotated|exclude|artefact|artifact|out of focus|background|^fold|^nan$|^na$|^none$|^blank$|^$", re.I)
MIN_COUNTS, MIN_SPOTS, MIN_PATIENTS = 100, 10, 3
MIN_CLASSES, MIN_UNITS, UNIT_CLASSES, UNIT_SPOTS = 3, 5, 2, 50


def class_rule(secs, log=print):
    """1) 去掉"不是组织类型"的标签; 2) 其余沿用原始标签, 不合并 (只统一空格与大小写);
    3) 保留在 >=3 位患者中各有 >=10 点的类别; 4) 保留类别 <2 或点数 <50 的患者不参与;
    5) 剩余 <3 类或 <5 位患者, 判为"该队列无法评价" (按未判对计, 不换队列)。点的总计数须 >=100。"""
    for s in secs:
        y = np.array([re.sub(r"\s+", " ", str(v)).strip().lower() for v in s["y"]], dtype=object)
        ok = np.array([not NOT_TISSUE.search(v) for v in y]) & (np.asarray(s["tot"]) >= MIN_COUNTS); _cut(s, ok, y)
    tab = pd.crosstab(np.concatenate([s["y"] for s in secs]), np.concatenate([[s["unit"]] * len(s["y"]) for s in secs]))
    keep = sorted(tab.index[(tab >= MIN_SPOTS).sum(1) >= MIN_PATIENTS]); log("标签 x 患者 (去掉非组织标签与低计数点之后):\n" + tab.to_string()); log(f"保留类别: {keep}")
    for s in secs: _cut(s, np.isin(s["y"], keep), s["y"])
    un = {}
    for s in secs: un.setdefault(s["unit"], []).append(s["y"])
    good = [u for u, v in un.items() if len(np.unique(np.concatenate(v))) >= UNIT_CLASSES and sum(map(len, v)) >= UNIT_SPOTS]
    log(f"保留患者: {sorted(good)}; 去掉: {sorted(set(un) - set(good))}")
    secs = [s for s in secs if s["unit"] in good and len(s["y"]) > 1]; usable = len(keep) >= MIN_CLASSES and len(good) >= MIN_UNITS
    log(f"可评价: {usable}"); return secs, keep, usable


def _cut(s, ok, y):
    s["X"] = s["X"][ok]; s["xy"] = s["xy"][ok]; s["y"] = np.asarray(y)[ok]; s["tot"] = np.asarray(s["tot"])[ok]


# ---------------- 公共 ----------------
def lognorm(M):
    M = sp.csr_matrix(M).astype(np.float32); t = np.asarray(M.sum(1)).ravel(); t[t == 0] = 1
    M = (sp.diags((1e4 / t).astype(np.float32)) @ M).tocsr().astype(np.float32); M.data = np.log1p(M.data); return M


def common_genes(raw):
    """raw: [(csr, 基因名列表)], 重名基因取第一个; 返回共同基因子集矩阵"""
    first = [pd.Series(range(len(g)), index=g).groupby(level=0).first() for _, g in raw]; c = sorted(set.intersection(*[set(f.index) for f in first]))
    return [M.tocsc()[:, f.loc[c].values].tocsr() for (M, _), f in zip(raw, first)], c


def _text(fp):
    with open(fp, "rb") as fh: z = fh.read(2) == b"\x1f\x8b"
    return gzip.open(fp, "rt") if z else open(fp, "rt")


def load_heart():
    import anndata as ad
    A = []
    for f in sorted(glob.glob(f"{SD}/kuppe_heart/*.h5ad")):
        a = ad.read_h5ad(f); xy = np.asarray(a.obsm["X_spatial"] if "X_spatial" in a.obsm else a.obsm["spatial"], float)
        A.append((a, xy, "P" + re.findall(r"P(\d+)", os.path.basename(f)[:-5])[-1], os.path.basename(f)[:-5]))
    c = sorted(set.intersection(*[set(a.var_names) for a, *_ in A]))          # .X 已是 1e4 + log1p (99 号核对)
    return [dict(X=sp.csr_matrix(a[:, c].X).astype(np.float32), xy=xy, y=a.obs["cell_type_original"].astype(str).values, unit=p, name=n) for a, xy, p, n in A], 15


def _mapB(c):                                                                 # 78 号 mapB 原样
    c = str(c).lower()
    if "cancer" in c or "dcis" in c or "carcinoma" in c: return "Tumor"
    if "lymphocyte" in c or "tls" in c: return "Immune"
    if "stroma" in c or "adipose" in c or "normal" in c or "duct" in c or "gland" in c: return "Stroma/Normal"
    return "Drop"


def load_breast():
    import scipy.io as sio
    R, I = [], []
    for s in ["1142243F", "1160920F", "CID4290", "CID4465", "CID44971", "CID4535"]:
        d = f"{SD}/wu2021_breast/filtered_count_matrices/{s}_filtered_count_matrix"
        with _text(f"{d}/matrix.mtx.gz") as fh: M = sio.mmread(fh).tocsr()
        with _text(f"{d}/barcodes.tsv.gz") as fh: bc = [l.strip().split("\t")[0] for l in fh if l.strip()]
        with _text(f"{d}/features.tsv.gz") as fh: ft = [l.rstrip("\n").split("\t") for l in fh if l.strip()]
        g = [r[1] if len(r) > 1 else r[0] for r in ft]; M = M.T.tocsr() if M.shape == (len(g), len(bc)) else M; assert M.shape == (len(bc), len(g))
        md = pd.read_csv(f"{SD}/wu2021_breast/metadata/{s}_metadata.csv", index_col=0)
        ps = pd.read_csv(f"{SD}/wu2021_breast/spatial/{s}_spatial/tissue_positions_list.csv", header=None, index_col=0)
        ix = [i for i, b in enumerate(bc) if b in md.index and b in ps.index]; b = [bc[i] for i in ix]
        y = md.loc[b, "Classification"].map(_mapB).values; ok = (y != "Drop") & (ps.loc[b, 1].values == 1)
        R.append((M[ix][ok], g)); I.append((s, ps.loc[b, [4, 5]].values.astype(float)[ok], y[ok]))
    tab = pd.crosstab(np.concatenate([y for *_, y in I]), np.concatenate([[s] * len(y) for s, _, y in I])); keep = tab.index[(tab >= 30).sum(1) >= 3]
    Xs, _ = common_genes(R); out = []
    for X, (s, xy, y) in zip(Xs, I):
        ok = np.isin(y, keep); out.append(dict(X=lognorm(X[ok]), xy=xy[ok], y=y[ok].astype(str), unit=s, name=s))
    return out, 15


def load_wholebody():
    """每片取归档分析 (12 / 95 号) 的评估点 (至多 60,000 个) 作为该片的全部点, 训练与评分共用。"""
    import anndata as ad
    A = ad.read_h5ad(os.environ.get("H5AD", f"{WB}/data/GSE248904_All_Samples.h5ad"), backed="r"); N = A.n_obs; ob = A.obs; out = []
    xy = np.c_[ob["x_scaled_image"].values, ob["y_scaled_image"].values].astype(float); sub = ob["Subregion"].astype(str).values; smp = ob["Sample"].astype(str).values
    P = {}
    for s in ["CTRL_1", "CTRL_2", "LPS_1", "LPS_2"]:
        m = np.load(f"{WB}/outputs/preds/meta_Subregion_{s}.npz", allow_pickle=True); P[s] = np.sort(m["ev_nodes"])
        assert (smp[P[s]] == s).all() and (m["classes"][m["yev"]].astype(str) == sub[m["ev_nodes"]]).all()
    allp = np.sort(np.concatenate(list(P.values()))); keep = np.zeros(N, bool); keep[allp] = True; B = []
    for a in range(0, N, 200000):
        m = keep[a:a + 200000]
        if m.any(): B.append(lognorm(A.X[a:a + 200000][m]))
    X = sp.vstack(B).tocsr()
    for s, i in P.items(): out.append(dict(X=X[np.searchsorted(allp, i)], xy=xy[i], y=sub[i], unit=s, name=s))
    return out, 15


def load(name, log=print):
    if name in ("heart", "breast", "wholebody"):
        S, k = globals()["load_" + name](); usable = True
    else:
        import blind_loaders as BL
        S, k = getattr(BL, "load_" + name)(); S, _, usable = class_rule(S, log)
        if usable:
            for s in S: s["X"] = lognorm(s["X"])
    log(f"{name}: {len(S)} 切片, {len({s['unit'] for s in S})} 个体, {sum(len(s['y']) for s in S)} 点, {len(set(np.concatenate([s['y'] for s in S])))} 类, {S[0]['X'].shape[1]} 基因, k={k}")
    return S, k, usable
