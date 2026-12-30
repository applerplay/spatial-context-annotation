# -*- coding: utf-8 -*-
"""SEA-AD MERFISH (协议 20): 读取与类别规则。规则在下载数据之前写死; 列名在看过文件结构后写进 sc_columns.json (附录 A)。
load(task) -> (切片列表, k)。同一批细胞、同一张图, 只换标签: task = layer (皮层分层) 或 subclass (细胞亚类)。"""
import os, re, json, numpy as np, pandas as pd, scipy.sparse as sp
H = os.path.dirname(os.path.abspath(__file__)); SD = os.environ.get("SD_DIR", "/mnt/e/spatial_diff/dataset")
F = os.environ.get("SEAAD_H5AD", f"{SD}/seaad_merfish/SEAAD_MTG_MERFISH.2024-12-11.h5ad")
K, NPC = 10, 50                                         # 与论文 MERFISH 队列 (90 号) 相同
MIN_SEC, MIN_CELLS, MIN_SHARE, MIN_CLASSES, MIN_DONORS = 30, 10, 0.5, 3, 10
BAD = re.compile(r"^(nan|na|none|unknown|unassigned|outside|other|)$", re.I)


def all_genes(X): return np.arange(X.shape[1])          # 140 个基因全用, 不选 HVG (同 90 号)


def _lognorm(M):
    M = sp.csr_matrix(M).astype(np.float32); t = np.asarray(M.sum(1)).ravel(); t[t == 0] = 1
    M = (sp.diags((1e4 / t).astype(np.float32)) @ M).tocsr().astype(np.float32); M.data = np.log1p(M.data); return M


def read(log=print):
    """只保留有分层标签、有亚类标签、坐标有限、总计数 > 0 的细胞; 完全相同的重复细胞 (坐标与表达都相同) 只留一个。"""
    import anndata as ad
    c = json.load(open(os.environ.get("SC_COLUMNS", f"{H}/sc_columns.json"))); a = ad.read_h5ad(F, backed="r"); o = a.obs
    lay, sub, don, sec, cls = (np.array([str(v).strip() for v in o[c[x]]], dtype=str) for x in ("layer", "subclass", "donor", "section", "class")); xy = np.asarray(a.obsm[c["xy"]])[:, :2].astype(float)
    ok = np.array([not BAD.match(v) for v in lay]) & np.array([not BAD.match(v) for v in sub]) & np.isfinite(xy).all(1); i = np.where(ok)[0]; log(f"{a.n_obs} 个细胞, 有分层标签等 {len(i)} 个")
    g = np.array([not re.match(c.get("blank", "^blank"), v, re.I) for v in a.var_names]); src = a.layers[c["counts"]] if c["counts"] != "X" else a.X
    B = []
    for s in range(0, a.n_obs, 200000):
        q = i[(i >= s) & (i < s + 200000)] - s
        if len(q): B.append(sp.csr_matrix(src[s:s + 200000])[q][:, g])
    M = sp.vstack(B).tocsr(); assert np.all(M.data == np.round(M.data)) and M.data.min() >= 0, "不是原始计数"
    tot = np.asarray(M.sum(1)).ravel(); r = np.random.default_rng(0).normal(size=M.shape[1]); dup = pd.DataFrame(dict(x=xy[i, 0], y=xy[i, 1], h=np.round(M @ r, 6))).duplicated().values
    q = (tot > 0) & ~dup; log(f"去掉零计数 {int((tot == 0).sum())}, 重复细胞 {int(dup.sum())}; 基因 {int(g.sum())} (去掉空白探针 {int((~g).sum())})"); i = i[q]
    return dict(X=_lognorm(M[q]), xy=xy[i], layer=lay[i], subclass=sub[i], donor=don[i], section=sec[i], cls=cls[i], cell=np.asarray(a.obs_names)[i].astype(str))


def rule(d, log=print):
    """类别规则 (两个任务都用同一批细胞): 1) 细胞 < 30 的切片去掉; 2) 分层与亚类都只保留在至少一半供体中各有 >= 10 个细胞的类别, 不合并、不改名;
    3) 分层 < 3 类或供体 < 10 位, 记为无法评价, 不换队列。"""
    n = len(d["donor"]); keep = np.ones(n, bool)
    v, c = np.unique(d["section"], return_counts=True); keep &= np.isin(d["section"], v[c >= MIN_SEC]); nd = len(np.unique(d["donor"][keep]))
    for t in ("layer", "subclass"):
        tab = pd.crosstab(d[t][keep], d["donor"][keep]); ks = tab.index[(tab >= MIN_CELLS).sum(1) >= MIN_SHARE * nd]; log(f"{t}: 保留 {list(ks)}; 去掉 {[x for x in tab.index if x not in set(ks)]}"); d["keep_" + t] = np.isin(d[t], ks)
    keep &= d.pop("keep_layer") & d.pop("keep_subclass"); d = {k: v[keep] for k, v in d.items()}
    v, c = np.unique(d["section"], return_counts=True); q = np.isin(d["section"], v[c >= MIN_SEC]); d = {k: v[q] for k, v in d.items()}
    usable = len(np.unique(d["layer"])) >= MIN_CLASSES and len(np.unique(d["donor"])) >= MIN_DONORS
    log(f"最终: {len(d['donor'])} 细胞, {len(np.unique(d['section']))} 切片, {len(np.unique(d['donor']))} 供体, 分层 {len(np.unique(d['layer']))} 类, 亚类 {len(np.unique(d['subclass']))} 类; 可评价 {usable}")
    log(pd.crosstab(d["donor"], d["layer"]).to_string()); return d, usable


def load(task, log=print):
    d, usable = rule(read(log), log); S = []
    for s in np.unique(d["section"]):
        i = np.where(d["section"] == s)[0]; assert len(np.unique(d["donor"][i])) == 1, s
        S.append(dict(X=d["X"][i], xy=d["xy"][i], y=d[task][i].astype(str), unit=d["donor"][i[0]], name=s, cls=d["cls"][i], cell=d["cell"][i]))
    return S, K, usable
