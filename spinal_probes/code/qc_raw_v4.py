# -*- coding: utf-8 -*-
"""第四轮前的原始数据质控 (11A v2 第五节 1–4)。只从源文件读取, 不读也不写旧缓存; 旧缓存仅在最后用于逐项对比 (--cache)。
不按任何分数删鼠, 不尝试任何坐标变换。所有指标预先写定 (见 docs/11B):
  * 文件: SHA-256, 大小, 基因数, 重复基因, 点数, 重复列, 坐标解析失败
  * 注释: 行数, 独热有效性 (恰好一个 1 / 多个 / 全 0), 重复坐标
  * 点-注释匹配: 最近邻距离 (<0.1 视为匹配, 与 v45/第三轮相同), 并列 (第二近邻也 <0.1), 同一注释点被多个点使用,
                同一注释基名下不同样本是否用到同一注释点, 注释点覆盖率
  * 表达: 文库深度, 检出基因数, 零比例, 共同基因计数占比
  * 原始表达空间连续性: 共同基因 CP10k+log1p, 节内逐基因 z 分数 (方差 0 的基因剔除), 点间 Pearson 相关;
       连续性 = 每点与其 k=8 空间近邻的平均相关 − 与 8 个同节随机点 (种子 0, 不含自身) 的平均相关; 先点平均再节内
  * 与注释无关的空间自相关: Moran's I (k=8 二值权重) 作用于 log 文库深度与髓鞘分数; 点间 髓鞘–神经元 分数 Pearson 相关
  * 标记基因与注释一致性: 髓鞘分数 = mean z(Mbp, Plp1, Mobp); AUC(白质类 vs 灰质类 [Vent_Horn, Dors_Horn, Med_Grey])
       神经元分数 = mean z(Snap25, Syt1, Nefl); AUC(灰质 vs 白质)
  * 空间聚集 (11A v2 §4.1 定义): 有评分标签的点中 0 < 距离 ≤ 1.5 的无序点对, 实际同类比例 − Σ n_k(n_k−1)/[n(n−1)];
       对真值与第三轮折外预测 A/B/D 分别计算 (来自 results/v3/points_fold*.csv.gz)
用法 (VM 或 WSL):
  python qc_raw_v4.py --als <als_st_mouse 目录> --v3 <results/v3> --out <新目录> [--cache <旧缓存.pkl>] [--fold_assign <fold_assignment.csv>]"""
import os, sys, re, json, time, hashlib, argparse, pickle
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.spatial import cKDTree

T0 = time.time()
def P(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

MINC, MINS, NN_TOL, PAIR_R, K = 100, 30, 0.1, 1.5, 8
WHITE = lambda l: str(l).endswith("_White")
GREY = {"Vent_Horn", "Dors_Horn", "Med_Grey"}
MYELIN, NEURON = ["Mbp", "Plp1", "Mobp"], ["Snap25", "Syt1", "Nefl"]


def sha256(fp, buf=1 << 22):
    h = hashlib.sha256()
    with open(fp, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_counts(fp):
    df = pd.read_csv(fp, sep="\t", index_col=0)
    genes = df.index.astype(str)
    n_dup_genes = int(genes.duplicated().sum())
    df = df.loc[~genes.duplicated()]
    cols = list(df.columns.astype(str))
    xy, bad = [], 0
    for c in cols:
        t = c.split("_")
        try:
            xy.append((float(t[0]), float(t[1])))
        except (ValueError, IndexError):
            xy.append((np.nan, np.nan)); bad += 1
    return df, np.array(xy), n_dup_genes, int(pd.Index(cols).duplicated().sum()), bad


def read_ann(fp):
    a = pd.read_csv(fp, sep="\t")
    labcols = [c for c in a.columns if c not in ("Slide", "Array", "xPos", "yPos")]
    M = a[labcols].values
    s = M.sum(1)
    lab = np.where(s == 1, np.array(labcols, dtype=object)[M.argmax(1)], "Undefined")
    info = dict(n_rows=len(a), n_labcols=len(labcols), n_onehot=int((s == 1).sum()), n_multi=int((s > 1).sum()), n_none=int((s == 0).sum()),
                n_dup_xy=int(pd.DataFrame(a[["xPos", "yPos"]].values).duplicated().sum()),
                slides=";".join(sorted(map(str, a["Slide"].unique()))) if "Slide" in a else "", arrays=";".join(sorted(map(str, a["Array"].unique()))) if "Array" in a else "")
    return a[["xPos", "yPos"]].values.astype(float), lab, info


def pair_cluster(xy, lab):
    """11A v2 §4.1: 0 < d ≤ 1.5 的无序点对, 同类比例 − 打乱期望。返回 (指标, 点对数)。"""
    lab = np.asarray(lab)
    if len(lab) < 2:
        return np.nan, 0
    pr = cKDTree(xy).query_pairs(PAIR_R, output_type="ndarray")
    if len(pr) == 0:
        return np.nan, 0
    d = np.sqrt(((xy[pr[:, 0]] - xy[pr[:, 1]]) ** 2).sum(1)); pr = pr[d > 0]
    if len(pr) == 0:
        return np.nan, 0
    obs = np.mean(lab[pr[:, 0]] == lab[pr[:, 1]])
    _, cnt = np.unique(lab, return_counts=True); n = len(lab)
    exp = float((cnt * (cnt - 1)).sum() / (n * (n - 1)))
    return float(obs - exp), int(len(pr))


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) < 5 or len(neg) < 5 or np.isnan(pos).any() or np.isnan(neg).any():
        return np.nan
    allv = np.r_[pos, neg]; r = pd.Series(allv).rank().values
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--als", required=True); ap.add_argument("--v3", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None); ap.add_argument("--fold_assign", default=None); ap.add_argument("--no_sha", action="store_true")
    a = ap.parse_args()
    if os.path.exists(a.out) and os.listdir(a.out):
        raise SystemExit(f"输出目录 {a.out} 已存在且非空; 请用新目录")
    os.makedirs(a.out, exist_ok=True)
    meta = pd.read_csv(os.path.join(a.als, "metadata", "mouse_sample_names_sra.tsv"), sep="\t", dtype=str)
    lp = os.path.join(a.als, "metadata", "mouse_metadata_sra.tsv")
    lib = pd.read_csv(lp, sep="\t", dtype=str) if os.path.exists(lp) else pd.DataFrame(columns=["sample_name"])
    meta["arr_id"] = meta["sample_name"].str.replace(r"_\d+$", "", regex=True)
    meta["suffix"] = meta["sample_name"].str.extract(r"_(\d+)$")[0]
    geno = lambda b: "ATG7" if "ATG7" in b else ("G93A" if "G93A" in b else ("WT" if "WT" in b else b))
    meta["genotype"] = meta["breed"].map(geno); meta["mouse"] = meta["isolate"].astype(str)
    meta.merge(lib, left_on="arr_id", right_on="sample_name", how="left", suffixes=("", "_lib")).to_csv(os.path.join(a.out, "metadata_joined.csv"), index=False)

    # ---------- 第一遍: 文件、注释、匹配 ----------
    rows, ann_rows, used = [], {}, {}
    INFO = {}
    for _, r in meta.iterrows():
        fp = os.path.join(a.als, "count_matrices", f"{r.sample_name}_stdata_aligned_counts_IDs.txt")
        fa = os.path.join(a.als, "annotations", f"{r.arr_id}.tsv.annotations.tsv")
        row = dict(sample_name=r.sample_name, arr_id=r.arr_id, suffix=r.suffix, mouse=r.mouse, genotype=r.genotype, age=r.age, sex=r.sex,
                   count_file=os.path.basename(fp), count_exists=os.path.exists(fp), ann_file=os.path.basename(fa), ann_exists=os.path.exists(fa))
        if not (row["count_exists"] and row["ann_exists"]):
            rows.append(row); continue
        row["count_bytes"] = os.path.getsize(fp)
        if not a.no_sha:
            row["count_sha256"] = sha256(fp)
        df, xy, ndg, ndc, bad = read_counts(fp)
        X = df.values; tot = X.sum(0); det = (X > 0).sum(0)
        row.update(n_genes=df.shape[0], n_dup_genes=ndg, n_spots=df.shape[1], n_dup_cols=ndc, coord_parse_fail=bad,
                   x_min=np.nanmin(xy[:, 0]), x_max=np.nanmax(xy[:, 0]), y_min=np.nanmin(xy[:, 1]), y_max=np.nanmax(xy[:, 1]),
                   depth_median=float(np.median(tot)), detected_median=float(np.median(det)), zero_frac=float((X == 0).mean()),
                   n_tot_ge100=int((tot >= MINC).sum()))
        if r.arr_id not in ann_rows:
            axy, alab, ainfo = read_ann(fa)
            if not a.no_sha:
                ainfo["ann_sha256"] = sha256(fa)
            ann_rows[r.arr_id] = (axy, alab, ainfo); used[r.arr_id] = {}
        axy, alab, ainfo = ann_rows[r.arr_id]
        tree = cKDTree(axy); dd, ii = tree.query(xy, k=2)
        m = dd[:, 0] < NN_TOL
        tie = m & (dd[:, 1] < NN_TOL)
        idx_m = ii[m, 0]; uniq, cnt = np.unique(idx_m, return_counts=True)
        used[r.arr_id][r.sample_name] = set(uniq.tolist())
        lab = np.where(m, alab[ii[:, 0]], "Undefined").astype(object)
        row.update(n_matched=int(m.sum()), n_unmatched=int((~m).sum()), match_frac=float(m.mean()), n_ties=int(tie.sum()),
                   n_ann_used_multiple=int((cnt > 1).sum()), nn_dist_q50=float(np.median(dd[:, 0])), nn_dist_q99=float(np.quantile(dd[:, 0], 0.99)),
                   nn_dist_max=float(dd[:, 0].max()), n_label_defined=int((lab != "Undefined").sum()))
        rows.append(row)
        INFO[r.sample_name] = dict(genes=set(df.index), tot=tot, xy=xy, lab=lab, mouse=r.mouse, fp=fp)
        if len(INFO) % 50 == 0:
            P(f"第一遍 {len(INFO)}")
    F = pd.DataFrame(rows)
    # 注释文件汇总与共用基名
    A_ = []
    for arr, (axy, alab, info) in ann_rows.items():
        ss = sorted(used[arr]); union = set().union(*used[arr].values()) if used[arr] else set()
        inter = set.intersection(*used[arr].values()) if len(used[arr]) > 1 else set()
        A_.append(dict(arr_id=arr, n_samples=len(ss), samples=";".join(ss), mice=";".join(sorted({INFO[s]["mouse"] for s in ss})),
                       ann_coverage=len(union) / max(len(axy), 1), n_ann_used_by_multiple_samples=len(inter), **info))
    pd.DataFrame(A_).to_csv(os.path.join(a.out, "annotations_qc.csv"), index=False)
    # v45 规则 (与 spinal_devfold.load_data 相同) 决定纳入与类别; 仅用于质控口径一致, 不按分数筛选
    ok = {s for s, d in INFO.items() if ((d["lab"] != "Undefined") & (d["tot"] >= MINC)).sum() >= MINS}
    allc = sorted({c for s in ok for c in set(INFO[s]["lab"][(INFO[s]["lab"] != "Undefined") & (INFO[s]["tot"] >= MINC)])})
    frac = {c: np.mean([c in set(INFO[s]["lab"][INFO[s]["tot"] >= MINC]) for s in ok]) for c in allc}
    KEEP = sorted(c for c in allc if frac[c] >= 0.5)
    ok = sorted(s for s in ok if (np.isin(INFO[s]["lab"], KEEP) & (INFO[s]["tot"] >= MINC)).sum() >= MINS)
    genes = sorted(set.intersection(*[INFO[s]["genes"] for s in ok]))
    F["included"] = F.sample_name.isin(ok)
    json.dump(dict(KEEP=KEEP, class_section_frac=frac, n_included=len(ok), n_common_genes=len(genes), common_genes_sha256=hashlib.sha256("\n".join(genes).encode()).hexdigest()),
              open(os.path.join(a.out, "inclusion.json"), "w"), indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, "common_genes.txt"), "w") as f:
        f.write("\n".join(genes))
    P(f"纳入 {len(ok)} 个 section, 类别 {len(KEEP)}, 共同基因 {len(genes)}")

    # 第三轮折外预测 (只读)
    import glob
    pts = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.v3, "points_fold*.csv.gz")))], ignore_index=True)
    pts["mouse"] = pts["mouse"].astype(str)
    fold_of = pts.drop_duplicates("mouse").set_index("mouse").fold

    # ---------- 第二遍: 共同基因表达、空间连续性、标记基因、聚集 ----------
    gi_m = [g for g in MYELIN if g in genes]; gi_n = [g for g in NEURON if g in genes]
    cache = pickle.load(open(a.cache, "rb")) if a.cache else None
    S_ = []
    rng0 = np.random.default_rng(0)
    for k_, s in enumerate(ok):
        d = INFO[s]
        df = pd.read_csv(d["fp"], sep="\t", index_col=0); df = df.loc[~df.index.astype(str).duplicated()]
        keep = d["tot"] >= MINC
        C = df.loc[genes].values.T.astype(np.float64)[keep]                 # 点 × 共同基因 (原始计数)
        xy = d["xy"][keep]; lab = d["lab"][keep]
        cg_frac = float(C.sum() / d["tot"][keep].sum())
        L = np.log1p(C / np.maximum(C.sum(1, keepdims=True), 1e-12) * 1e4)
        sd = L.std(0); good = sd > 0
        Z = (L[:, good] - L[:, good].mean(0)) / sd[good]
        Zr = Z - Z.mean(1, keepdims=True); nr = np.linalg.norm(Zr, axis=1); zero = nr == 0
        Zr[~zero] /= nr[~zero][:, None]
        n = len(xy); kk = min(K, n - 1)
        _, nb = cKDTree(xy).query(xy, k=kk + 1); nb = nb[:, 1:]
        corr_nb = np.einsum("ij,ikj->ik", Zr, Zr[nb]).mean(1)
        rnd = np.array([rng0.choice(np.r_[0:i, i + 1:n], size=kk, replace=False) for i in range(n)])
        corr_rd = np.einsum("ij,ikj->ik", Zr, Zr[rnd]).mean(1)
        cont = float(np.mean((corr_nb - corr_rd)[~zero]))
        # 标记基因
        def Lz(gs):
            if not gs:
                return np.full(n, np.nan)
            G_ = L[:, [genes.index(g) for g in gs]]
            return ((G_ - G_.mean(0)) / np.maximum(G_.std(0), 1e-12)).mean(1)
        my, ne = Lz(gi_m), Lz(gi_n)
        wm = np.array([WHITE(l) for l in lab]); gm = np.isin(lab, list(GREY))
        # 与注释无关的空间自相关 (Moran's I, k=8 二值权重): log 深度与髓鞘分数; 以及点间 髓鞘–神经元 分数相关 (表达本身是否连贯)
        def moran(vv):
            zc = vv - vv.mean(); den = (zc ** 2).sum()
            return float((zc[:, None] * zc[nb]).sum() / (nb.shape[1] * den)) if den > 0 else np.nan
        mor_depth = moran(np.log(d["tot"][keep])); mor_my = moran(my); r_mn = float(np.corrcoef(my, ne)[0, 1]) if np.std(my) > 0 and np.std(ne) > 0 else np.nan
        lab_keep = np.isin(lab, KEEP)
        # 聚集: 真值 (源文件重建) + 第三轮预测
        cl_true, npair = pair_cluster(xy[lab_keep], lab[lab_keep])
        P_ = pts[pts.section == s]
        if len(P_):
            pxy = P_[["x", "y_coord"]].values
            cl_pt, _ = pair_cluster(pxy, P_.y_true.values)
            cl_A, _ = pair_cluster(pxy, P_.pred_A.values); cl_B, _ = pair_cluster(pxy, P_.pred_B.values); cl_D, _ = pair_cluster(pxy, P_.pred_D.values)
            # 与源文件重建的点/标签逐点对齐
            t = cKDTree(xy[lab_keep]); dd, ii = t.query(pxy)
            pts_match = bool(len(P_) == lab_keep.sum() and np.all(dd < 1e-6) and np.all(lab[lab_keep][ii] == P_.y_true.values))
            accA = float(np.mean(P_.pred_A.values == P_.y_true.values))
        else:
            cl_pt = cl_A = cl_B = cl_D = np.nan; pts_match = False; accA = np.nan
        row = dict(section=s, mouse=d["mouse"], n_spots_kept=n, n_scored=int(lab_keep.sum()), common_gene_count_frac=cg_frac,
                   n_zero_var_genes=int((~good).sum()), n_zero_vector_spots=int(zero.sum()),
                   corr_nb=float(np.mean(corr_nb[~zero])), corr_rand=float(np.mean(corr_rd[~zero])), continuity=cont,
                   myelin_auc_white_vs_grey=auc(my[wm], my[gm]), neuron_auc_grey_vs_white=auc(ne[gm], ne[wm]), n_white=int(wm.sum()), n_grey=int(gm.sum()),
                   moran_logdepth=mor_depth, moran_myelin=mor_my, corr_myelin_neuron=r_mn, depth_median_kept=float(np.median(d["tot"][keep])),
                   cluster_true_raw=cl_true, n_pairs=npair, cluster_true_points=cl_pt, cluster_A=cl_A, cluster_B=cl_B, cluster_D=cl_D,
                   points_align_raw=pts_match, n_points_v3=len(P_))
        if cache is not None:
            cd = cache["DATA"].get(s)
            if cd is None:
                row["cache_match"] = "缺失"
            else:
                kc = cd["tot"] >= MINC
                same_genes = cache["genes"] == genes
                same = (same_genes and np.array_equal(kc, keep) and np.allclose(cd["xy"], d["xy"]) and np.array_equal(cd["lab"], d["lab"])
                        and (abs(cd["counts_common"][keep].toarray() - C).max() == 0))
                row["cache_match"] = bool(same)
        S_.append(row)
        if (k_ + 1) % 50 == 0:
            P(f"第二遍 {k_+1}/{len(ok)}")
    Sdf = pd.DataFrame(S_)
    if a.fold_assign:
        fa_ = pd.read_csv(a.fold_assign, dtype={"mouse": str}).set_index("mouse")
        Sdf["fold"] = Sdf.mouse.map(fa_.fold)
    Sdf.to_csv(os.path.join(a.out, "section_qc.csv"), index=False)
    F = F.merge(Sdf, left_on="sample_name", right_on="section", how="left", suffixes=("", "_s"))
    F.to_csv(os.path.join(a.out, "files_qc.csv"), index=False)
    # 逐鼠
    num = ["continuity", "corr_nb", "corr_rand", "moran_logdepth", "moran_myelin", "corr_myelin_neuron", "myelin_auc_white_vs_grey", "neuron_auc_grey_vs_white", "cluster_true_raw", "cluster_true_points",
           "cluster_A", "cluster_B", "cluster_D", "common_gene_count_frac"]
    Mq = Sdf.groupby("mouse")[num].mean()
    Mq["n_sections"] = Sdf.groupby("mouse").size(); Mq["n_scored"] = Sdf.groupby("mouse").n_scored.sum()
    fq = F[F.included].groupby("mouse").agg(depth_median=("depth_median", "median"), detected_median=("detected_median", "median"),
                                             match_frac_min=("match_frac", "min"), n_ties=("n_ties", "sum"), slides=("arr_id", lambda x: ";".join(sorted(set(v.split("_")[0] for v in x)))),
                                             genotype=("genotype", "first"), age=("age", "first"))
    Mq = Mq.join(fq)
    rs = os.path.join(a.v3, "rescored_per_mouse.csv")
    if os.path.exists(rs):
        R = pd.read_csv(rs, dtype={"mouse": str}); Rp = R.pivot_table(index="mouse", columns="method", values="primary")
        Mq = Mq.join(Rp[["A", "B", "D"]].add_prefix("bacc_"))
    Mq["fold"] = fold_of.reindex(Mq.index)
    Mq.to_csv(os.path.join(a.out, "mouse_qc.csv"))
    P("完成", len(Sdf), "个 section,", Mq.shape[0], "只鼠")


if __name__ == "__main__":
    main()
