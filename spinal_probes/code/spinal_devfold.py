# -*- coding: utf-8 -*-
"""脊髓 ST (Maniatis 2019) 排错折: 冻结表达分类器 + 空间修正头, 与配对强基线比较。
与 v45 85_spinal_replication.py 的差别 (有意为之):
  * 图在每张切片的全部 spot (总计数 ≥ MIN_COUNTS, 不看标签) 上构建; 标签只用于训练与打分 (旧流程先按标签过滤再建图)
  * 片段 = 计数文件中全部 spot 坐标半径 1.5 的连通块 (与 v45 piece_labels 一致), 不用标签
  * HVG: 手写的 scanpy flavor="seurat" (本机无 scanpy); 用 M0 与旧 expr-logistic 的逐小鼠 bAcc 对照检查
  * 训练集上的表达 logits 按小鼠 3 折交叉拟合 (头部训练时看到的是样本外 logits, 与测试时一致)
  * 空间特征 z 用前 PZ 个主成分 (默认 30) 以控制耗时; 表达分类器仍用 100 个主成分 (与旧流程相同)
  * HVG/标准化/PCA 只用训练切片的有标签 spot 拟合 (与 v45 相同), 再投影到所有 spot
用法: python spinal_devfold.py --config ../configs/spinal_dev.json --out <目录>
输出: sections.csv, fold_info.json, per_section.csv, per_mouse.csv, paired.csv, inner_scores.csv, timing.csv, m0_vs_v45.csv"""
import os, sys, re, glob, json, time, pickle, argparse
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "numba_cache"))
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spcorr as S
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

T0 = time.time()
def P(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


# ============================================================ 1. 读取 (两遍; 带缓存)
def read_ann(fa):
    a = pd.read_csv(fa, sep="\t"); labcols = [c for c in a.columns if c not in ("Slide", "Array", "xPos", "yPos")]
    M = a[labcols].values
    return a[["xPos", "yPos"]].values.astype(float), np.where(M.sum(1) == 1, np.array(labcols, dtype=object)[M.argmax(1)], "Undefined")


def load_data(cfg):
    """第一遍: 每张切片的基因名、逐点总计数、坐标、标签 → 按 v45 的规则决定切片与类别; 第二遍: 只存共同基因。"""
    cache = os.path.expanduser(cfg.get("cache", ""))
    if cache and os.path.exists(cache):
        P("读取缓存", cache); return pickle.load(open(cache, "rb"))
    als = cfg["als_dir"]; MINC = cfg["min_counts"]; MINS = cfg["min_spots_section"]
    meta = pd.read_csv(os.path.join(als, "metadata", "mouse_sample_names_sra.tsv"), sep="\t", dtype=str)
    geno = lambda b: "ATG7" if "ATG7" in b else ("G93A" if "G93A" in b else ("WT" if "WT" in b else b))
    meta["genotype"] = meta["breed"].map(geno); meta["mouse"] = meta["isolate"].astype(str)
    meta["arr_id"] = meta["sample_name"].str.replace(r"_\d+$", "", regex=True)
    ann, info = {}, {}
    for _, r in meta.iterrows():
        fp = os.path.join(als, "count_matrices", f"{r.sample_name}_stdata_aligned_counts_IDs.txt")
        fa = os.path.join(als, "annotations", f"{r.arr_id}.tsv.annotations.tsv")
        if not (os.path.exists(fp) and os.path.exists(fa)):
            continue
        df = pd.read_csv(fp, sep="\t", index_col=0); df = df.loc[~df.index.duplicated()]
        xy = np.array([[float(v) for v in str(c).split("_")[:2]] for c in df.columns])
        if r.arr_id not in ann:
            ann[r.arr_id] = read_ann(fa)
        axy, alab = ann[r.arr_id]
        dist, idx = NearestNeighbors(n_neighbors=1).fit(axy).kneighbors(xy)
        lab = np.where(dist[:, 0] < 0.1, alab[idx[:, 0]], "Undefined").astype(object)
        info[r.sample_name] = dict(fp=fp, genes=set(df.index), tot=df.values.sum(0), xy=xy, lab=lab, mouse=r.mouse, genotype=r.genotype, age=r.age)
        if len(info) % 50 == 0:
            P(f"  第一遍 {len(info)} 张")
    # v45 规则: 有标签 (非 Undefined) 且总计数 ≥ MINC 的点 ≥ MINS 的切片; 类别在 ≥50% 切片中出现; 再按保留类别重新检查点数
    ok = {s for s, d in info.items() if ((d["lab"] != "Undefined") & (d["tot"] >= MINC)).sum() >= MINS}
    allc = sorted({c for s in ok for c in set(info[s]["lab"][(info[s]["lab"] != "Undefined") & (info[s]["tot"] >= MINC)])})
    frac = {c: np.mean([c in set(info[s]["lab"][info[s]["tot"] >= MINC]) for s in ok]) for c in allc}
    KEEP = sorted(c for c in allc if frac[c] >= 0.5)
    ok = sorted(s for s in ok if (np.isin(info[s]["lab"], KEEP) & (info[s]["tot"] >= MINC)).sum() >= MINS)
    genes = sorted(set.intersection(*[info[s]["genes"] for s in ok]))
    P(f"切片 {len(ok)} / {len(info)}, 类别 {len(KEEP)}, 共同基因 {len(genes)}")
    DATA = {}
    for i, s in enumerate(ok):
        d = info[s]
        df = pd.read_csv(d["fp"], sep="\t", index_col=0); df = df.loc[~df.index.duplicated()]
        DATA[s] = dict(counts_common=sp.csr_matrix(df.loc[genes].values.T.astype(np.float32)), tot=d["tot"], xy=d["xy"], lab=d["lab"],
                       mouse=d["mouse"], genotype=d["genotype"], age=d["age"])
        if (i + 1) % 50 == 0:
            P(f"  第二遍 {i+1} 张")
    out = dict(DATA=DATA, KEEP=KEEP, genes=genes, frac=frac, n_sections_read=len(info))
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True); pickle.dump(out, open(cache, "wb"), protocol=4)
    return out


# ============================================================ 2. seurat HVG (scanpy flavor="seurat" 的逐行实现)
def hvg_seurat(Xlog, n_top=2000, n_bins=20):
    X = Xlog.copy(); X.data = np.expm1(X.data.astype(np.float64)).astype(Xlog.dtype)
    mean = np.asarray(X.mean(0, dtype=np.float64)).ravel()
    X.data = X.data.astype(np.float64) ** 2
    sq = np.asarray(X.mean(0, dtype=np.float64)).ravel(); del X
    n = Xlog.shape[0]; var = (sq - mean ** 2) * n / (n - 1)
    mean[mean == 0] = 1e-12
    disp = var / mean
    disp[disp == 0] = np.nan
    disp = np.log(disp); mean = np.log1p(mean)
    df = pd.DataFrame(dict(means=mean, dispersions=disp))
    df["mean_bin"] = pd.cut(df["means"], bins=n_bins)
    g = df.groupby("mean_bin", observed=False)["dispersions"]
    mb, sb = g.mean(), g.std(ddof=1)
    one = sb.isnull()
    sb[one] = mb[one]; mb[one] = 0
    df["dn"] = (df["dispersions"].values - mb[df["mean_bin"]].values) / sb[df["mean_bin"]].values
    dn = df["dn"].values; dd = dn[~np.isnan(dn)]; dd = np.sort(dd)[::-1]
    cut = dd[n_top - 1]
    return np.where(np.nan_to_num(dn) >= cut)[0]


# ============================================================ 3. 主流程
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n_jobs", type=int, default=4)
    args = ap.parse_args(); cfg = json.load(open(args.config)); os.makedirs(args.out, exist_ok=True)
    L0 = load_data(cfg); KEEP = L0["KEEP"]; genes = L0["genes"]
    K = cfg["k"]; MINC = cfg["min_counts"]
    DATA = {}
    for s in list(L0["DATA"]):
        d = L0["DATA"].pop(s)                                                 # 逐张释放原始计数, 控制内存
        frag_all = S.fragments_from_coords(d["xy"], cfg["frag_radius"])      # 片段: 文件中全部 spot 坐标
        keep = d["tot"] >= MINC                                               # 建图: 总计数 ≥ MINC 的全部 spot, 不看标签
        X = d["counts_common"][keep].astype(np.float32)
        sz = np.asarray(X.sum(1), dtype=np.float64).ravel(); X = (sp.diags((1e4 / np.maximum(sz, 1e-12)).astype(np.float32)) @ X).tocsr()
        X.data = np.log1p(X.data).astype(np.float32)
        labk = d["lab"][keep]
        DATA[s] = dict(mouse=d["mouse"], genotype=d["genotype"], age=d["age"], frag=frag_all[keep], xyk=d["xy"][keep],
                       ylab=np.where(np.isin(labk, KEEP), labk, None), expr=X)
    P(f"保留 {len(DATA)} 张切片, {len({d['mouse'] for d in DATA.values()})} 只小鼠, 类别 {len(KEEP)}, 共同基因 {len(genes)}")
    mice = pd.DataFrame([(d["mouse"], d["genotype"], d["age"]) for d in DATA.values()], columns=["mouse", "genotype", "age"]).drop_duplicates("mouse")
    mice = mice.sort_values(["genotype", "age", "mouse"]).reset_index(drop=True); mice["fold"] = np.arange(len(mice)) % cfg["nfold"]
    FOLD = dict(zip(mice.mouse, mice.fold)); fold = cfg["fold"]
    trs = sorted(s for s, d in DATA.items() if FOLD[d["mouse"]] != fold); tes = sorted(s for s, d in DATA.items() if FOLD[d["mouse"]] == fold)
    P(f"折 {fold}: 训练 {len(trs)} 张切片 / 测试 {len(tes)} 张 ({sorted({DATA[s]['mouse'] for s in tes})})")

    # --- 表达预处理 (只用训练切片的有标签 spot 拟合, 与 v45 相同)
    lab_mask = lambda d: d["ylab"] != None  # noqa: E711
    Xtr = sp.vstack([DATA[s]["expr"][lab_mask(DATA[s])] for s in trs]).tocsr()
    hv = hvg_seurat(Xtr, cfg["n_hvg"]); Etr = Xtr[:, hv].toarray().astype(np.float32); del Xtr
    scl = StandardScaler().fit(Etr); pca = PCA(cfg["npc"], random_state=42).fit(scl.transform(Etr))
    le = LabelEncoder().fit(KEEP); nC = len(KEEP)
    P(f"HVG {len(hv)}, PCA {cfg['npc']} 完成")
    # --- 每张切片: 嵌入、图、空间特征 (不看标签)
    srows = []
    for i, s in enumerate(trs + tes):
        d = DATA[s]
        d["E"] = pca.transform(scl.transform(d["expr"][:, hv].toarray().astype(np.float32))).astype(np.float64)
        G = S.SliceGraphs(d["xyk"], d["frag"], k=K, B1=cfg["B1_big"], B2=cfg["B2"], seed=cfg["seed"] * 1000 + i)
        Xz = d["E"][:, :cfg["pz"]]
        d["Z"] = {m: G.features(Xz, m)[0] for m in ("raw", "slice", "degfrag")}
        z, z0 = G.features(Xz, "rewire", nref=cfg["B1"]); d["Z"]["rewire"] = z; d["Z0"] = z0
        d["Z"]["rewireBig"] = G.features(Xz, "rewire")[0]
        d["y"] = np.full(len(d["ylab"]), -1); m = lab_mask(d); d["y"][m] = le.transform(d["ylab"][m].astype(str))
        inf = G.rewire_info
        srows.append(dict(section=s, mouse=d["mouse"], split="test" if s in tes else "train", n_spots=len(d["y"]), n_labeled=int(m.sum()),
                          n_frag=int(d["frag"].max() + 1), frac_frozen=inf[0]["n_frozen"] / max(inf[0]["n_edges"], 1),
                          accept=float(np.mean([x["accepted"] / max(x["attempts"], 1) for x in inf])), graph_s=G.time_graphs,
                          corr_rewire_degfrag=float(np.corrcoef(d["Z"]["rewire"].ravel(), d["Z"]["degfrag"].ravel())[0, 1]),
                          corr_rewireBig_degfrag=float(np.corrcoef(d["Z"]["rewireBig"].ravel(), d["Z"]["degfrag"].ravel())[0, 1]),
                          corr_rewire_slice=float(np.corrcoef(d["Z"]["rewire"].ravel(), d["Z"]["slice"].ravel())[0, 1])))
        del d["expr"]
    pd.DataFrame(srows).to_csv(os.path.join(args.out, "sections.csv"), index=False)
    P("图与空间特征完成")

    # --- 拼接 (只取有标签 spot 用于训练/打分)
    def stack(secs):
        out = dict(E=[], y=[], donor=[], sec=[], Z={m: [] for m in ("raw", "slice", "degfrag", "rewire", "rewireBig")}, Z0=[])
        for s in secs:
            d = DATA[s]; m = d["y"] >= 0
            out["E"].append(d["E"][m]); out["y"].append(d["y"][m]); out["donor"] += [d["mouse"]] * int(m.sum()); out["sec"] += [s] * int(m.sum())
            for k in out["Z"]:
                out["Z"][k].append(d["Z"][k][m])
            out["Z0"].append(d["Z0"][:, m])
        D = dict(E=np.vstack(out["E"]), y=np.concatenate(out["y"]), donor=np.array(out["donor"], dtype=object), sec=np.array(out["sec"], dtype=object),
                 Z={k: np.vstack(v) for k, v in out["Z"].items()}, Z0=np.concatenate(out["Z0"], axis=1))
        return D
    TR, TE = stack(trs), stack(tes)
    a_tr = weights(TR["y"], TR["donor"])
    tr_mice = np.array(sorted(set(TR["donor"])), dtype=object)
    rng = np.random.default_rng(cfg["seed"]); perm = tr_mice.copy(); rng.shuffle(perm)
    groups = [list(perm[i::cfg["n_inner"]]) for i in range(cfg["n_inner"])]
    gid = np.zeros(len(TR["y"]), int)
    for gi, g in enumerate(groups):
        gid[np.isin(TR["donor"], g)] = gi
    # --- 冻结表达分类器: 全训练集 (用于测试) + 交叉拟合 (用于训练头部)
    def fit_base(E, y, w=None):
        m = LogisticRegression(max_iter=3000).fit(E, y, sample_weight=w); return m
    def logits(m, E):
        L = np.full((len(E), nC), -30.0); L[:, m.classes_] = m.predict_log_proba(E); return L
    t0 = time.time()
    base = fit_base(TR["E"], TR["y"]); L_te = logits(base, TE["E"])
    L_oof = np.zeros((len(TR["y"]), nC))
    for gi in range(cfg["n_inner"]):
        L_oof[gid == gi] = logits(fit_base(TR["E"][gid != gi], TR["y"][gid != gi]), TR["E"][gid == gi])
    basew = fit_base(TR["E"], TR["y"], a_tr); L_te_w = logits(basew, TE["E"])
    P(f"表达分类器 (全训练 + {cfg['n_inner']} 折交叉拟合) {time.time()-t0:.1f}s")

    # --- 候选
    key = lambda h: (-h["lam_r"], -h["eta"], h["gamma"])
    g0 = sorted([dict(gamma=0.0, eta=e, lam_r=l) for e in cfg["eta_grid"] for l in cfg["lamr_grid"]], key=key)
    g4 = sorted([dict(gamma=g, eta=e, lam_r=l) for g in cfg["gamma_grid"] for e in cfg["eta_grid_m4"] for l in cfg["lamr_grid_m4"]], key=key)
    METHODS = {"M1a_rawTX": ("raw", g0), "M2s_slice": ("slice", g0), "M2d_degfrag": ("degfrag", g0),
               "M3_rewire_g0": ("rewire", g0), "M3b_rewire_Bbig_g0": ("rewireBig", g0), "M4_full": ("rewire", g4)}

    def head_fit(mode, hp, Z, L, y, a, Z0):
        an = a / a.sum(); Y1 = np.eye(nC)[y]
        s = float(np.linalg.norm(S.SpatialHead().S_matrix(Z, L, Y1, an)))
        H = S.SpatialHead(gamma=hp["gamma"], lam=hp["lam_r"] * s, eta=hp["eta"], max_iter=cfg["max_iter"], tol=cfg["tol"])
        return H.fit(Z, L, y, a, Z0 if hp["gamma"] > 0 else None)

    def inner_task(meth, mode, ci, hp, gi):
        tr = gid != gi; ev = gid == gi
        Z = TR["Z"][mode]; Z0 = TR["Z0"][:, tr] if hp["gamma"] > 0 else None
        H = head_fit(mode, hp, Z[tr], L_oof[tr], TR["y"][tr], a_tr[tr], Z0)
        Lev = H.logits(Z[ev], L_oof[ev])
        sc = donor_bacc(TR["y"][ev], Lev.argmax(1), TR["donor"][ev], TR["sec"][ev])
        return dict(method=meth, cand=ci, hp=json.dumps(hp), inner_fold=gi, bacc=sc, n_iter=H.n_iter_, conv=H.stop_reason == "prox_grad_residual",
                    is_zero=H.is_zero_, seconds=H.fit_time_)
    from joblib import Parallel, delayed
    tasks = [(m, mode, ci, hp, gi) for m, (mode, cands) in METHODS.items() for ci, hp in enumerate(cands) for gi in range(cfg["n_inner"])]
    P(f"内层调参: {len(tasks)} 次头部拟合")
    t0 = time.time()
    inner = Parallel(n_jobs=args.n_jobs, verbose=2)(delayed(inner_task)(*t) for t in tasks)
    # M1b: 联合 logistic [E, TX] (重新训练, 非冻结), C 网格; 同样的内层分组
    for ci, C_ in enumerate(cfg["C_grid"]):
        for gi in range(cfg["n_inner"]):
            tr = gid != gi; ev = gid == gi; F = np.c_[TR["E"], TR["Z"]["raw"]]
            m = LogisticRegression(C=C_, max_iter=3000).fit(F[tr], TR["y"][tr], sample_weight=a_tr[tr])
            Lev = logits(m, F[ev])
            inner.append(dict(method="M1b_concat", cand=ci, hp=json.dumps(dict(C=C_)), inner_fold=gi,
                              bacc=donor_bacc(TR["y"][ev], Lev.argmax(1), TR["donor"][ev], TR["sec"][ev]), n_iter=0, conv=True, is_zero=False, seconds=np.nan))
    IN = pd.DataFrame(inner); IN.to_csv(os.path.join(args.out, "inner_scores.csv"), index=False)
    P(f"内层调参完成 {time.time()-t0:.1f}s")

    # --- 选择 (平均内层 bAcc 最大; 平局取更简单者 = 候选表中靠前者) 并在全训练集上重训, 测试
    res, tim, chosen = [], [], {}
    def record(meth, L, info):
        pred = L.argmax(1)
        for s in sorted(set(TE["sec"])):
            k = TE["sec"] == s
            res.append(dict(method=meth, section=s, mouse=TE["donor"][k][0], bacc=bacc(TE["y"][k], pred[k]),
                            logloss=S.log_loss(TE["y"][k], L[k]), n=int(k.sum()), **info))
    record("M0_expr", L_te, dict(hp="{}"))
    record("M0w_expr_weighted", L_te_w, dict(hp="{}"))
    for meth in list(METHODS) + ["M1b_concat"]:
        sc = IN[IN.method == meth].groupby("cand").bacc.mean().sort_index()
        best = int(sc.index[np.argmax(sc.values > sc.max() - 1e-9)])
        t0 = time.time()
        if meth == "M1b_concat":
            C_ = cfg["C_grid"][best]; F = np.c_[TR["E"], TR["Z"]["raw"]]
            m = LogisticRegression(C=C_, max_iter=3000).fit(F, TR["y"], sample_weight=a_tr)
            L = logits(m, np.c_[TE["E"], TE["Z"]["raw"]]); hp = dict(C=C_); info = dict(hp=json.dumps(hp))
        else:
            mode, cands = METHODS[meth]; hp = cands[best]
            H = head_fit(mode, hp, TR["Z"][mode], L_oof, TR["y"], a_tr, TR["Z0"])
            L = H.logits(TE["Z"][mode], L_te)
            loose, tight, _ = S.certify(L_te, TE["Z"][mode], H.W_)
            info = dict(hp=json.dumps(hp), is_zero=H.is_zero_, Wnorm=float(np.linalg.norm(H.W_)), lam_max=H.lam_max_, n_iter=H.n_iter_,
                        conv=H.stop_reason == "prox_grad_residual", cert_tight=float(tight.mean()), cert_loose=float(loose.mean()),
                        changed=float(np.mean(L.argmax(1) != L_te.argmax(1))))
        record(meth, L, info); chosen[meth] = hp
        tim.append(dict(method=meth, final_fit_s=time.time() - t0, inner_fits_s=float(IN[IN.method == meth].seconds.sum())))
    R = pd.DataFrame(res); R.to_csv(os.path.join(args.out, "per_section.csv"), index=False)
    M = R.groupby(["method", "mouse"], as_index=False)[["bacc", "logloss"]].mean(); M.to_csv(os.path.join(args.out, "per_mouse.csv"), index=False)
    pd.DataFrame(tim).to_csv(os.path.join(args.out, "timing.csv"), index=False)
    piv = M.pivot(index="mouse", columns="method", values="bacc"); pr = []
    for ref in ("M0_expr", "M3_rewire_g0"):
        for m in piv.columns:
            if m != ref:
                d = piv[m] - piv[ref]; pr.append(dict(method=m, ref=ref, n_mice=len(d), mean=d.mean(), median=d.median(), n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum())))
    pd.DataFrame(pr).to_csv(os.path.join(args.out, "paired.csv"), index=False)
    # --- M0 与 v45 旧 expr-logistic 对照 (同一测试小鼠; 旧流程按标签过滤后建图, 但表达分类器只看表达)
    if cfg.get("v45_permouse") and os.path.exists(cfg["v45_permouse"]):
        old = pd.read_csv(cfg["v45_permouse"]); old = old[(old.model == "expr-logistic") & (old.variant == "raw")][["mouse", "bAcc"]]
        old["mouse"] = old["mouse"].astype(str)
        cmp_ = M[M.method == "M0_expr"][["mouse", "bacc"]].merge(old, on="mouse", how="left"); cmp_.to_csv(os.path.join(args.out, "m0_vs_v45.csv"), index=False)
    json.dump(dict(config=cfg, fold=fold, train_sections=len(trs), test_sections=len(tes), test_mice=sorted(set(TE["donor"])), classes=KEEP,
                   n_genes=len(genes), n_hvg=int(len(hv)), chosen=chosen, total_seconds=time.time() - T0),
              open(os.path.join(args.out, "fold_info.json"), "w"), indent=1, ensure_ascii=False)
    P("完成")


def weights(y, donor):
    key = pd.Series(list(zip(donor, y))); return 1.0 / key.map(key.value_counts()).values.astype(float)


def bacc(y, pred):
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(y, pred))


def donor_bacc(y, pred, donor, sec):
    """先切片内 bAcc, 再在小鼠内平均, 再对小鼠平均 (与 v45 的统计单位一致)。"""
    df = pd.DataFrame(dict(y=y, p=pred, d=donor, s=sec))
    per_sec = df.groupby(["d", "s"]).apply(lambda g: bacc(g.y.values, g.p.values), include_groups=False)
    return float(per_sec.groupby(level=0).mean().mean())


if __name__ == "__main__":
    main()
