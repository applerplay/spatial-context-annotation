"""
87. 空间增益的机制: "平滑" 还是 "上下文"? —— 只用 logistic 回归, CPU 即可, 约 10–20 分钟
背景: 一种解释是 "邻居同标签 → 聚合把每个点拉向邻域共识 (隐式标签平滑)"。
      但脊髓 (85) 中 K=8 时约 61% 的点只有不到一半邻居同标签, 标签层面的空间平滑反而降低 0.13–0.20,
      GraphSAGE 却有 +0.17 的增益。GraphSAGE 每层是  W1·x_i + W2·mean(x_邻居): 自身与邻居分开加权 (上下文),
      而不是把自身与邻居平均 (平滑)。
检验: 在同一套按个体留出的折、同一个训练集拟合的 PCA(100) 空间里, 用 logistic 回归比较四种特征:
      self    = x_i                                (无空间信息, 即 expr-logistic)
      smooth  = mean(x_i, 邻居)                    (平滑: 含中心点的邻域平均)
      nbr     = mean(邻居)                          (只看邻居)
      context = [x_i , mean(邻居)]                  (上下文: 自身与邻居分开, 对应 SAGEConv 的线性部分)
预测: 若机制是平滑, smooth ≈ context; 若机制是上下文, 在异配但有规律的组织 (脊髓) 中 context ≫ smooth,
      在高度同配的组织 (DLPFC) 中两者接近。
数据: DLPFC (留一个体, 3 折, k = 15) 与小鼠脊髓 (按小鼠分 10 折, 与 85 相同, k = 8; 另报 k = 15)。
运行: python 87_context_vs_smoothing.py 2>&1 | tee 87_log.txt      (ALS_DIR 同 85; ONLY=dlpfc 或 ONLY=spinal 只跑一个)
输出: 87_context_persection.csv  87_context_summary.csv
"""
import os, sys, re, glob, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import balanced_accuracy_score as BA

OUT = C.OUT; ONLY = os.environ.get("ONLY", "")
ALS = os.environ.get("ALS_DIR", "/mnt/e/spatial_diff/dataset/als_st_mouse")
FEATS = ["self", "smooth", "nbr", "context"]


def nbr_idx(coo, k):
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(coo))).fit(coo)
    _, idx = nn.kneighbors(coo); return idx          # 第 0 列是自身


def feats(X, coo, k):
    idx = nbr_idx(coo, k); nb = X[idx[:, 1:]].mean(1)
    return dict(self=X, smooth=X[idx].mean(1), nbr=nb, context=np.hstack([X, nb]))


def run_dataset(name, DATA, unit_of, folds, k):
    """DATA[s] = dict(expr=csr log1p, y, coo); folds = list of test-section lists"""
    rows = []
    for fi, tes in enumerate(folds):
        trs = [s for s in DATA if s not in tes]
        Xtr = sp.vstack([DATA[s]["expr"] for s in trs]).tocsr(); hv = C.hvg_idx(Xtr)
        Etr = Xtr[:, hv].toarray(); scl = StandardScaler().fit(Etr); pca = PCA(100, random_state=C.SEED).fit(scl.transform(Etr))
        Pj = lambda X: pca.transform(scl.transform(X)).astype(np.float32)
        le = LabelEncoder().fit(np.concatenate([DATA[s]["y"] for s in trs]))
        Ftr = {f: [] for f in FEATS}; ytr = []
        for s in trs:
            F = feats(Pj(DATA[s]["expr"][:, hv].toarray()), DATA[s]["coo"], k)
            for f in FEATS: Ftr[f].append(F[f])
            ytr.append(le.transform(DATA[s]["y"]))
        ytr = np.concatenate(ytr)
        clfs = {}
        for f in FEATS:
            Z = np.vstack(Ftr[f]); zs = StandardScaler().fit(Z)
            clfs[f] = (zs, LogisticRegression(max_iter=3000).fit(zs.transform(Z), ytr))
        for s in tes:
            d = DATA[s]; ke = np.isin(d["y"], le.classes_)
            F = feats(Pj(d["expr"][:, hv].toarray()[ke]), d["coo"][ke], k); y = le.transform(d["y"][ke])
            for f in FEATS:
                zs, clf = clfs[f]; pred = clf.predict(zs.transform(F[f]))
                rows.append(dict(dataset=name, k=k, section=s, unit=unit_of[s], feature=f, bAcc=BA(y, pred)))
        C.log(f"  {name} k={k}: 折 {fi + 1}/{len(folds)} 完成")
    return pd.DataFrame(rows)


ALLR = []
# ======================= DLPFC =======================
if ONLY in ("", "dlpfc"):
    D, have = C.load_dlpfc()
    folds = [[s for s in C.SUBJECTS[sj] if s in D] for sj in C.SUBJECTS]
    ALLR.append(run_dataset("DLPFC", D, C.SEC2SUBJ, folds, 15))
    del D

# ======================= 小鼠脊髓 (与 85 主设置相同的读取与筛选) =======================
if ONLY in ("", "spinal"):
    allf = [f for f in glob.glob(os.path.join(ALS, "**", "*"), recursive=True)
            if os.path.isfile(f) and "__MACOSX" not in f and not os.path.basename(f).startswith("._")]
    meta = pd.read_csv(next(f for f in allf if os.path.basename(f) == "mouse_sample_names_sra.tsv"), sep="\t", dtype=str)
    meta["genotype"] = meta["breed"].map(lambda b: "ATG7" if "ATG7" in b else ("G93A" if "G93A" in b else "WT"))
    meta["mouse"] = meta["isolate"].astype(str); meta["arr_id"] = meta["sample_name"].str.replace(r"_\d+$", "", regex=True)
    cnt = {re.sub(r"_stdata_aligned_counts_IDs\.txt$", "", os.path.basename(f)): f for f in allf if f.endswith("_stdata_aligned_counts_IDs.txt")}
    ann = {re.sub(r"\.tsv\.annotations\.tsv$", "", os.path.basename(f)): f for f in allf if f.endswith(".annotations.tsv")}
    KEEP = {"Cent_Can", "Dors_Edge", "Dors_Horn", "Dors_Med_White", "Lat_Edge", "Med_Grey", "Med_Lat_White",
            "Vent_Edge", "Vent_Horn", "Vent_Lat_White", "Vent_Med_White"}          # 85 主分析保留的 11 类
    S = {}
    for _, r in meta.iterrows():
        s = r["sample_name"]
        if s not in cnt or r["arr_id"] not in ann: continue
        X = pd.read_csv(cnt[s], sep="\t", index_col=0); X = X.loc[~X.index.duplicated()].T
        xy = np.array([[float(v) for v in str(c).split("_")[:2]] for c in X.index])
        a = pd.read_csv(ann[r["arr_id"]], sep="\t"); lc = [c for c in a.columns if c not in ("Slide", "Array", "xPos", "yPos")]
        M = a[lc].values; alab = np.where(M.sum(1) == 1, np.array(lc, dtype=object)[M.argmax(1)], "Undefined")
        dd, ii = NearestNeighbors(n_neighbors=1).fit(a[["xPos", "yPos"]].values).kneighbors(xy)
        lab = np.where(dd[:, 0] < 0.1, alab[ii[:, 0]], "Undefined").astype(object)
        keep = np.isin(lab, list(KEEP)) & (X.values.sum(1) >= 100)
        if keep.sum() < 30: continue
        S[s] = dict(X=X.iloc[keep], y=lab[keep], coo=xy[keep], mouse=r["mouse"], genotype=r["genotype"], age=r["age"])
    import scanpy as sc, anndata as adlib
    genes = sorted(set.intersection(*[set(d["X"].columns) for d in S.values()]))
    for s, d in S.items():
        a_ = adlib.AnnData(X=sp.csr_matrix(d["X"][genes].values.astype(np.float32))); sc.pp.normalize_total(a_, target_sum=1e4); sc.pp.log1p(a_)
        d["expr"] = a_.X.tocsr(); del d["X"]
    C.log(f"脊髓: {len(S)} 张切片, {len({d['mouse'] for d in S.values()})} 只小鼠, 共同基因 {len(genes)}")
    mice = pd.DataFrame([(d["mouse"], d["genotype"], d["age"]) for d in S.values()], columns=["mouse", "genotype", "age"]) \
        .drop_duplicates("mouse").sort_values(["genotype", "age", "mouse"]).reset_index(drop=True)
    fold_of = dict(zip(mice.mouse, np.arange(len(mice)) % 10))           # 与 85 完全相同的分折
    folds = [[s for s, d in S.items() if fold_of[d["mouse"]] == f] for f in range(10)]
    unit = {s: d["mouse"] for s, d in S.items()}
    for k in (8, 15):
        ALLR.append(run_dataset("Spinal cord", S, unit, folds, k))

R = pd.concat(ALLR, ignore_index=True); R.to_csv(os.path.join(OUT, "87_context_persection.csv"), index=False)

# ======================= 汇总 (单位 = 个体: DLPFC 供体 / 脊髓小鼠) =======================
print("\n" + "=" * 100); print("logistic 回归, 不同空间特征的跨个体 balanced accuracy (先切片内, 再个体内平均)"); print("=" * 100)
summ = []
for (ds, k), sub in R.groupby(["dataset", "k"]):
    U = sub.groupby(["unit", "feature"]).bAcc.mean().unstack()
    Sx = sub.groupby(["section", "feature"]).bAcc.mean().unstack()
    print(f"\n  {ds} (k = {k}; {U.shape[0]} 个个体, {Sx.shape[0]} 张切片)")
    print("   " + "  ".join(f"{f}={U[f].mean():.3f}" for f in FEATS))
    for a, b in [("smooth", "self"), ("context", "self"), ("context", "smooth"), ("nbr", "self")]:
        d = (U[a] - U[b]).values; s = C.paired_summary(d); ds_ = (Sx[a] - Sx[b]).values
        line = (f"    {a:8s} − {b:7s} Δ = {s['mean_diff']:+.3f} [{s['ci95_lo']:+.3f}, {s['ci95_hi']:+.3f}]  "
                f"个体正向 {s['n_positive']}/{s['n']}  Wilcoxon p = {s['p_wilcoxon']:.2g}   |  切片层面 Δ = {ds_.mean():+.3f}, 正向 {(ds_ > 0).sum()}/{len(ds_)}")
        print(line)
        summ.append(dict(dataset=ds, k=k, comparison=f"{a} - {b}", n_units=s["n"], mean_diff=s["mean_diff"], ci_lo=s["ci95_lo"],
                         ci_hi=s["ci95_hi"], units_positive=s["n_positive"], p_wilcoxon=s["p_wilcoxon"],
                         section_mean=float(ds_.mean()), sections_positive=f"{(ds_ > 0).sum()}/{len(ds_)}"))
pd.DataFrame(summ).to_csv(os.path.join(OUT, "87_context_summary.csv"), index=False)
print("\n读法: DLPFC 的 3 个供体无法给出显著性 (最小 p = 0.25), 以切片层面方向与幅度为参考。")
print("[已存] 87_context_persection.csv / 87_context_summary.csv")
