"""
76. 有监督标签迁移基线 + "空间平滑"变体 (需与 dlpfc_common.py 放在同一目录)

问题: (1) 专门的跨样本标签迁移方法能否超过 expr-SAGE?
      (2) 空间结构带来的收益是否跨方法家族成立(而非 GraphSAGE 特有)?
      (3) 若 GraphSAGE 的作用就是"隐式标签平滑", 那么对 expr-SAGE 再做显式平滑应几乎无额外收益。

方法(同一 leave-one-individual-out 协议, 同一 train-only HVG/PCA 特征):
  logistic      : PCA 特征上的多项 logistic 回归 (= Table S2 的 no-graph 基线)
  pca_knn       : PCA 特征上 kNN (k=30, 距离加权)
  harmony_knn   : 训练+测试 PCA 嵌入按切片做 Harmony 整合后 kNN (直推式, 使用无标签测试表达)
  stellar       : STELLAR 官方实现 (Brbić et al., 2022), 训练图/测试图均为 k=15 空间 kNN 图 (直推式)
  expr_sage     : 本文 expr-SAGE (参照)
每个方法两个变体:
  raw           : 模型原始预测
  +smooth       : 测试切片上, 每个 spot 的类别概率 = 自身 + 15 个空间近邻的平均 (不使用测试标签)

STELLAR 需要: git clone https://github.com/snap-stanford/stellar  到 STELLAR_DIR
             且 torch_geometric 的 ClusterData 可用 (需 METIS: pyg-lib 或 torch-sparse)
             不可用时自动跳过并给出提示, 其余方法照常运行。

输出: 76_label_transfer_persection.csv / 76_label_transfer_summary.csv
"""
import os, sys, warnings, types, importlib
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

OUT = C.OUT
SEEDS = [0, 1, 2]
STELLAR_DIR = os.environ.get("STELLAR_DIR", "/mnt/e/whole_body/third_party/stellar")
RUN_STELLAR = os.environ.get("RUN_STELLAR", "1") == "1"

# ---------------- Harmony ----------------
try:
    import harmonypy
    HAVE_HARMONY = True
except Exception:
    HAVE_HARMONY = False
    C.log("  harmonypy 未安装 -> 跳过 harmony_knn  (pip install harmonypy)")


def harmony_embed(Z, batches):
    ho = harmonypy.run_harmony(Z, pd.DataFrame({"batch": batches}), ["batch"], max_iter_harmony=20)
    Zc = np.asarray(ho.Z_corr)
    return Zc if Zc.shape[0] == Z.shape[0] else Zc.T


# ---------------- STELLAR ----------------
STELLAR_MOD = None
if RUN_STELLAR:
    try:
        if not os.path.isdir(STELLAR_DIR):
            raise FileNotFoundError(f"{STELLAR_DIR} 不存在")
        for name in ["datasets", "models", "utils", "STELLAR"]:
            sys.modules.pop(name, None)                   # 避免与同名第三方包冲突
        sys.path.insert(0, STELLAR_DIR)
        STELLAR_MOD = importlib.import_module("STELLAR")
        STELLAR_DS = importlib.import_module("datasets")
        # 闭集设置(num_seed_class=0)下 louvain 聚类只用于新类种子, 不影响预测;
        # 若未安装 louvain, 用全零聚类替代以免报错。
        try:
            import louvain  # noqa
        except Exception:
            def _stub_louvain(adata, *a, **k):
                adata.obs["louvain"] = pd.Categorical(np.zeros(adata.n_obs, int).astype(str))
            import scanpy as _sc
            _sc.tl.louvain = _stub_louvain            # STELLAR 内部 import 的是同一个 scanpy 模块对象
            C.log("  louvain 未安装: 闭集设置下用零聚类替代 (不影响 STELLAR 预测)")
        C.log(f"  STELLAR 已从 {STELLAR_DIR} 导入")
    except Exception as e:
        STELLAR_MOD = None
        C.log(f"  STELLAR 不可用 -> 跳过: {repr(e)[:120]}")
        C.log("     git clone https://github.com/snap-stanford/stellar " + STELLAR_DIR)


def run_stellar(fold, seed):
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    e_tr = C.block_edges(fold["trs_coo"], "real").T                 # (E,2): GraphDataset 内部会 .T
    e_te = C.block_edges([b["coo"] for b in fold["te"]], "real").T
    Xte = np.vstack([b["X"] for b in fold["te"]])
    ds = STELLAR_DS.GraphDataset(fold["Etr"], fold["ytr"], Xte, e_tr, e_te)
    args = types.SimpleNamespace(device=C.device(), epochs=20, lr=1e-3, wd=5e-2,
                                 num_heads=fold["nc"], num_seed_class=0, seed=seed, input_dim=None)
    st = STELLAR_MOD.STELLAR(args, ds)
    st.train()
    _, pred = st.pred()
    pred = np.clip(np.asarray(pred, int), 0, fold["nc"] - 1)
    out = {}; off = 0
    for b in fold["te"]:
        n = len(b["y"]); out[b["section"]] = C.onehot(pred[off:off + n], fold["nc"]); off += n
    return out


# ======================= 主循环 =======================
C.log("=" * 70); C.log("76. 标签迁移基线 ± 空间平滑 (leave-one-individual-out)"); C.log("=" * 70)
DATA, have = C.load_dlpfc(with_uni=False)
rows = []


def record(method, seed, fold, probs_by_sec):
    for b in fold["te"]:
        P = probs_by_sec[b["section"]]
        for variant, PP in [("raw", P), ("+smooth", C.spatial_smooth(P, b["coo"]))]:
            ev = C.eval_section(b["y"], PP.argmax(1), b["pur"])
            rows.append(dict(method=method, variant=variant, seed=seed, held=fold["held"],
                             section=b["section"], **ev))


for held in C.SUBJECTS:
    f = C.build_fold(DATA, have, held)
    # logistic
    clf = LogisticRegression(max_iter=2000).fit(f["Etr"], f["ytr"])
    record("logistic", -1, f, {b["section"]: clf.predict_proba(b["X"]) for b in f["te"]})
    # PCA-kNN
    knn = KNeighborsClassifier(n_neighbors=30, weights="distance").fit(f["Etr"], f["ytr"])
    record("pca_knn", -1, f, {b["section"]: knn.predict_proba(b["X"]) for b in f["te"]})
    # Harmony-kNN
    if HAVE_HARMONY:
        Z = np.vstack([f["Etr"]] + [b["X"] for b in f["te"]])
        batches = np.concatenate([f["sec_tr"]] + [[b["section"]] * len(b["y"]) for b in f["te"]])
        Zc = harmony_embed(Z, batches)
        ntr = len(f["ytr"])
        knn_h = KNeighborsClassifier(n_neighbors=30, weights="distance").fit(Zc[:ntr], f["ytr"])
        probs = {}; off = ntr
        for b in f["te"]:
            n = len(b["y"]); probs[b["section"]] = knn_h.predict_proba(Zc[off:off + n]); off += n
        record("harmony_knn", -1, f, probs)
    for sd in SEEDS:
        m = C.train_sage(f["Etr"], f["trs_coo"], f["ytr"], f["nc"], sd, "real")
        record("expr_sage", sd, f, {b["section"]: C.sage_proba(m, b["X"], b["coo"]) for b in f["te"]})
        if STELLAR_MOD is not None:
            try:
                record("stellar", sd, f, run_stellar(f, sd))
            except Exception as e:
                C.log(f"  STELLAR 运行失败(折 {held}, seed {sd}): {repr(e)[:150]}")
                C.log("     若报 METIS/ClusterData 相关错误: pip install pyg-lib -f "
                      "https://data.pyg.org/whl/torch-2.4.0+cu121.html")
                STELLAR_MOD = None
    C.log(f"  留 {held} 完成")

R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "76_label_transfer_persection.csv"), index=False)

# ======================= 汇总与检验 =======================
S = R.groupby(["method", "variant", "held", "section"], as_index=False)[["bAcc", "acc_boundary", "acc_core"]].mean()
ORDER = [m for m in ["logistic", "pca_knn", "harmony_knn", "stellar", "expr_sage"] if m in S.method.unique()]
summ = []
ref = S[(S.method == "expr_sage") & (S.variant == "raw")].set_index("section")
print("\n" + "=" * 104)
print(f"{'method':14s}{'variant':9s}{'bAcc (切片均值±sd)':>22s}{'边界<.5':>10s}{'核心>.95':>10s}"
      f"{'Δsmooth':>10s}{'p(Δsmooth)':>12s}{'vs expr-SAGE':>14s}{'p':>9s}")
print("=" * 104)
for m in ORDER:
    raw = S[(S.method == m) & (S.variant == "raw")].set_index("section")
    smo = S[(S.method == m) & (S.variant == "+smooth")].set_index("section")
    secs = raw.index.intersection(smo.index).intersection(ref.index)
    d_sm = (smo.loc[secs, "bAcc"] - raw.loc[secs, "bAcc"]).values
    st_sm = C.paired_summary(d_sm, groups=raw.loc[secs, "held"].values)
    for variant, T in [("raw", raw), ("+smooth", smo)]:
        d_ref = (T.loc[secs, "bAcc"] - ref.loc[secs, "bAcc"]).values
        st_ref = C.paired_summary(d_ref, groups=T.loc[secs, "held"].values) if not (m == "expr_sage" and variant == "raw") else None
        row = dict(method=m, variant=variant, bAcc_mean=T.loc[secs, "bAcc"].mean(), bAcc_sd=T.loc[secs, "bAcc"].std(),
                   acc_boundary=T.loc[secs, "acc_boundary"].mean(), acc_core=T.loc[secs, "acc_core"].mean(),
                   delta_smooth=st_sm["mean_diff"] if variant == "+smooth" else np.nan,
                   delta_smooth_ci=f"[{st_sm['ci95_lo']:+.3f},{st_sm['ci95_hi']:+.3f}]" if variant == "+smooth" else "",
                   p_smooth_wilcoxon=st_sm["p_wilcoxon"] if variant == "+smooth" else np.nan,
                   smooth_groups_positive=st_sm["groups_positive"] if variant == "+smooth" else "",
                   vs_exprsage=st_ref["mean_diff"] if st_ref else np.nan,
                   vs_exprsage_ci=f"[{st_ref['ci95_lo']:+.3f},{st_ref['ci95_hi']:+.3f}]" if st_ref else "",
                   p_vs_exprsage=st_ref["p_wilcoxon"] if st_ref else np.nan, n_sections=len(secs))
        summ.append(row)
        ds = f"{row['delta_smooth']:+.3f}" if variant == "+smooth" else ""
        ps = f"{row['p_smooth_wilcoxon']:.4f}" if variant == "+smooth" else ""
        vr = f"{row['vs_exprsage']:+.3f}" if st_ref else "(参照)"
        pr = f"{row['p_vs_exprsage']:.4f}" if st_ref else ""
        ba_s = "{:.3f}±{:.3f}".format(row["bAcc_mean"], row["bAcc_sd"])
        print(f"{m:14s}{variant:9s}{ba_s:>22s}"
              f"{row['acc_boundary']:>10.3f}{row['acc_core']:>10.3f}{ds:>10s}{ps:>12s}{vr:>14s}{pr:>9s}")
SU = pd.DataFrame(summ)
SU.to_csv(os.path.join(OUT, "76_label_transfer_summary.csv"), index=False)

# ======================= 判读 =======================
print("\n" + "=" * 70); print("判读"); print("=" * 70)
es = SU[(SU.method == "expr_sage") & (SU.variant == "raw")]["bAcc_mean"].iloc[0]
es_sm = SU[(SU.method == "expr_sage") & (SU.variant == "+smooth")]
others = SU[(SU.method != "expr_sage") & (SU.variant == "raw")]
best = others.sort_values("bAcc_mean").iloc[-1]
print(f"  expr-SAGE = {es:.3f};  最强非空间迁移方法 = {best['method']} {best['bAcc_mean']:.3f} "
      f"(Δ={best['vs_exprsage']:+.3f}, p={best['p_vs_exprsage']:.4f})")
if best["vs_exprsage"] > 0 and best["p_vs_exprsage"] < 0.05:
    print("  !!! 有迁移方法显著超过 expr-SAGE —— 需如实写入 Table 1, 并调整 3.4 节表述")
else:
    print("  没有迁移方法显著超过 expr-SAGE -> 与'关键在空间结构、而非方法'一致")
gains = SU[(SU.variant == "+smooth") & (SU.method != "expr_sage")][["method", "delta_smooth", "p_smooth_wilcoxon"]]
print("  非图方法加空间平滑的增益: " + "; ".join(f"{r.method} {r.delta_smooth:+.3f} (p={r.p_smooth_wilcoxon:.4f})"
                                        for r in gains.itertuples()))
if len(es_sm):
    print(f"  expr-SAGE 再加显式平滑: {es_sm['delta_smooth'].iloc[0]:+.3f} (p={es_sm['p_smooth_wilcoxon'].iloc[0]:.4f})")
    print("  若非图方法获得明显增益而 expr-SAGE 几乎没有 -> 图聚合本身就在做这种平滑 (支持'隐式标签平滑'机制)")
print("\n[已存] 76_label_transfer_persection.csv / 76_label_transfer_summary.csv")
