"""
84. 校正类别不平衡后的同配性 —— 不训练, 几分钟
原指标 = 同标签邻居比例 (k=15)。类别越少/越不平衡, 随机连边也会有较高的同标签比例。
校正: adjusted = (h − h_rand) / (1 − h_rand), h_rand = Σ_k p_k² (p_k 为切片内各类占比;
      k 近邻有向图每点出度相同, 随机连边时同类比例的期望即 Σ p_k²)。
对 23 张切片 (DLPFC 12 + 心脏 7 + 全身 4) 重算, 并与 75 的空间增益做 Spearman (总体 / 组织内 / 留一组织)。
输出: 84_adjusted_homophily.csv
"""
import os, sys, glob, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
from scipy.stats import spearmanr

OUT = C.OUT; KD = "/mnt/e/spatial_diff/dataset/kuppe_heart"; PRED = os.path.join(OUT, "preds")
PT = pd.read_csv(os.path.join(OUT, "75_consistency_vs_gain.csv"), dtype={"section": str})


def stats(y, coo=None, purity=None):
    y = np.asarray(y).astype(str)
    if purity is None: purity = C.purity(coo, y)
    h = float(np.mean(purity)); p = pd.Series(y).value_counts(normalize=True).values
    hr = float((p ** 2).sum())
    return h, hr, (h - hr) / (1 - hr), len(p)


rows = []
for s in C.ALL:
    fp = os.path.join(C.FEAT, f"{s}_meta.csv")
    if not os.path.exists(fp): continue
    df = pd.read_csv(fp); df = df[pd.notna(df["layer_guess_reordered"])]
    h, hr, ha, K_ = stats(df["layer_guess_reordered"].values, df[["pxl_row", "pxl_col"]].values.astype(float))
    rows.append(dict(dataset="DLPFC", section=s, homophily=h, random_expect=hr, adjusted=ha, n_classes=K_))
if os.path.isdir(KD):
    import scanpy as sc
    for f_ in sorted(glob.glob(f"{KD}/*.h5ad")):
        ad = sc.read_h5ad(f_); coo = np.asarray(ad.obsm["X_spatial"] if "X_spatial" in ad.obsm else ad.obsm["spatial"], float)
        h, hr, ha, K_ = stats(ad.obs["cell_type_original"].astype(str).values, coo)
        rows.append(dict(dataset="Heart", section=os.path.basename(f_).replace(".h5ad", ""), homophily=h, random_expect=hr, adjusted=ha, n_classes=K_))
for s in ["CTRL_1", "CTRL_2", "LPS_1", "LPS_2"]:
    fp = os.path.join(PRED, f"meta_Subregion_{s}.npz")
    if os.path.exists(fp):
        z = np.load(fp, allow_pickle=True)
        h, hr, ha, K_ = stats(z["yev"], purity=z["purity"])
        rows.append(dict(dataset="Whole-body", section=s, homophily=h, random_expect=hr, adjusted=ha, n_classes=K_))
H = pd.DataFrame(rows).merge(PT[["dataset", "section", "gain"]], on=["dataset", "section"], how="left")
H.to_csv(os.path.join(OUT, "84_adjusted_homophily.csv"), index=False)
print(H.groupby("dataset")[["homophily", "random_expect", "adjusted", "n_classes", "gain"]].mean().round(3).to_string())


def perm(x, y, n=20000):
    r = spearmanr(x, y).correlation; rng = np.random.default_rng(0)
    null = np.array([spearmanr(x, rng.permutation(y)).correlation for _ in range(n)])
    return r, float((np.abs(null) >= abs(r) - 1e-12).mean())


Hg = H.dropna(subset=["gain"])
print(f"\n匹配到增益的切片: {len(Hg)}")
for col in ["homophily", "adjusted"]:
    r, p = perm(Hg[col].values, Hg.gain.values)
    line = f"  {col:10s} 全部 ρ={r:+.2f} (p={p:.4f})"
    for ds in ["DLPFC", "Heart"]:
        sub = Hg[Hg.dataset == ds]
        if len(sub) >= 5: r2, p2 = perm(sub[col].values, sub.gain.values); line += f" | {ds} 内 ρ={r2:+.2f} (p={p2:.2f})"
    for ds in Hg.dataset.unique():
        sub = Hg[Hg.dataset != ds]; r3, p3 = perm(sub[col].values, sub.gain.values); line += f" | 去{ds} ρ={r3:+.2f} (p={p3:.3f})"
    print(line)
print("\n读法: 若校正后三组织的排序不变 (心脏仍最低), 说明心脏的零增益不是 '类别更多/更不平衡' 造成的假象。")
print("[已存] 84_adjusted_homophily.csv")
