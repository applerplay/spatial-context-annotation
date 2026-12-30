# -*- coding: utf-8 -*-
"""
105. Fig 5A/C 所用的组织汇总表 (2026-12-02; 只读 97 号结果)
97 号 (仓库 39) 的 97_tissue_summary.csv 对所有组织都按图中单位抽样 (DLPFC 为 12 张切片各自独立);
Fig 5 对 DLPFC 使用两级 bootstrap (先抽供体, 再在供体内抽切片), 其余组织不变。本脚本按图中的单位
(10,000 次, 种子 0) 计算 Fig 5 的均值与 95% 区间, 作为图的数值来源;
97_tissue_summary.csv 保留原样 (按单位抽样)。DLPFC 的供体取自 81_donor_condition_table.csv。
输出: 105_fig5_tissue_summary.csv (OUT_DIR; 已存在则拒绝)
"""
import os, sys
import numpy as np, pandas as pd
OUT = os.environ.get("OUT_DIR", "/mnt/e/whole_body/outputs"); FO = os.path.join(OUT, "105_fig5_tissue_summary.csv")
if os.path.exists(FO): sys.exit(f"{FO} 已存在, 拒绝覆盖")
def boot_ci(x, n=10000, seed=0):                       # 按单位有放回抽样
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return np.percentile(np.random.default_rng(seed).choice(x, (n, len(x)), replace=True).mean(1), [2.5, 97.5])
def hier_boot_ci(x, groups, n=10000, seed=0):          # 与 dlpfc_common.py 相同
    rng = np.random.default_rng(seed); x = np.asarray(x, float); groups = np.asarray(groups)
    ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}; m = np.empty(n)
    for b in range(n):
        m[b] = np.concatenate([x[rng.choice(idx[g], len(idx[g]), replace=True)] for g in rng.choice(ug, len(ug), replace=True)]).mean()
    return np.percentile(m, [2.5, 97.5])
d = pd.read_csv(os.path.join(OUT, "97_label_stats.csv"), dtype={"unit": str, "section": str})
d = d[d.dataset != "Spinal cord (k=15)"].copy(); d["u"] = np.where(d.dataset == "DLPFC", d.section, d.unit)
U = d.groupby(["dataset", "u"], as_index=False)[["gain", "homophily", "adjusted", "LI"]].mean()
donor = pd.read_csv(os.path.join(OUT, "81_donor_condition_table.csv"), dtype={"section": str}).set_index("section").held
rows = []
for k, sub in U.groupby("dataset", sort=False):
    for c in ["gain", "homophily", "adjusted", "LI"]:
        v = sub[c].values
        lo, hi = hier_boot_ci(v, donor.loc[sub.u].values) if k == "DLPFC" else boot_ci(v)
        rows.append(dict(dataset=k, quantity=c, n_units=len(v), unit="section (donors resampled first)" if k == "DLPFC" else "unit",
                         mean=v.mean(), ci95_lo=lo, ci95_hi=hi, n_positive=int((v > 0).sum()) if c == "gain" else np.nan))
R = pd.DataFrame(rows)
g = R[(R.dataset == "DLPFC") & (R.quantity == "gain")].iloc[0]
assert (round(g["mean"], 4), round(g.ci95_lo, 4), round(g.ci95_hi, 4)) == (0.2036, 0.1674, 0.2439), g
T97 = pd.read_csv(os.path.join(OUT, "97_tissue_summary.csv"))
print(T97.head(2).to_string())
R.to_csv(FO, index=False); print(R[R.quantity == "gain"].round(5).to_string(index=False))
