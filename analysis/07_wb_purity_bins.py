# -*- coding: utf-8 -*-
"""94b 号: 为 S10 Table 生成两种邻域定义下的逐纯度箱表 (点数、准确率、balanced accuracy、类别组成)。
输入: 94 号的逐点纯度 outputs/94_wb_purity_all_<切片>.npz (ev_nodes, yev, purity_full, purity_sub),
      12 号的预测 outputs/preds/pred_Subregion_<切片>_<模型>_<种子>.npy, meta_Subregion_<切片>.npz (classes)
口径同 82 号: 先逐 切片 × 种子 计算, 再平均; 每箱点数按切片平均。
与 82 号的一处不同: 类别组成用每张切片自己的类别表解码 (82 号用第一张切片的类别表解码所有切片)。
输出: outputs/94b_wb_bins_bacc.csv, outputs/94b_wb_composition.csv
"""
import os, sys
import numpy as np, pandas as pd

WB = os.environ.get("WB", "/mnt/e/whole_body"); OUT = os.path.join(WB, "outputs"); PRED = os.path.join(OUT, "preds")
def BA(y, p):
    """balanced accuracy, 与 sklearn 默认一致: 对 y 中出现的类别取召回率的平均"""
    return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))


SECS = ["CTRL_1", "CTRL_2", "LPS_1", "LPS_2"]
MODELS = ["mlp", "coordmlp", "gcn", "sage", "sage_shuf", "gat", "gate_feat"]
EDGES = [0, 0.5, 0.7, 0.85, 0.95, 1.0001]; BLAB = ["<.5", ".5-.7", ".7-.85", ".85-.95", ">.95"]
for f in ["94b_wb_bins_bacc.csv", "94b_wb_composition.csv"]:
    if os.path.exists(os.path.join(OUT, f)): sys.exit(f"{f} 已存在; 不覆盖")
rows, comp = [], []
for s in SECS:
    z = np.load(os.path.join(OUT, f"94_wb_purity_all_{s}.npz"))
    m = np.load(os.path.join(PRED, f"meta_Subregion_{s}.npz"), allow_pickle=True)
    assert (z["ev_nodes"] == m["ev_nodes"]).all(); y = m["yev"]; names = m["classes"].astype(str)
    for dfn in ("full", "sub"):
        pur = z[f"purity_{dfn}"]
        for i, lab in enumerate(BLAB):
            mb = (pur >= EDGES[i]) & (pur < EDGES[i + 1])
            for c, fr in pd.Series(names[y[mb]]).value_counts(normalize=True).items():
                comp.append(dict(definition=dfn, section=s, bin=lab, cls=c, frac=fr))
        for mdl in MODELS:
            for sd in (0, 1, 2):
                p = np.load(os.path.join(PRED, f"pred_Subregion_{s}_{mdl}_{sd}.npy"))
                for i, lab in enumerate(BLAB):
                    mb = (pur >= EDGES[i]) & (pur < EDGES[i + 1])
                    if mb.any():
                        rows.append(dict(definition=dfn, section=s, model=mdl, seed=sd, bin=lab, n=int(mb.sum()),
                                         acc=float((p[mb] == y[mb]).mean()),
                                         bacc=BA(y[mb], p[mb]) if len(np.unique(y[mb])) > 1 else np.nan))
B = pd.DataFrame(rows); C = pd.DataFrame(comp)
B.to_csv(os.path.join(OUT, "94b_wb_bins_bacc.csv"), index=False); C.to_csv(os.path.join(OUT, "94b_wb_composition.csv"), index=False)
pd.set_option("display.width", 200)
for dfn in ("full", "sub"):
    b = B[B.definition == dfn]
    print(f"\n===== 定义 = {dfn} =====")
    print("每箱点数 (每张切片平均):", b[(b.model == "mlp") & (b.seed == 0)].groupby("bin").n.mean().reindex(BLAB).round(0).to_dict())
    print("accuracy:"); print(b.groupby(["model", "bin"]).acc.mean().unstack()[BLAB].round(3).to_string())
    print("balanced accuracy:"); print(b.groupby(["model", "bin"]).bacc.mean().unstack()[BLAB].round(3).to_string())
    for lab in BLAB:
        top = C[(C.definition == dfn) & (C.bin == lab)].groupby("cls").frac.sum().div(len(SECS)).sort_values(ascending=False).head(3)
        print(f"  {lab:8s} " + "; ".join(f"{k} {v:.2f}" for k, v in top.items()))
print("\n[已存] 94b_wb_bins_bacc.csv, 94b_wb_composition.csv")
