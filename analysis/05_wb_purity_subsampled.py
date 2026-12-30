"""
82. 全身图谱边界数字统一重算 —— 只读已存预测, 不训练
早期探索分析使用脚本 10 的结果，仅留出 CTRL_1，采用单一种子和 6 万点子样本。
本脚本汇总抽样图上的 4 折 × 3 种子结果。完整切片邻域的分析见 06_wb_purity_fullsection.py。
做法: 读 12 号实验保存的 preds/pred_Subregion_{切片}_{模型}_{种子}.npy 与 meta_Subregion_{切片}.npz,
      在 4 折 × 3 种子上统一计算:
  1. 边界 (纯度 < 0.85 / < 0.7) 占点比例与错误占比 (每个模型)
  2. 逐纯度桶: 点数、accuracy (= Fig. 3C 口径)、balanced accuracy
  3. 最难桶 (< 0.5) 各模型值 (= Fig. 3E 口径)
  4. 逐桶类别组成 (若 npz 内有类别名)
  5. 逐切片数值 (CTRL_1 单独列出, 用于核对 Fig. 1E 的 66%)
输出: 82_wholebody_bins.csv  82_wholebody_errorconc.csv  82_wholebody_composition.csv
"""
import os, re, glob, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score as BA

OUT = "/mnt/e/whole_body/outputs"; PRED = os.path.join(OUT, "preds")
SAMPLES = ["CTRL_1", "CTRL_2", "LPS_1", "LPS_2"]
EDGES = [0, 0.5, 0.7, 0.85, 0.95, 1.0001]; BLAB = ["<.5", ".5-.7", ".7-.85", ".85-.95", ">.95"]

metas = {}
for s in SAMPLES:
    fp = os.path.join(PRED, f"meta_Subregion_{s}.npz")
    if os.path.exists(fp):
        metas[s] = np.load(fp, allow_pickle=True)
print("meta 文件:", list(metas), "| 键:", list(metas[next(iter(metas))].keys()) if metas else "无")
files = glob.glob(os.path.join(PRED, "pred_Subregion_*_*_*.npy"))
pat = re.compile(r"pred_Subregion_(CTRL_\d|LPS_\d)_(.+)_(\d+)\.npy$")
recs = [pat.search(os.path.basename(f)).groups() for f in files if pat.search(os.path.basename(f))]
models = sorted(set(r[1] for r in recs)); print("模型:", models)

bins_rows, err_rows = [], []
for s, mdl, sd in recs:
    if s not in metas: continue
    z = metas[s]; y = z["yev"]; pur = z["purity"]; p = np.load(os.path.join(PRED, f"pred_Subregion_{s}_{mdl}_{sd}.npy"))
    if len(p) != len(y): continue
    err = p != y
    for th in [0.85, 0.7]:
        bd = pur < th
        err_rows.append(dict(section=s, model=mdl, seed=int(sd), threshold=th, spot_frac=bd.mean(),
                             err_frac=err[bd].sum() / max(err.sum(), 1), acc_boundary=1 - err[bd].mean(), acc_core=1 - err[~bd].mean(),
                             bAcc=BA(y, p)))
    for i, lab in enumerate(BLAB):
        mb = (pur >= EDGES[i]) & (pur < EDGES[i + 1])
        if mb.any():
            bins_rows.append(dict(section=s, model=mdl, seed=int(sd), bin=lab, n=int(mb.sum()), acc=1 - err[mb].mean(),
                                  bacc=BA(y[mb], p[mb]) if len(np.unique(y[mb])) > 1 else np.nan))
B = pd.DataFrame(bins_rows); Er = pd.DataFrame(err_rows)
B.to_csv(os.path.join(OUT, "82_wholebody_bins.csv"), index=False); Er.to_csv(os.path.join(OUT, "82_wholebody_errorconc.csv"), index=False)

pd.set_option("display.width", 200)
print("\n" + "=" * 90); print("1. 边界错误集中度 (4 折 × 3 种子平均; 括号内为 CTRL_1 单张)"); print("=" * 90)
for th in [0.85, 0.7]:
    sub = Er[Er.threshold == th]
    g = sub.groupby("model")[["spot_frac", "err_frac", "acc_core", "acc_boundary", "bAcc"]].mean()
    c1 = sub[sub.section == "CTRL_1"].groupby("model")[["spot_frac", "err_frac"]].mean()
    print(f"\n  纯度 < {th}:")
    for mdl, r in g.iterrows():
        cc = c1.loc[mdl] if mdl in c1.index else None
        print(f"    {mdl:14s} 边界点占比 {r.spot_frac:.3f}  错误占比 {r.err_frac:.3f}  核心 acc {r.acc_core:.3f}  边界 acc {r.acc_boundary:.3f}"
              + (f"   (CTRL_1: {cc.spot_frac:.3f} / {cc.err_frac:.3f})" if cc is not None else ""))
    per = sub[sub.model == "sage"].groupby("section")[["spot_frac", "err_frac"]].mean()
    print("    sage 逐切片:", "; ".join(f"{k} {v.spot_frac:.2f}/{v.err_frac:.2f}" for k, v in per.iterrows()))

print("\n" + "=" * 90); print("2/3. 逐纯度桶 accuracy (= Fig. 3C/E 口径: 先逐 切片×种子 计算, 再平均)"); print("=" * 90)
A = B.groupby(["model", "bin"]).acc.mean().unstack().reindex(columns=BLAB)
Ba = B.groupby(["model", "bin"]).bacc.mean().unstack().reindex(columns=BLAB)
N = B[B.model == models[0]].groupby("bin").n.mean().reindex(BLAB)
print("  每桶平均点数 (每张切片):", "  ".join(f"{k}: {v:.0f}" for k, v in N.items()))
print("\n  accuracy:"); print(A.round(3).to_string())
print("\n  balanced accuracy:"); print(Ba.round(3).to_string())
if "sage" in A.index and "mlp" in A.index:
    print(f"\n  SAGE vs MLP @ .5-.7 = {A.loc['sage', '.5-.7']:.3f} vs {A.loc['mlp', '.5-.7']:.3f};"
          f" 纯核心 >.95 = {A.loc['sage', '>.95']:.3f} vs {A.loc['mlp', '>.95']:.3f};"
          f" 最难桶 <.5: MLP {A.loc['mlp', '<.5']:.3f}, SAGE {A.loc['sage', '<.5']:.3f}")
    gates = [m for m in A.index if m.startswith("gate")]
    if gates: print(f"  门控变体最难桶: " + ", ".join(f"{g} {A.loc[g, '<.5']:.3f}" for g in gates))
    print(f"  SAGE 从核心到最难桶: {A.loc['sage', '>.95']:.3f} → {A.loc['sage', '<.5']:.3f}")

# 4. 类别组成
names = None
for key in ["classes", "class_names", "le_classes", "labels"]:
    if key in metas[next(iter(metas))]:
        names = np.asarray(metas[next(iter(metas))][key]).astype(str); break
comp = []
for s, z in metas.items():
    y = z["yev"]; pur = z["purity"]
    for i, lab in enumerate(BLAB):
        mb = (pur >= EDGES[i]) & (pur < EDGES[i + 1])
        if mb.any():
            vc = pd.Series(y[mb]).value_counts(normalize=True)
            for cls, fr in vc.items():
                comp.append(dict(section=s, bin=lab, cls=(names[cls] if names is not None and int(cls) < len(names) else str(cls)), frac=fr))
CP = pd.DataFrame(comp); CP.to_csv(os.path.join(OUT, "82_wholebody_composition.csv"), index=False)
print("\n4. 各桶占比最高的 5 个亚区 (4 张切片平均)" + ("" if names is not None else " —— npz 中无类别名, 显示编码"))
for lab in BLAB:
    top = CP[CP.bin == lab].groupby("cls").frac.mean().sort_values(ascending=False).head(5)
    print(f"  {lab:8s} " + "; ".join(f"{k} {v:.2f}" for k, v in top.items()))
print("\n[已存] 82_wholebody_bins.csv / 82_wholebody_errorconc.csv / 82_wholebody_composition.csv")
