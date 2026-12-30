# -*- coding: utf-8 -*-
"""94 号: 全鼠图谱边界分析的空间尺度核查。只重算评估指标, 不重训练。

12 号实验每张切片随机抽取至多 60,000 个可评估点, 在抽样点上建 15 近邻图并计算标签纯度。
抽稀后第 15 个邻居更远, 纯度的空间尺度变大。本脚本固定同一批评估点 (meta_Subregion_*.npz 中的 ev_nodes)
和同一批预测 (preds/pred_Subregion_*), 只改变纯度的邻居集合:
  sub  : 邻居取自抽样点 (原文定义; 应复现 82 号的 30.5% / 74.6%)
  full : 邻居取自该切片的候选点集 (标签有效, 且属于该折训练类别), 候选集由 CAND 决定:
         CAND=all  (默认) 该切片全部点 (约 55–58 万; 原始分辨率)
         CAND=work 06 号的工作集 (每张切片随机 10 万点, 12 号从中再抽 6 万)
  注意: 12 号的 6 万评估点是两层抽样的结果 (全部 → 06 号工作集 10 万 → 6 万), 对全部有效点的抽样率约 0.1。
输出 (outputs/, 文件名带 _{CAND}):
  94_wb_purity_fullres_spots_{CAND}.csv     逐切片: 第 15 邻居距离 (中位数, 四分位), 低纯度占比, 分箱改变比例
  94_wb_purity_fullres_errorconc_{CAND}.csv 逐切片 × 模型 × 种子 × 定义: 低纯度点占比, 错误占比, 边界 / 核心准确率
  94_wb_purity_fullres_bins_{CAND}.csv      逐切片 × 模型 × 种子 × 定义 × 纯度箱: 点数与准确率
  94_wb_purity_{CAND}_<切片>.npz            逐点: ev_nodes, purity_full, purity_sub (供 Fig 1A / Fig 2 作图; r3 起)
  SPOTS_ONLY=1 时只写逐点 npz, 不检查也不写 CSV。
汇总口径同 82 号: 点占比在 4 张切片上平均; 错误占比在切片 × 种子上平均。
只读 h5ad 的 obs (h5py), 不载入表达矩阵。
"""
import os, sys, time
import numpy as np, pandas as pd, h5py
from scipy.spatial import cKDTree

WB = os.environ.get("WB", "/mnt/e/whole_body")
OUT = os.path.join(WB, "outputs"); PRED = os.path.join(OUT, "preds")
H5AD = os.path.join(WB, "data", "GSE248904_All_Samples.h5ad")
SECS = ["CTRL_1", "CTRL_2", "LPS_1", "LPS_2"]
MODELS = ["mlp", "coordmlp", "gcn", "sage", "sage_shuf", "gat", "gate_feat"]
K = 15; PITCH_UM = 36.65
CAND = os.environ.get("CAND", "all"); assert CAND in ("all", "work")
EDGES = [0, 0.5, 0.7, 0.85, 0.95, 1.0001]; BLAB = ["<.5", ".5-.7", ".7-.85", ".85-.95", ">.95"]
FN = {k: f"94_wb_purity_fullres_{k}_{CAND}.csv" for k in ("spots", "errorconc", "bins")}
SPOTS_ONLY = bool(os.environ.get("SPOTS_ONLY"))
for f in ([] if SPOTS_ONLY else FN.values()):
    if os.path.exists(os.path.join(OUT, f)) and not os.environ.get("OVERWRITE"):
        sys.exit(f"{f} 已存在; 不覆盖 (设 OVERWRITE=1 才重写)")
t0 = time.time()


def obs_col(f, name):
    g = f["obs"][name]
    if isinstance(g, h5py.Group):                                   # anndata ≥ 0.8 的分类列
        cats = np.array([c.decode() if isinstance(c, bytes) else str(c) for c in g["categories"][:]], dtype=object)
        codes = g["codes"][:]
        out = np.where(codes >= 0, cats[np.clip(codes, 0, None)], "nan")
        return out.astype(str)
    v = g[:]
    if "categories" in g.attrs:                                     # 旧格式: 类别在 uns 中
        cats = f["uns"][f"{name}_categories"][:]
        cats = np.array([c.decode() if isinstance(c, bytes) else str(c) for c in cats], dtype=object)
        return np.where(v >= 0, cats[np.clip(v, 0, None)], "nan").astype(str)
    return v


with h5py.File(H5AD, "r") as f:
    sample = obs_col(f, "Sample"); subreg = obs_col(f, "Subregion")
    coords = np.column_stack([obs_col(f, "x_scaled_image"), obs_col(f, "y_scaled_image")]).astype(np.float64)
print(f"obs 读入: {len(sample):,} 个点 ({time.time() - t0:.0f} s)", flush=True)
work_idx = np.load(os.path.join(OUT, "06_splits.npz"), allow_pickle=True)["work_idx"]
BAD = ["Other", "nan", "None", "", "Skin_other"]                      # 同 12 号 valid_idx(Subregion)

# 抽样图的尺度: 用全部 work 点的最近邻距离中位数换算微米 (中心距 36.65 µm)
spots_rows, err_rows, bin_rows = [], [], []
for s in SECS:
    m = np.load(os.path.join(PRED, f"meta_Subregion_{s}.npz"), allow_pickle=True)
    ev, yev, pur_sub, classes = m["ev_nodes"], m["yev"], m["purity"], m["classes"].astype(str)
    assert (sample[ev] == s).all(), s
    assert (subreg[ev] == classes[yev]).all(), s                     # ev_nodes 是 obs 的全局下标
    cand = work_idx[sample[work_idx] == s] if CAND == "work" else np.where(sample == s)[0]
    cand = cand[~np.isin(subreg[cand], BAD)]
    cand = cand[np.isin(subreg[cand], classes)]                      # 同 12 号: 只保留训练类别
    assert np.isin(ev, cand).all(), s
    lab_c = subreg[cand]
    tf = cKDTree(coords[cand]); ts = cKDTree(coords[ev])
    d1, _ = tf.query(coords[cand][:20000], k=2); um = PITCH_UM / np.median(d1[:, 1])   # 像素 → µm
    # full: 在全部可评估点中找 15 个邻居 (排除自身)
    df_, nf = tf.query(coords[ev], k=K + 1); df_, nf = df_[:, 1:], nf[:, 1:]
    pur_full = (lab_c[nf] == subreg[ev][:, None]).mean(1)
    # sub: 复现原定义 (应与保存的 purity 一致)
    ds_, ns = ts.query(coords[ev], k=K + 1); ds_, ns = ds_[:, 1:], ns[:, 1:]
    pur_sub2 = (yev[ns] == yev[:, None]).mean(1)
    agree = float(np.mean(np.isclose(pur_sub2, pur_sub)))
    fnz = os.path.join(OUT, f"94_wb_purity_{CAND}_{s}.npz")
    if not os.path.exists(fnz) or os.environ.get("OVERWRITE"):
        np.savez_compressed(fnz, ev_nodes=ev, purity_full=pur_full, purity_sub=pur_sub, yev=yev)
    if SPOTS_ONLY: print(f"{s}: [已存] {os.path.basename(fnz)}"); continue
    low_s, low_f = pur_sub < 0.85, pur_full < 0.85
    q = lambda a: np.percentile(a, [25, 50, 75]) * um
    qs, qf = q(ds_[:, -1]), q(df_[:, -1])
    spots_rows.append(dict(section=s, n_eval=len(ev), n_all_evaluable=len(cand), sampling_frac=len(ev) / len(cand),
                           um_per_unit=um, sub_reproduced=agree,
                           d15_sub_q25=qs[0], d15_sub_med=qs[1], d15_sub_q75=qs[2],
                           d15_full_q25=qf[0], d15_full_med=qf[1], d15_full_q75=qf[2],
                           low_frac_sub=low_s.mean(), low_frac_full=low_f.mean(),
                           frac_low_changed=np.mean(low_s != low_f), frac_sub_low_to_full_high=np.mean(low_s & ~low_f),
                           frac_sub_high_to_full_low=np.mean(~low_s & low_f),
                           frac_bin_changed=np.mean(np.digitize(pur_sub, EDGES) != np.digitize(pur_full, EDGES)),
                           mean_purity_sub=pur_sub.mean(), mean_purity_full=pur_full.mean()))
    print(f"{s}: 评估点 {len(ev):,} / 可评估 {len(cand):,} (抽样率 {len(ev) / len(cand):.3f}); 原纯度复现 {agree:.4f}; "
          f"第 15 邻居中位距离 抽样 {qs[1]:.0f} µm / 全部 {qf[1]:.0f} µm; 低纯度占比 {low_s.mean():.3f} → {low_f.mean():.3f}", flush=True)
    for mdl in MODELS:
        for sd in (0, 1, 2):
            fp = os.path.join(PRED, f"pred_Subregion_{s}_{mdl}_{sd}.npy")
            if not os.path.exists(fp): continue
            p = np.load(fp); err = p != yev
            for name, pur in (("sub", pur_sub), ("full", pur_full)):
                bd = pur < 0.85
                err_rows.append(dict(section=s, model=mdl, seed=sd, definition=name, spot_frac=bd.mean(),
                                     err_frac=err[bd].sum() / max(err.sum(), 1),
                                     acc_boundary=1 - err[bd].mean(), acc_core=1 - err[~bd].mean()))
                for i, lab in enumerate(BLAB):
                    mb = (pur >= EDGES[i]) & (pur < EDGES[i + 1])
                    bin_rows.append(dict(section=s, model=mdl, seed=sd, definition=name, bin=lab, n=int(mb.sum()),
                                         acc=1 - err[mb].mean() if mb.any() else np.nan))

if SPOTS_ONLY: sys.exit(0)
S = pd.DataFrame(spots_rows); E = pd.DataFrame(err_rows); B = pd.DataFrame(bin_rows)
S.to_csv(os.path.join(OUT, FN["spots"]), index=False)
E.to_csv(os.path.join(OUT, FN["errorconc"]), index=False)
B.to_csv(os.path.join(OUT, FN["bins"]), index=False)

print("\n" + "=" * 96); print(f"94 号 (CAND={CAND}): 纯度 < 0.85 的点占比与错误占比 (点占比按切片平均; 错误占比按切片 × 种子平均)"); print("=" * 96)
print(f"  低纯度点占比: 抽样图 {S.low_frac_sub.mean():.3f}  全部可评估点 {S.low_frac_full.mean():.3f}")
print(f"  第 15 邻居距离中位数 (4 张切片平均): 抽样图 {S.d15_sub_med.mean():.0f} µm  全部可评估点 {S.d15_full_med.mean():.0f} µm")
print(f"  低纯度判定改变的点: {S.frac_low_changed.mean():.3f} (抽样低→全分辨率高 {S.frac_sub_low_to_full_high.mean():.3f}; "
      f"抽样高→全分辨率低 {S.frac_sub_high_to_full_low.mean():.3f})")
g = E.groupby(["model", "definition"])[["spot_frac", "err_frac", "acc_boundary", "acc_core"]].mean().unstack("definition")
print(g.round(3).to_string())
bb = B[B.bin == "<.5"].groupby(["model", "definition"]).acc.mean().unstack("definition")
print("\n  最低纯度箱 (<0.5) 准确率 (切片 × 种子平均):"); print(bb.round(3).to_string())
print(f"\n[已存] 94_wb_purity_fullres_*_{CAND}.csv  ({time.time() - t0:.0f} s)")
