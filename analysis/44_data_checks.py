# -*- coding: utf-8 -*-
"""
99. 数据核查记录 (2026-11-30 添加; 只读, 几秒)
 A. 肾脏 NCBI599 与 NCBI714 是否为完全重复: 比较 32 号 (原 39 号) 缓存的逐点坐标、梯度、表达 (各自的 2,000 个 HVG 列)
    与 UNI2-h 特征 (kidney_uni/<sample>_data.npz 与 _uni.npy), 报告形状、是否逐元素完全相同与最大绝对差。
 B. 心脏 (Kuppe 2022) 输入的尺度: 每个 h5ad 的 .X 是否已是 1e4 总数归一 + log1p
    (逐点 expm1(X) 的行和应为 10,000; 同时报告是否为整数计数)。
输出 (OUT_DIR; 已存在则加时间戳): 99_kidney_duplicate_check.csv、99_heart_input_scale.csv
运行: python 99_data_checks.py   (numpy / pandas / h5py)
"""
import os, glob, time
import numpy as np, pandas as pd

OUT = os.environ.get("OUT_DIR", "/mnt/e/whole_body/outputs")
KD = os.environ.get("KD_DIR", "/mnt/e/spatial_diff/dataset/kuppe_heart")
KU = os.path.join(OUT, "kidney_uni")
def out_path(name):
    p = os.path.join(OUT, name)
    if os.path.exists(p): p = p.replace(".csv", f"_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    return p

# A. 肾脏
a = np.load(os.path.join(KU, "NCBI599_data.npz")); b = np.load(os.path.join(KU, "NCBI714_data.npz"))
arrs = {k: (a[k], b[k]) for k in a.files}
arrs["uni"] = (np.load(os.path.join(KU, "NCBI599_uni.npy")), np.load(os.path.join(KU, "NCBI714_uni.npy")))
rows = []
for k, (x, y) in arrs.items():
    same_shape = x.shape == y.shape
    rows.append(dict(array=k, shape_NCBI599=str(x.shape), shape_NCBI714=str(y.shape), identical=bool(same_shape and np.array_equal(x, y)),
                     max_abs_diff=float(np.abs(x.astype(float) - y.astype(float)).max()) if same_shape else np.nan))
K = pd.DataFrame(rows); K.to_csv(out_path("99_kidney_duplicate_check.csv"), index=False)
print("A. 肾脏 NCBI599 vs NCBI714\n" + K.to_string(index=False))

# B. 心脏
import h5py
rows = []
for f in sorted(glob.glob(os.path.join(KD, "*.h5ad"))):
    with h5py.File(f, "r") as h:
        X = h["X"]
        if isinstance(X, h5py.Group):
            data, ptr = X["data"][:], X["indptr"][:]
            rs = np.add.reduceat(np.expm1(data.astype(np.float64)), ptr[:-1]) if len(data) else np.zeros(len(ptr) - 1)
            rs[np.diff(ptr) == 0] = 0
            sample = data[: min(len(data), 1_000_000)]
        else:
            M = X[:]; rs = np.expm1(M.astype(np.float64)).sum(1); sample = M.ravel()[:1_000_000]
        rows.append(dict(section=os.path.basename(f).replace(".h5ad", ""), n_spots=len(rs), expm1_rowsum_min=float(rs.min()),
                         expm1_rowsum_median=float(np.median(rs)), expm1_rowsum_max=float(rs.max()),
                         share_integer_values=float(np.isclose(sample, np.round(sample)).mean()), max_value=float(sample.max())))
Hh = pd.DataFrame(rows); Hh.to_csv(out_path("99_heart_input_scale.csv"), index=False)
print("\nB. 心脏 .X 尺度 (expm1 行和 = 10,000 表示 1e4 归一 + log1p)\n" + Hh.round(4).to_string(index=False))
