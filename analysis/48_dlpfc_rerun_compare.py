# -*- coding: utf-8 -*-
"""
103. 比较 102 号重跑 (当前 dlpfc_common) 与 09-30 原结果 (旧版 dlpfc_common) 的 75 / 76 / 76b / 77 号输出 (只读 CSV)
  - 逐表按键列 (非数值列 + seed 等标识列) 对齐, 每个数值列给出 新 − 原 的差值;
  - 汇总: 每个文件、每列的最大绝对差, 以及稿件引用的量 (77 号各方法 bAcc 均值与对 expr-SAGE 的差; 75 号 DLPFC 八项比较的
    均值差、95% CI、Holm p、正向切片数) 的新旧对照。
输出 (OUT_DIR): 103_v8_rerun_diff_long.csv、103_v8_rerun_summary.csv、103_v8_rerun_key_quantities.csv、103_v8_rerun_log.txt (已存在则拒绝)
用法: OUT_DIR=<outputs> RERUN_DIR=<outputs>/rerun_102 python 103_compare_v8_rerun.py   (只需 pandas / numpy)
"""
import os, sys
import numpy as np, pandas as pd
OUT = os.environ.get("OUT_DIR", "/mnt/e/whole_body/outputs"); RR = os.environ.get("RERUN_DIR", os.path.join(OUT, "rerun_102"))
names = ["103_v8_rerun_diff_long.csv", "103_v8_rerun_summary.csv", "103_v8_rerun_key_quantities.csv", "103_v8_rerun_log.txt"]
if any(os.path.exists(os.path.join(OUT, n)) for n in names): sys.exit("输出已存在, 拒绝覆盖")
FILES = {"76_label_transfer_persection.csv": ["method", "variant", "seed", "held", "section"],
         "76_label_transfer_summary.csv": ["method", "variant"],
         "76b_scanvi_persection.csv": ["method", "variant", "seed", "held", "section"],
         "75_dlpfc_persection.csv": ["held", "section", "seed", "cond"],
         "75_significance.csv": ["dataset", "comparison"],
         "75_consistency_vs_gain.csv": ["dataset", "section"],
         "77_baselines_final.csv": ["method", "variant"],
         "77_consistency_variants.csv": None}
L = []; P = lambda *a: (print(*a), L.append(" ".join(map(str, a))))
rd = lambda d, f: pd.read_csv(os.path.join(d, f), dtype={"section": str, "held": str})
long, summ = [], []
for f, key in FILES.items():
    if not os.path.exists(os.path.join(RR, f)): sys.exit(f"重跑目录中没有 {f}")            # 12-02: 必需表缺失即报错
    A, B = rd(OUT, f), rd(RR, f)
    if key is None: key = [c for c in A.columns if not pd.api.types.is_numeric_dtype(A[c])]
    num = [c for c in A.columns if c not in key and pd.api.types.is_numeric_dtype(A[c]) and c in B.columns]
    assert not A.duplicated(key).any() and not B.duplicated(key).any(), f"{f}: 键不唯一"
    M = A.merge(B, on=key, how="outer", suffixes=("_old", "_new"), indicator=True, validate="one_to_one")
    only = M._merge.value_counts().to_dict()
    P(f"\n{f}: 原 {len(A)} 行, 新 {len(B)} 行; 对齐 {only.get('both', 0)}, 仅原 {only.get('left_only', 0)}, 仅新 {only.get('right_only', 0)}")
    assert set(M._merge) == {"both"}, f"{f}: 有单边记录 {only}"
    new_cols = sorted(set(B.columns) - set(A.columns)); gone = sorted(set(A.columns) - set(B.columns))
    if new_cols or gone: P(f"  新增列 {new_cols}; 原有而新表没有的列 {gone}")
    for c in num:
        dlt = M[c + "_new"] - M[c + "_old"]
        for (_, r), dv in zip(M.iterrows(), dlt):
            long.append(dict(file=f, key="|".join(str(r[k]) for k in key), column=c, old=r[c + "_old"], new=r[c + "_new"], diff=dv))
        na_o, na_n = M[c + "_old"].isna(), M[c + "_new"].isna(); n_mask = int((na_o != na_n).sum())     # 缺失位置先单独比较
        ad = dlt.abs()
        summ.append(dict(file=f, column=c, n=int(ad.notna().sum()), missing_mismatch=n_mask, max_abs_diff=ad.max(), mean_abs_diff=ad.mean(),
                         identical=bool(n_mask == 0 and (ad.dropna() == 0).all())))
        P(f"  {c:28s} 最大 |差| {ad.max():.3g}   平均 |差| {ad.mean():.3g}")
pd.DataFrame(long).to_csv(os.path.join(OUT, names[0]), index=False)
pd.DataFrame(summ).to_csv(os.path.join(OUT, names[1]), index=False)
# 稿件引用的量
K = []
if os.path.exists(os.path.join(RR, "77_baselines_final.csv")):
    A, B = rd(OUT, "77_baselines_final.csv").set_index(["method", "variant"]), rd(RR, "77_baselines_final.csv").set_index(["method", "variant"])
    for ix in A.index.intersection(B.index):
        for c in ["bAcc_mean", "bAcc_sd", "vs_sage", "vs_lo", "vs_hi", "p_vs", "vs_pos"]:
            if c in A.columns: K.append(dict(source="77_baselines_final", item=f"{ix[0]} {ix[1]}", quantity=c, old=A.loc[ix, c], new=B.loc[ix, c]))
if os.path.exists(os.path.join(RR, "75_significance.csv")):
    A, B = rd(OUT, "75_significance.csv"), rd(RR, "75_significance.csv")
    A, B = A[A.dataset == "DLPFC"].set_index("comparison"), B[B.dataset == "DLPFC"].set_index("comparison")
    for ix in A.index.intersection(B.index):
        for c in ["mean_diff", "ci95_lo", "ci95_hi", "n_positive", "groups_positive", "p_wilcoxon_holm"]:
            K.append(dict(source="75_significance (DLPFC)", item=ix, quantity=c, old=A.loc[ix, c], new=B.loc[ix, c]))
KQ = pd.DataFrame(K)
if len(KQ):
    num = pd.to_numeric(KQ.new, errors="coerce") - pd.to_numeric(KQ.old, errors="coerce"); KQ["diff"] = num
    KQ.to_csv(os.path.join(OUT, names[2]), index=False)
    P("\n稿件引用的量 (新 − 原):")
    for _, r in KQ.iterrows():
        P(f"  {r.source:26s} {str(r['item'])[:34]:34s} {r.quantity:16s} 原 {r.old!s:>12.12} 新 {r.new!s:>12.12} 差 {r['diff']:+.4f}" if pd.notna(r["diff"])
          else f"  {r.source:26s} {str(r['item'])[:34]:34s} {r.quantity:16s} 原 {r.old} 新 {r.new}")
open(os.path.join(OUT, names[3]), "w", encoding="utf-8").write("\n".join(L) + "\n")
