# -*- coding: utf-8 -*-
"""
104. 75 号 DLPFC 比较的重复运行差异 (2026-12-02; 只读 CSV)
三次运行: 原 (09-30, 旧版 dlpfc_common)、重跑 1 (outputs/rerun_102)、重跑 2 (outputs/rerun_102b), 后两次都用当前 dlpfc_common
(md5 7fc77eb7)、同一环境与 GPU。比较 "原 vs 重跑 1" 与 "重跑 1 vs 重跑 2" 的差异大小: 若两者相当, 差异来自 GPU 训练的
不确定性 (SAGEConv 邻居聚合在 GPU 上用原子加法, 种子固定也不逐位可复现), 而非 dlpfc_common 的改动。
输出 (OUT_DIR): 104_dlpfc_rerun_variability_{cond,comparisons}.csv、104_log.txt (已存在则拒绝)
"""
import os, sys
import pandas as pd
OUT = os.environ.get("OUT_DIR", "/mnt/e/whole_body/outputs")
R1, R2 = os.path.join(OUT, "rerun_102"), os.path.join(OUT, "rerun_102b")
F = [os.path.join(OUT, f"104_dlpfc_rerun_variability_{x}.csv") for x in ("cond", "comparisons")] + [os.path.join(OUT, "104_log.txt")]
if any(os.path.exists(f) for f in F): sys.exit("输出已存在, 拒绝覆盖")
L = []; P = lambda *a: (print(*a), L.append(" ".join(map(str, a))))
k = ["held", "section", "seed", "cond"]; rd = lambda d: pd.read_csv(os.path.join(d, "75_dlpfc_persection.csv"), dtype={"section": str})
M = rd(OUT).merge(rd(R1), on=k, suffixes=("_orig", "_run1")).merge(rd(R2).rename(columns={"bAcc": "bAcc_run2"}), on=k)
assert len(M) == 240 and not M.duplicated(k).any()
for d in (OUT, R1, R2): assert not rd(d).duplicated(k).any() and len(rd(d)) == 240
rows = []
for c, g in M.groupby("cond"):
    s = g.groupby("section")[["bAcc_orig", "bAcc_run1", "bAcc_run2"]].mean()
    rows.append(dict(cond=c, mean_orig=s.bAcc_orig.mean(), mean_run1=s.bAcc_run1.mean(), mean_run2=s.bAcc_run2.mean(),
                     max_abs_section_orig_run1=(s.bAcc_orig - s.bAcc_run1).abs().max(), max_abs_section_run1_run2=(s.bAcc_run1 - s.bAcc_run2).abs().max(),
                     max_abs_section_orig_run2=(s.bAcc_orig - s.bAcc_run2).abs().max(),
                     max_abs_seed_orig_run1=(g.bAcc_orig - g.bAcc_run1).abs().max(), max_abs_seed_run1_run2=(g.bAcc_run1 - g.bAcc_run2).abs().max(),
                     max_abs_seed_orig_run2=(g.bAcc_orig - g.bAcc_run2).abs().max()))
C = pd.DataFrame(rows); C.to_csv(F[0], index=False); P(C.round(4).to_string(index=False))
S = [pd.read_csv(os.path.join(d, "75_significance.csv")).query("dataset == 'DLPFC'").set_index("comparison") for d in (OUT, R1, R2)]
cols = ["mean_diff", "ci95_lo", "ci95_hi", "n_positive", "groups_positive", "p_wilcoxon", "p_wilcoxon_holm"]
T = pd.concat({n: s[cols] for n, s in zip(["orig", "run1", "run2"], S)}, axis=1)
T.to_csv(F[1]); P("\n" + T.round(4).to_string())
open(F[2], "w", encoding="utf-8").write("\n".join(L) + "\n")
