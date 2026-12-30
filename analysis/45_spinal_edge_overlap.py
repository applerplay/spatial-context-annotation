# -*- coding: utf-8 -*-
"""
100. 脊髓严格保度图与真图共有边比例的重新定义 (2026-12-01; 只建图, 不训练)
93 号诊断中的 overlap_real_* = |真图与重连图共有的有向端点对 (去重)| / |真图有向边条目 (含平行边)|,
分子去重而分母不去重; 在对称化 kNN 多重图上, 真图与自身比较也小于 1。本脚本:
  1) 照 93 号读取数据、过滤并建图 (直接执行 93 号脚本中训练之前的部分, 不改 93 号), 用 seed 0 重建
     真图、sample 内严格保度图 (85 号)、物理切片内严格保度图 (93 号);
  2) 先逐 sample 复现 93_sc_diag 中的旧比值 (必须完全一致, 以确认图相同);
  3) 报告两种一致定义:
       distinct = |U_real ∩ U_rew| / |U_real|, U 为去重后的无序端点对集合 (多少原邻接关系仍在);
       multi    = Σ_pairs min(重数_real, 重数_rew) / 真图边条目数 (计入平行边, 消息传递中保留的边权份额)。
输出: 100_spinal_edge_overlap_{persample,summary}.csv、100_spinal_edge_overlap_log.txt (OUT_DIR; 已存在则拒绝)
运行: ALS_DIR=<als_st_mouse> OUT_DIR=<outputs> python 100_spinal_edge_overlap.py   (只需 numpy / pandas / scipy / sklearn; 约 1 分钟)
      公开仓库中: ALS_DIR=<als_st_mouse> OUT_DIR=<outputs> python analysis/45_spinal_edge_overlap.py (需与 29 号同目录; 使用主分析条件 K=8, LABEL_SET=full, COHORT=all, 即 29 号的默认值)
结果 (2026-12-01): distinct 切片内 0.2411 / 阵列内 0.0922; multi 0.1538 / 0.0554; 旧比值 0.1376 / 0.0526 逐 sample 复现
"""
import os, sys, collections
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUT_DIR", "/mnt/e/whole_body/outputs")
names = [f"100_spinal_edge_overlap_{x}" for x in ("persample.csv", "summary.csv", "log.txt")]
if any(os.path.exists(os.path.join(OUT, n)) for n in names): sys.exit("输出已存在, 拒绝覆盖")
S93 = next(f for f in (os.path.join(HERE, n) for n in ("93_spinal_strict_within_section.py", "29_spinal_strict_within_section.py"))
           if os.path.exists(f))                       # 工作目录中为 93 号, 公开仓库中为 29 号 (内容相同)
src = open(S93, encoding="utf-8").read()
cut = src.index("# ======================= 93 号: 物理切片与跨切片边的诊断")
# 只建图不训练: 不保留表达矩阵 (保留行索引, 过滤与建图不受影响), 否则 345 个 sample 的计数矩阵会占满内存
assert src.count("DATA[s] = dict(X=X.iloc[keep],") == 1
src = src.replace("DATA[s] = dict(X=X.iloc[keep],", "DATA[s] = dict(X=X.iloc[keep, :0],")
NS = {"__name__": "spinal93", "__file__": S93}
exec(compile(src[:cut], "93_spinal_strict_within_section.py[:diag]", "exec"), NS)   # 数据读取与过滤 (不写任何文件)
DATA, edges_for_k, PIECE_OF, P = NS["DATA"], NS["edges_for_k"], NS["PIECE_OF"], NS["P"]
for s, d in DATA.items(): PIECE_OF[d["coo"].tobytes()] = d["piece"]

def pairs(e):   # 有向边条目 → 无序端点对的重数
    return collections.Counter(map(tuple, np.sort(e.T, axis=1)))
def old(er, ew): return len(set(map(tuple, er.T)) & set(map(tuple, ew.T))) / max(er.shape[1], 1)
OLD = pd.read_csv(os.path.join(OUT, "93_sc_diag_full_all_k8.csv"), dtype={"section": str}).set_index("section")
rows = []
for s, d in DATA.items():
    er = edges_for_k(d["coo"], "real"); cr = pairs(er); row = dict(section=s, mouse=d["mouse"], n_spots=len(d["coo"]),
         n_edge_entries=er.shape[1], n_distinct_pairs=len(cr), n_mutual_pairs=sum(v == 4 for v in cr.values()))   # 互为近邻: 两个方向各被选一次, 对称化后 4 个条目
    for nm, g in (("strict", "strict"), ("strictpiece", "strictpiece")):
        ew = edges_for_k(d["coo"], g, 0); cw = pairs(ew)
        o = old(er, ew); assert abs(o - OLD.loc[s, f"overlap_real_{nm}"]) < 1e-12, (s, nm, o, OLD.loc[s, f"overlap_real_{nm}"])
        row[f"old_{nm}"] = o
        row[f"distinct_{nm}"] = len(set(cr) & set(cw)) / len(cr)
        row[f"multi_{nm}"] = sum(min(v, cw[k]) for k, v in cr.items() if k in cw) / er.shape[1]
    row["self_old"] = old(er, er)
    rows.append(row)
D = pd.DataFrame(rows); assert len(D) == 345
P(f"\n100 号: {len(D)} 个 sample; 旧比值逐 sample 与 93_sc_diag 完全一致")
summ = []
for c in ["old_strict", "old_strictpiece", "distinct_strict", "distinct_strictpiece", "multi_strict", "multi_strictpiece", "self_old"]:
    summ.append(dict(metric=c, mean=D[c].mean(), median=D[c].median(), min=D[c].min(), max=D[c].max()))
    P(f"  {c:22s} 均值 {D[c].mean():.4f}  中位数 {D[c].median():.4f}  范围 {D[c].min():.4f}–{D[c].max():.4f}")
P(f"  真图中互为近邻的端点对 (4 个有向条目) 占去重端点对的比例: 均值 {(D.n_mutual_pairs / D.n_distinct_pairs).mean():.4f}")
D.to_csv(os.path.join(OUT, names[0]), index=False); pd.DataFrame(summ).to_csv(os.path.join(OUT, names[1]), index=False)
open(os.path.join(OUT, names[2]), "w", encoding="utf-8").write("\n".join(NS["log_lines"]) + "\n")
P(f"[已存] {OUT}/100_spinal_edge_overlap_*")
