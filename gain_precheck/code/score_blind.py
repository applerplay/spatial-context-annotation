# -*- coding: utf-8 -*-
"""协议 16 第 5-7 节: 对照评分。缺哪个队列就注明, 不作结论。"""
import os, json, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get("WB_DIR", os.path.join(H, "..", "..", "..")); R = os.environ.get("PC_OUT", os.path.join(H, "..", "..", "results", "precheck_blind"))
def perunit(c):
    if c == "heart": return pd.read_csv(f"{W}/outputs/96_heart_paired.csv").delta.values, "real - rand (归档)"
    if c == "wholebody":
        t = pd.read_csv(f"{W}/outputs/95_wb_paired.csv"); s = t[t.comparison.str.contains("Fig 5 rule", regex=False)].per_section.iloc[0]; return np.array([float(x.split(":")[1]) for x in s.split(";")]), "real - rand (归档)"
    if c == "breast":
        t = pd.read_csv(f"{W}/outputs/78_breast_persample_mapB.csv"); t = t[t.variant == "raw"].groupby(["model", "patient"]).bAcc.mean(); return (t["expr-SAGE[real]"] - t["expr-SAGE[strict]"]).values, "real - strict (归档)"
    t = pd.read_csv(f"{R}/{c}_graph_perunit.csv"); return (t["real"] - t["strict"]).values, "real - strict (本次)"
gt1 = lambda v: v[0] > v[1]; rows = []
for c, tier in (("heart", "半盲"), ("breast", "半盲"), ("wholebody", "半盲"), ("her2", "全盲"), ("crc", "全盲")):
    f = f"{R}/{c}_precheck.json"
    if not os.path.exists(f): print("缺预检:", c); continue
    p = json.load(open(f)); r = dict(cohort=c, tier=tier, call=p["call"])
    if p["call"] == "not evaluable": rows.append(dict(r, correct=False)); continue
    try: d, src = perunit(c)
    except FileNotFoundError: print("缺图增益:", c); continue
    g, se = d.mean(), d.std(ddof=1) / len(d) ** .5; truth = g > se
    rows.append(dict(r, head=p["head"], pred=p["g_info"][0], pred_se=p["g_info"][1], gain=g, gain_se=se, gain_source=src, truth=truth, correct=(p["call"] == "spatial") == truth,
                     smooth_correct=gt1(p["g_smooth"]) == truth, nbr_correct=gt1(p["g_nbr"]) == truth, always_yes=truth, always_no=not truth))
T = pd.DataFrame(rows); print(T.round(4).to_string(index=False)); T.to_csv(f"{R}/score.csv", index=False)
if len(T) == 5:
    n = int(T.correct.sum()); b = max(int(T.always_yes.fillna(False).astype(bool).sum()), int(T.always_no.fillna(False).astype(bool).sum())); full = bool(T[T.tier == "全盲"].correct.all())
    v = "成功" if full and n >= 4 and n > b else ("部分成功" if n >= 3 else "失败")
    print(f"判对 {n}/5; 全盲都对: {full}; 常数答案最多对 {b}; 协议第 7 节结论: {v}")
else: print("五个队列未齐, 不作结论")
