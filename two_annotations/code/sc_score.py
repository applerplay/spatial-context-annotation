# -*- coding: utf-8 -*-
"""协议 20 第 6 节: 评分, 全部报告。"""
import os, json, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); R = os.environ.get("SC_OUT", os.path.join(H, "..", "..", "results", "precheck_sc")); NEG = 0.02; G = {}; out = {}
def summ(d):
    d = np.asarray(d, float); b = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1); return dict(mean=float(d.mean()), se=float(d.std(ddof=1) / len(d) ** .5), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), pos=int((d > 0).sum()), n=len(d))
fmt = lambda s: f"{s['mean']:+.4f} (SE {s['se']:.4f}; 95% CI {s['lo']:+.4f} 至 {s['hi']:+.4f}; 正向 {s['pos']}/{s['n']})"
per = lambda T, c: T.dropna(subset=[c]).groupby(["unit", "section", "graph"])[c].mean().groupby(["unit", "graph"]).mean().unstack()
for t in ("layer", "subclass"):
    p = json.load(open(f"{R}/{t}_precheck.json")); T = pd.read_csv(f"{R}/{t}_graph_runs.csv"); assert T.groupby("graph").seed.nunique().eq(3).all(); M = per(T, "bAcc"); M.to_csv(f"{R}/{t}_graph_perunit.csv"); G[t] = M["real"] - M["strict"]
    print(f"\n===== {t}: 预检判定 {p['call']} / {p['head']}; 探针均值 { {k: round(v, 3) for k, v in p['means'].items()} }"); print("  g_info  ", p["g_info"], "\n  g_smooth", p["g_smooth"], "\n  g_nbr   ", p["g_nbr"]); print("  图模型均值", M.mean().round(4).to_dict()); o = dict(call=p["call"], head=p["head"], g_info=p["g_info"], g_smooth=p["g_smooth"], g_nbr=p["g_nbr"])
    for b in ("strict", "rand", "mlp"): o["real-" + b] = summ(M["real"] - M[b]); print(f"  真实 − {b}: {fmt(o['real-' + b])}")
    if t == "layer":
        for c in ("bAcc_exc", "bAcc_nonexc"): Q = per(T, c); o[c] = summ(Q["real"] - Q["strict"]); print(f"  次要, {'兴奋性神经元' if c.endswith('_exc') else '其余细胞'} 真实 − 严格保度: {fmt(o[c])}")
    out[t] = o
g, n = out["layer"]["real-strict"], out["subclass"]["real-strict"]; dd = summ((G["layer"] - G["subclass"]).values); out["contrast"] = dd; yes = lambda v: v[0] > v[1]
H1 = out["layer"]["call"] == "spatial" and g["mean"] > g["se"] and g["lo"] > 0; H2 = out["subclass"]["call"] == "no evidence" and n["hi"] < NEG; H3 = dd["lo"] > 0
print(f"\n对比 (分层增益 − 亚类增益): {fmt(dd)}\nH1 能发现: {H1}\nH2 不误报: {H2}\nH3 同一批细胞, 换标签则增益不同: {H3}")
for nm, key in (("只看平滑", "g_smooth"), ("只看邻居", "g_nbr")): a = [yes(out[t][key]) for t in ("layer", "subclass")]; out[nm] = a; print(f"{nm}: 分层判为有用 {a[0]}, 亚类判为有用 {a[1]}  (预检: {out['layer']['call'] == 'spatial'}, {out['subclass']['call'] == 'spatial'})")
out.update(H1=H1, H2=H2, H3=H3); json.dump(out, open(f"{R}/score.json", "w"), indent=1, ensure_ascii=False, default=bool)
