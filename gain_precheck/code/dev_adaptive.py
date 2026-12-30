# -*- coding: utf-8 -*-
"""开发试探 (已知数据, 不作验证): 自适应邻域模型 A = logistic([x, lam*m]), lam 与 C 在训练个体内部留出个体选择。
lam=0 即只看本点 E, lam=1 即 K。 python dev_adaptive.py <her2|crc|breast|dlpfc|spinal:draw>
放行条件 (2026-12-22 运行前写定): (1) dlpfc/breast/her2/crc 四个队列中 A - GraphSAGE(真实图, 单种子均值) 至少 3 个为正, 且四队列均值 > +0.01;
(2) A - E 在四个队列中至少 3 个 >= 0; 两条都满足才值得另找新队列做盲测, 否则停止。"""
import sys, os, json, time, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "precheck"))
import spatial_precheck as P
LAM, CS = (0., .1, .3, 1.), P.C_GRID
def scores(tr, te, pre, grid):
    Z = {s["name"]: pre(s) for s in tr + te}; M = {s["name"]: s["T"] @ Z[s["name"]] for s in tr + te}
    y = np.concatenate([np.asarray(s["y"])[s["fit"]] for s in tr]).astype(str); u = np.concatenate([np.full(len(s["fit"]), s["unit"]) for s in tr]); w = P.cell_weights(u, y); kn = np.unique(y)
    f = lambda s, l: Z[s["name"]] if l == 0 else np.hstack([Z[s["name"]], l * M[s["name"]]])
    tests = [(np.asarray(s["y"]).astype(str), s["unit"]) for s in te]; out = {}
    for l, C in grid: out[l, C] = P._one(np.vstack([f(s, l)[s["fit"]] for s in tr]), y, w, C, [f(s, l) for s in te], tests, kn)
    return out
def run(S, k, hvg, outer, inner):
    P.graphs(S, k); per, ch = {}, []
    for held in P.groups({s["unit"] for s in S}, outer):
        tr = [s for s in S if s["unit"] not in held]; te = [s for s in S if s["unit"] in held]; acc = {}
        for ih in P.groups({s["unit"] for s in tr}, inner):
            a = [s for s in tr if s["unit"] not in ih]; b = [s for s in tr if s["unit"] in ih]
            for g, v in scores(a, b, P.make_pre(a, hvg, 100, 0), [(l, C) for l in LAM for C in CS]).items(): acc.setdefault(g, {}).update(v)
        m = lambda g: round(float(np.mean(list(acc[g].values()))), 9)
        pick = {"A": max(acc, key=lambda g: (m(g), -g[0], -g[1])), "E": max([g for g in acc if g[0] == 0], key=lambda g: (m(g), -g[1])), "K": max([g for g in acc if g[0] == 1], key=lambda g: (m(g), -g[1]))}
        r = scores(tr, te, P.make_pre(tr, hvg, 100, 0), sorted(set(pick.values())))
        for h, g in pick.items():
            for un, x in r[g].items(): per.setdefault(un, {})[h] = x
        ch.append(pick["A"]); print(held, pick, flush=True)
    return per, ch
if __name__ == "__main__":
    from hvg import hvg_seurat; w = sys.argv[1]; t = time.time()
    if w in ("her2", "crc", "breast"):
        import cohorts as CH; S, k, _ = CH.load(w, lambda *a: None); o, i = 10, 3
    else:
        a = ["dlpfc", "/dev/null"] if w == "dlpfc" else ["spinal", "/dev/null", "7", w.split(":")[1]]; src = open(os.path.join(H, "..", "precheck", "dev_real.py"), encoding="utf8").read().split("r = P.precheck(")[0]
        av, sys.argv = sys.argv, ["x"] + a; g = {"__file__": os.path.join(H, "..", "precheck", "dev_real.py"), "__name__": "d"}; exec(src, g); sys.argv = av; S, k = g["S"], g["k"]; o, i = g["kw"]["outer"], g["kw"]["inner"]
        for j, s in enumerate(S): s["name"] = str(j)
    per, ch = run(S, k, hvg_seurat, o, i); json.dump(dict(per=per, chosen=ch, seconds=time.time() - t), open(os.path.join(H, "..", "..", "results", "adaptive_dev", w.replace(":", "_") + ".json"), "w"), indent=1); print({h: round(np.mean([p[h] for p in per.values()]), 4) for h in "AEK"}, round(time.time() - t))
