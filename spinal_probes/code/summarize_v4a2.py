# -*- coding: utf-8 -*-
"""第四轮 A 汇总 (docs/12_第四轮A协议_待冻结.md 第 4、5、7 节)。只报告效应量与描述性区间; 不设 δ; 不作通过/等效/非劣判定。
评分从点级硬标签 (points_fold*.csv.gz) 独立重算 (本文件自带评分函数, 不调用运行程序的 score_mice); 以下任一情况立即终止:
  点键集合与名单 point_keys.csv.gz 不一致 (缺行、多行、重复)、折号与名单不符、预测列缺失或含名单外类别、
  独立评分与运行程序写出的逐鼠评分 (outer_per_mouse / outer_curve_per_mouse) 差 > 1e-12、所选 C 的结果 ≠ 同 C 曲线在该 C 处的值、
  未完成的折、拟合记录中存在未通过验收的拟合。
主结果用精细解 (solution = refined); 初始解另行汇总 (数值敏感性; M 方案中 C_arr 与 D 的第三轮复现)。
用法:
  python summarize_v4a2.py --res ../results/v4a2_M --splits ../results/v4a_splits --scheme M --v3 ../results/v3
  python summarize_v4a2.py --res ../results/v4a2_Q --splits ../results/v4a_splits --scheme Q --m_res ../results/v4a2_M
  python summarize_v4a2.py --res ../results/v4a2_G --splits ../results/v4a_splits --scheme G"""
import os, sys, glob, json, argparse
import numpy as np, pandas as pd

FORMAL = ["C_arr", "C_match", "D", "D_plus"]
SEL = [("主要: D − C_match", "D", "C_match"), ("辅助: D_plus − C_arr", "D_plus", "C_arr"), ("辅助: C_match − C_arr", "C_match", "C_arr"),
       ("辅助: D − D_plus", "D", "D_plus"), ("辅助: D − C_arr", "D", "C_arr")]


def die(msg):
    print("!!! 汇总终止:", msg); sys.exit(2)


def score_points(df, pred_col):
    """独立评分: 主 = section 内出现的真值类召回均值 → 鼠内 section 等权; 次 = 鼠内合并后各类召回均值。"""
    c = (df[pred_col].values == df.y_true.values)
    t = pd.DataFrame(dict(mouse=df.mouse.values, section=df.section.values, y=df.y_true.values, c=c))
    rec = t.groupby(["mouse", "section", "y"], sort=True).c.mean()
    pri = rec.groupby(level=["mouse", "section"]).mean().groupby(level="mouse").mean()
    sec = t.groupby(["mouse", "y"]).c.mean().groupby(level="mouse").mean()
    return pd.DataFrame(dict(primary=pri, secondary=sec))


def boot(d, rng, B, groups=None):
    d = pd.Series(d).astype(float)
    if groups is None:
        v = d.values; bs = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
    else:
        g = pd.Series(groups).reindex(d.index); ug = np.array(sorted(g.unique(), key=str))
        S = d.groupby(g).sum().reindex(ug).values; N = d.groupby(g).size().reindex(ug).values
        idx = rng.integers(0, len(ug), size=(B, len(ug))); bs = S[idx].sum(1) / N[idx].sum(1)
    lo, hi = np.quantile(bs, [0.025, 0.975]); q = np.quantile(d.values, [0, .25, .75, 1])
    return dict(n_mice=len(d), mean=d.mean(), median=d.median(), ci_lo=lo, ci_hi=hi, n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()),
                n_zero=int((d == 0).sum()), min=q[0], q25=q[1], q75=q[2], max=q[3], resample_unit="组" if groups is not None else "鼠")


def load(res, splits, scheme):
    lst = os.path.join(splits, scheme)
    keys = pd.read_csv(os.path.join(lst, "point_keys.csv.gz"), dtype={"mouse": str})
    folds = pd.read_csv(os.path.join(lst, "folds.csv"), dtype={"mouse": str})
    prot = json.load(open(os.path.join(res, "protocol_used.json")))
    nf = prot["config"]["nfold"]; Cg = prot["config"]["C_grid"]
    for f in range(nf):
        if not os.path.exists(os.path.join(res, f"fold{f}_done.json")):
            die(f"fold {f} 未完成")
    P = pd.concat([pd.read_csv(os.path.join(res, f"points_fold{f}.csv.gz"), dtype={"mouse": str}) for f in range(nf)], ignore_index=True)
    k = ["section", "x", "y_coord"]
    if P.duplicated(k).any():
        die(f"点文件有重复键 {int(P.duplicated(k).sum())} 行")
    if len(P) != len(keys):
        die(f"点数 {len(P)} ≠ 名单 {len(keys)}")
    mg = P[k + ["mouse", "y_true"]].merge(keys, on=k, how="outer", indicator=True, suffixes=("", "_l"))
    if not (mg._merge == "both").all():
        die(f"点键与名单不一致: {mg._merge.value_counts().to_dict()}")
    if not ((mg.mouse == mg.mouse_l) & (mg.y_true == mg.y_true_l)).all():
        die("点的鼠或真值类与名单不符")
    fo = dict(zip(folds.mouse, folds.fold))
    if not (P.fold == P.mouse.map(fo)).all():
        die("点文件的折号与名单不符")
    classes = set(keys.y_true)
    need = [f"pred_{m}_C{C:g}_{t}" for m in FORMAL for C in Cg for t in ("ref", "init")] + [f"pred_{m}_sel_{t}" for m in FORMAL for t in ("ref", "init")]
    miss = [c for c in need if c not in P]
    if miss:
        die(f"缺预测列 {miss[:5]}")
    for c in need:
        if P[c].isna().any() or not set(P[c].unique()) <= classes:
            die(f"预测列 {c} 有缺失或名单外类别")
    FR = pd.concat([pd.read_csv(os.path.join(res, f"fit_records_fold{f}.csv")) for f in range(nf)], ignore_index=True)
    bad = FR[~FR.verdict.isin(["accepted", "accepted_with_warning"])]
    if len(bad):
        die(f"{len(bad)} 个拟合未通过验收")
    tabs = {n: pd.concat([pd.read_csv(os.path.join(res, f"{n}_fold{f}.csv"), dtype={"mouse": str}) for f in range(nf)], ignore_index=True)
            for n in ("selected", "outer_per_mouse", "outer_curve_per_mouse", "inner_scores")}
    return P, keys, folds, prot, Cg, FR, tabs


def rescore_all(P, Cg, sections_keep=None):
    """返回长表: solution, method, C ('sel' 或数值), mouse, primary, secondary。"""
    if sections_keep is not None:
        P = P[P.section.isin(sections_keep)]
    out = []
    for m in FORMAL:
        for t, sol in (("ref", "refined"), ("init", "initial")):
            for C in list(Cg) + ["sel"]:
                col = f"pred_{m}_C{C:g}_{t}" if C != "sel" else f"pred_{m}_sel_{t}"
                s = score_points(P, col).reset_index().rename(columns={"index": "mouse"})
                s.insert(0, "C", C); s.insert(0, "method", m); s.insert(0, "solution", sol); out.append(s)
    return pd.concat(out, ignore_index=True)


def cross_check(R, tabs, Cg):
    cur = tabs["outer_curve_per_mouse"]; sel = tabs["selected"]; op = tabs["outer_per_mouse"]
    a = R[R.C != "sel"].copy(); a["C"] = a.C.astype(float)
    mg = a.merge(cur, on=["solution", "method", "C", "mouse"], how="outer", suffixes=("", "_run"), indicator=True)
    if not (mg._merge == "both").all():
        die(f"独立评分与运行程序的同 C 曲线行不对应: {mg._merge.value_counts().to_dict()}")
    d1 = float(max((mg.primary - mg.primary_run).abs().max(), (mg.secondary - mg.secondary_run).abs().max()))
    b = R[R.C == "sel"].merge(op, on=["solution", "method", "mouse"], how="outer", suffixes=("", "_run"), indicator=True)
    if not (b._merge == "both").all():
        die("独立评分与运行程序的选中 C 结果行不对应")
    d2 = float((b.primary - b.primary_run).abs().max())
    # 所选 C 的结果 = 曲线在该 C 处
    s = op.merge(cur, on=["solution", "fold", "method", "C", "mouse"], how="left", suffixes=("", "_curve"))
    d3 = float((s.primary - s.primary_curve).abs().max()) if s.primary_curve.notna().all() else np.inf
    sm = sel.merge(op.drop_duplicates(["solution", "fold", "method"])[["solution", "fold", "method", "C"]], on=["solution", "fold", "method"], suffixes=("", "_op"))
    d4 = int((sm.C != sm.C_op).sum())
    for nm, v, tol in (("独立评分 vs 运行程序 (同 C 曲线)", d1, 1e-12), ("独立评分 vs 运行程序 (选中 C)", d2, 1e-12), ("选中 C 结果 vs 曲线", d3, 1e-12), ("selected.csv vs outer_per_mouse 的 C", d4, 0)):
        print(f"[核对] {nm}: {v}")
        if v > tol:
            die(nm + " 不一致")


def contrasts(R, sol, mice_all, dev, groups, rng, B, label):
    rows, diffs = [], []
    X = R[R.solution == sol]
    for metric in ("primary", "secondary"):
        for scope, Cs in (("独立调参", ["sel"]), ("同 C 曲线", sorted(c for c in X.C.unique() if c != "sel"))):
            for C in Cs:
                p = X[X.C == C].pivot(index="mouse", columns="method", values=metric)
                cons = [(n, p[a_] - p[b_]) for n, a_, b_ in SEL]
                if scope == "同 C 曲线":
                    cons.append(("交互: (D − C_match) − (D_plus − C_arr)", (p.D - p.C_match) - (p.D_plus - p.C_arr)))
                else:
                    e = float(max(((p.D - p.C_match) + (p.C_match - p.C_arr) - (p.D - p.C_arr)).abs().max(),
                                  ((p.D - p.D_plus) + (p.D_plus - p.C_arr) - (p.D - p.C_arr)).abs().max()))
                    if e > 1e-12:
                        die(f"逐鼠代数核对失败 {e}")
                for name, d in cons:
                    for subset, idx in (("全部鼠", mice_all), ("不含原 fold 0", [m for m in mice_all if m not in dev])):
                        dd = d.reindex(idx)
                        if dd.isna().any():
                            die(f"{name} 有缺失鼠")
                        rows.append(dict(analysis=label, solution=sol, scope=scope, C=C, contrast=name, metric=metric, subset=subset,
                                         **boot(dd, rng, B, None if groups is None else {m: groups[m] for m in idx})))
                        if metric == "primary" and subset == "全部鼠":
                            diffs.append(pd.DataFrame(dict(analysis=label, solution=sol, scope=scope, C=C, contrast=name, mouse=dd.index, diff=dd.values)))
    return rows, diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True); ap.add_argument("--splits", required=True); ap.add_argument("--scheme", required=True, choices=["M", "Q", "G"])
    ap.add_argument("--v3", default=None); ap.add_argument("--m_res", default=None); ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args(); rng = np.random.default_rng(0); pd.set_option("display.width", 260)
    P, keys, folds, prot, Cg, FR, tabs = load(a.res, a.splits, a.scheme)
    R = rescore_all(P, Cg); cross_check(R, tabs, Cg); R.to_csv(os.path.join(a.res, "summary_rescored_per_mouse.csv"), index=False)
    mice = sorted(folds.mouse); dev = set(folds.mouse[folds.fold_M == 0])
    groups = dict(zip(folds.mouse, folds.group_G)) if a.scheme == "G" else None
    rows, diffs = [], []
    for sol in ("refined", "initial"):
        r_, d_ = contrasts(R, sol, mice, dev, groups, rng, a.boot, a.scheme); rows += r_; diffs += d_
    # 初始解 vs 精细解: 选 C 变化与逐鼠评分差
    sel = tabs["selected"].pivot_table(index=["fold", "method"], columns="solution", values="C").reset_index()
    sel["changed"] = sel.refined != sel.initial; sel.to_csv(os.path.join(a.res, "summary_selected_C_initial_vs_refined.csv"), index=False)
    dd = R.pivot_table(index=["method", "C", "mouse"], columns="solution", values="primary").reset_index()
    dd["refined_minus_initial"] = dd.refined - dd.initial; dd.to_csv(os.path.join(a.res, "summary_refined_minus_initial_per_mouse.csv"), index=False)
    agg = dd.groupby(["method", "C"]).refined_minus_initial.agg(["mean", "min", "max", lambda x: int((x != 0).sum())]).rename(columns={"<lambda_0>": "n_mice_changed"})
    print("选 C 改变 (折 × 模型):", int(sel.changed.sum()), "/", len(sel)); print(agg.to_string())
    # 拟合与验收汇总
    print("验收:", FR.verdict.value_counts().to_dict(), "退出状态:", FR.refine_status.value_counts().to_dict(),
          "最大精细梯度:", FR.refine_gmax.max(), "最大 Newton 步 logit:", FR.newton_step_logit_max.max(), "初始解收敛警告:", int(FR.init_conv_warn.sum()))
    # 第三轮复现 (只在 M; 初始解的 C_arr 与 D)
    if a.scheme == "M" and a.v3:
        v3s = pd.read_csv(os.path.join(a.v3, "selected.csv")); v3r = pd.read_csv(os.path.join(a.v3, "rescored_per_mouse.csv"), dtype={"mouse": str})
        out = []
        for m in ("C_arr", "D"):
            s0 = tabs["selected"][(tabs["selected"].solution == "initial") & (tabs["selected"].method == m)].set_index("fold").C
            s3 = v3s[v3s.method == m].set_index("fold").C
            x = R[(R.solution == "initial") & (R.method == m) & (R.C == "sel")].set_index("mouse")
            y = v3r[v3r.method == m].set_index("mouse")
            pv = pd.concat([pd.read_csv(f, dtype={"mouse": str}) for f in sorted(glob.glob(os.path.join(a.v3, "points_fold*.csv.gz")))], ignore_index=True)
            jj = P[["section", "x", "y_coord", f"pred_{m}_sel_init"]].merge(pv[["section", "x", "y_coord", f"pred_{m}"]], on=["section", "x", "y_coord"], how="outer", indicator=True)
            out.append(dict(method=m, folds_same_C=int((s0.reindex(s3.index) == s3).sum()), n_folds=len(s3),
                            n_points_matched=int((jj._merge == "both").sum()), n_points_total=len(jj),
                            n_points_pred_diff=int((jj[f"pred_{m}_sel_init"] != jj[f"pred_{m}"]).sum()),
                            max_abs_primary_diff=float((x.primary - y.primary.reindex(x.index)).abs().max()),
                            max_abs_secondary_diff=float((x.secondary - y.secondary.reindex(x.index)).abs().max()), n_mice=len(x)))
        RP = pd.DataFrame(out)
        RP["reproduced"] = (RP.folds_same_C == RP.n_folds) & (RP.n_points_pred_diff == 0) & (RP.n_points_matched == RP.n_points_total) & \
                           (RP.max_abs_primary_diff < 1e-12) & (RP.max_abs_secondary_diff < 1e-12)
        RP.to_csv(os.path.join(a.res, "summary_round3_reproduction.csv"), index=False); print("第三轮复现 (初始解):"); print(RP.to_string())
    # M|Q
    if a.scheme == "Q" and a.m_res:
        Pm, _, fm, protm, Cgm, _, tabsm = load(a.m_res, a.splits, "M")
        qsec = set(pd.read_csv(os.path.join(a.splits, "Q", "sections.csv")).section)
        Pmq = Pm[Pm.section.isin(qsec)]
        k = ["section", "x", "y_coord"]
        if len(Pmq.merge(keys, on=k)) != len(keys) or len(Pmq) != len(keys):
            die("M|Q 的点与 Q 名单不一致")
        RMQ = rescore_all(Pmq, Cgm); RMQ.to_csv(os.path.join(a.res, "summary_MQ_rescored_per_mouse.csv"), index=False)
        r_, d_ = contrasts(RMQ, "refined", mice, dev, None, rng, a.boot, "M|Q"); rows += r_; diffs += d_
        # Q − M|Q (相同评估对象; 训练与调参改变的影响)
        for C in ["sel"]:
            q = R[(R.solution == "refined") & (R.C == C)].pivot(index="mouse", columns="method", values="primary")
            mq = RMQ[(RMQ.solution == "refined") & (RMQ.C == C)].pivot(index="mouse", columns="method", values="primary")
            for m in FORMAL:
                d = (q[m] - mq[m]).reindex(mice)
                rows.append(dict(analysis="Q − M|Q", solution="refined", scope="独立调参", C=C, contrast=f"{m}: Q − M|Q", metric="primary", subset="全部鼠", **boot(d, rng, a.boot)))
            dq = (q.D - q.C_match) - (mq.D - mq.C_match)
            rows.append(dict(analysis="Q − M|Q", solution="refined", scope="独立调参", C=C, contrast="(D − C_match): Q − M|Q", metric="primary", subset="全部鼠",
                             **boot(dq.reindex(mice), rng, a.boot)))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(a.res, "summary_contrasts.csv"), index=False)
    pd.concat(diffs).to_csv(os.path.join(a.res, "summary_per_mouse_diffs.csv"), index=False)
    show = T[(T.metric == "primary") & (T.subset == "全部鼠") & (T.solution == "refined") & (T.scope == "独立调参")]
    print(show[["analysis", "contrast", "mean", "median", "ci_lo", "ci_hi", "n_pos", "n_neg", "resample_unit"]].round(4).to_string(index=False))
    print("注: 区间为描述性 (10,000 次); 各折训练集重叠; 不设 δ; 同 C 曲线不用于挑选 C。")


if __name__ == "__main__":
    main()
