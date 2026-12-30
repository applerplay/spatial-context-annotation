# -*- coding: utf-8 -*-
"""第四轮 A (docs/12_第四轮A协议草案.md): 约束与相对惩罚。四组模型 + 一个等价性自检模型。
记号沿用 10 号: x = 自身 100 维 PC; z = 前 30 维; m = 真实 kNN(k=8) 邻居 z 均值; μ = 本 section 全部可用点的 z 均值;
d = m − μ; u = d/√2; v = (m + μ)/√2。[m, μ] → [u, v] 是正交变换 (u 与 v 不要求统计独立)。
  C_arr   [x, d]       (= 第三轮 C_arr / 第二轮 J_arr_u)
  C_match [x, u]       差分方向的惩罚与 D 中受限方向 (W_a = −W_m) 相同
  D       [x, μ, m]    (= 第三轮 D)
  D_plus  [x, d, v]    与 D 表达同一组线性函数, 相对惩罚不同 (敏感性对照)
  D_orth  [x, u, v]    D 的正交重参数化; 只作等价性自检, 不是方法
两种口径 (分开保存, 不混用):
  (i)  独立调参: 每个模型在本外折训练鼠内按内层主评分独立选 C (与第三轮相同), 得到折外预测 → 主比较 D − C_match
  (ii) 同 C 曲线: 外层对每个 C ∈ 原八点网格都拟合并评估全部模型, 逐 C 报告; 外层结果不参与任何选择
全部为带截距的多类 logistic (L2, lbfgs, max_iter 3000, 截距不惩罚), 权重 = 每个 "鼠×类别" 单元总权重 1 (与第二、三轮相同)。
用法:
  python spinal_cv_v4a.py --config ../configs/spinal_cv_v4a.json --out ../results/v4a --n_jobs 20
  python spinal_cv_v4a.py --config ... --out ... --noleak_fold 0          # 标签置乱 (全部模型 × 2 个 C)
  python spinal_cv_v4a.py --config ... --out ... --equiv_fold 0           # D 与 D_orth 同 C 重拟合等价性 (8 个 C)"""
import os, sys, json, time, argparse, platform, resource
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spcorr as S
import spinal_devfold as SD
import spinal_cv_v2 as V
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

T0 = time.time()
def P(*a):
    print(f"[{time.time()-T0:8.1f}s]", *a, flush=True)

MODELS = ["C_arr", "C_match", "D", "D_plus", "D_orth"]
R2 = np.sqrt(2.0)


def spatial_blocks(E_all, T, pz):
    z = E_all[:, :pz]; m = T @ z; mu = np.broadcast_to(z.mean(0, keepdims=True), z.shape)
    d = m - mu
    return dict(x=E_all, m=m, mu=np.array(mu), d=d, u=d / R2, v=(m + mu) / R2)


def design(B, model):
    if model == "C_arr": return np.c_[B["x"], B["d"]]
    if model == "C_match": return np.c_[B["x"], B["u"]]
    if model == "D": return np.c_[B["x"], B["mu"], B["m"]]
    if model == "D_plus": return np.c_[B["x"], B["d"], B["v"]]
    if model == "D_orth": return np.c_[B["x"], B["u"], B["v"]]
    raise ValueError(model)


def fit_task(Ftr, ytr, atr, Fev, C_, nC, ev_y, ev_mouse, ev_sec, keep, want_coef=False):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        m = LogisticRegression(C=C_, max_iter=3000).fit(Ftr, ytr, sample_weight=atr)
    L = np.full((len(Fev), nC), -np.inf); L[:, m.classes_] = m.predict_log_proba(Fev)
    info = dict(fit_s=time.time() - t0, n_iter=int(np.max(m.n_iter_)), conv_warn=int(sum(issubclass(x.category, ConvergenceWarning) for x in w)))
    if want_coef:
        info["coef"] = m.coef_.copy(); info["intercept"] = m.intercept_.copy(); info["classes"] = m.classes_.copy()
    if keep:
        return (L if want_coef else L.astype(np.float32)), info      # 等价性自检保留 float64
    return V.score_mice(ev_y, L.argmax(1), ev_mouse, ev_sec), info


def build_data(cfg):
    L0 = SD.load_data(cfg); KEEP = L0["KEEP"]; ci = {c: i for i, c in enumerate(KEEP)}
    DATA = {}
    for i, s in enumerate(sorted(L0["DATA"])):
        d = L0["DATA"].pop(s)
        keep = d["tot"] >= cfg["min_counts"]
        X = d["counts_common"][keep].astype(np.float32)
        sz = np.asarray(X.sum(1), dtype=np.float64).ravel(); X = (sp.diags((1e4 / np.maximum(sz, 1e-12)).astype(np.float32)) @ X).tocsr()
        X.data = np.log1p(X.data).astype(np.float32)
        y = np.array([ci.get(l, -1) for l in d["lab"][keep]]); xy = d["xy"][keep]
        a, b = S.knn_edges(xy, cfg["k"]); T, _ = S.row_normalize(S.adjacency(a, b, len(xy)))
        DATA[s] = dict(mouse=d["mouse"], genotype=d["genotype"], age=d["age"], xy=xy, y=y, expr=X, T=T)
    return DATA, KEEP


def prepare(DATA, tr_mice, ev_mice, cfg):
    """训练鼠 → 评估鼠: 只用训练鼠有标签点拟合 HVG / 标准化 / PCA, 投影全部点, 构造各块。"""
    trS = sorted(s for s, d in DATA.items() if d["mouse"] in tr_mice); evS = sorted(s for s, d in DATA.items() if d["mouse"] in ev_mice)
    lab = lambda d: d["y"] >= 0
    Xtr = sp.vstack([DATA[s]["expr"][lab(DATA[s])] for s in trS]).tocsr()
    hv = V.hvg_seurat_lowmem(Xtr, cfg["n_hvg"]); Etr = Xtr[:, hv].toarray().astype(np.float32); del Xtr
    scl = StandardScaler().fit(Etr); pca = PCA(cfg["npc"], random_state=42).fit(scl.transform(Etr)); del Etr
    def stack(secs):
        Bl = {k: [] for k in ("x", "m", "mu", "d", "u", "v")}; y, mouse, sec, idx = [], [], [], []
        for s in secs:
            d = DATA[s]
            E_all = pca.transform(scl.transform(d["expr"][:, hv].toarray().astype(np.float32))).astype(np.float64)
            B = spatial_blocks(E_all, d["T"], cfg["pz"]); k = lab(d)
            for kk in Bl:
                Bl[kk].append(B[kk][k])
            y.append(d["y"][k]); mouse += [d["mouse"]] * int(k.sum()); sec += [s] * int(k.sum()); idx.append(np.where(k)[0])
        return dict(B={k: np.vstack(v) for k, v in Bl.items()}, y=np.concatenate(y), mouse=np.array(mouse, dtype=object),
                    sec=np.array(sec, dtype=object), idx=idx, secs=secs)
    return stack(trS), stack(evS)


def run_pipeline(DATA, KEEP, tr_mice, ev_mice, models, Cgrid, cfg, n_jobs, keep, want_coef=False):
    from joblib import Parallel, delayed
    t0 = time.time(); nC = len(KEEP)
    TR, EV = prepare(DATA, tr_mice, ev_mice, cfg)
    a = V.weights(TR["y"], TR["mouse"])
    jobs = [(m, ci, delayed(fit_task)(design(TR["B"], m), TR["y"], a, design(EV["B"], m), C_, nC, EV["y"], EV["mouse"], EV["sec"], keep, want_coef))
            for m in models for ci, C_ in enumerate(Cgrid)]
    out = Parallel(n_jobs=n_jobs)(j for _, _, j in jobs)
    res = {}
    for (m, ci, _), r in zip(jobs, out):
        res.setdefault(m, {})[ci] = r
    meta = dict(n_train_mice=len(tr_mice), n_eval_mice=len(ev_mice), n_train_spots=len(TR["y"]), n_eval_spots=len(EV["y"]),
                seconds=time.time() - t0, n_fits=len(jobs))
    return res, TR, EV, a, meta


def objective(F, y, a, coef, intercept, classes, C_):
    """sklearn 多类 logistic 的目标: C · Σ a_i CE_i + ½‖W‖² (截距不惩罚)。"""
    Z = F @ coef.T + intercept; Z = Z - Z.max(1, keepdims=True); lp = Z - np.log(np.exp(Z).sum(1, keepdims=True))
    pos = np.searchsorted(classes, y)
    return float(C_ * -(a * lp[np.arange(len(y)), pos]).sum() + 0.5 * (coef ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--folds", default=None); ap.add_argument("--noleak_fold", type=int, default=None); ap.add_argument("--equiv_fold", type=int, default=None)
    args = ap.parse_args(); cfg = json.load(open(args.config)); os.makedirs(args.out, exist_ok=True)
    folds = [int(x) for x in args.folds.split(",")] if args.folds else cfg["folds"]
    Cgrid = cfg["C_grid"]; models = cfg.get("models", MODELS)
    env = dict(python=platform.python_version(), numpy=np.__version__, scipy=__import__("scipy").__version__, sklearn=__import__("sklearn").__version__,
               pandas=pd.__version__, numba=__import__("numba").__version__, host=platform.node(), cpus=os.cpu_count())
    P("环境", env)
    DATA, KEEP = build_data(cfg)
    mice = pd.DataFrame([(d["mouse"], d["genotype"], d["age"]) for d in DATA.values()], columns=["mouse", "genotype", "age"]).drop_duplicates("mouse")
    mice = mice.sort_values(["genotype", "age", "mouse"]).reset_index(drop=True); mice["fold"] = np.arange(len(mice)) % cfg["nfold"]
    mice.to_csv(os.path.join(args.out, "fold_assignment.csv"), index=False); FOLD = dict(zip(mice.mouse, mice.fold))
    P(f"数据: {len(DATA)} 个 section, {len(FOLD)} 只鼠, {len(KEEP)} 类")

    def split(f):
        return {m for m, k in FOLD.items() if k != f}, {m for m, k in FOLD.items() if k == f}

    if args.noleak_fold is not None:
        f = args.noleak_fold; train, test = split(f); Cg = cfg.get("noleak_C_grid", Cgrid[:2])
        r1, _, E1, _, m1 = run_pipeline(DATA, KEEP, train, test, models, Cg, cfg, args.n_jobs, keep=True)
        D2 = dict(DATA); rng = np.random.default_rng(0)
        for s, d in DATA.items():
            if d["mouse"] in test:
                d2 = dict(d); y = d["y"].copy(); k = y >= 0; y[k] = rng.permutation(y[k]); d2["y"] = y; D2[s] = d2
        r2, _, E2, _, _ = run_pipeline(D2, KEEP, train, test, models, Cg, cfg, args.n_jobs, keep=True)
        R = pd.DataFrame([dict(method=m, C=Cg[c], max_abs_diff=float(np.nanmax(np.abs(np.where(np.isfinite(r1[m][c][0]), r1[m][c][0], 0) -
                                                                                     np.where(np.isfinite(r2[m][c][0]), r2[m][c][0], 0)))),
                               same_eval_order=bool(np.array_equal(E1["sec"], E2["sec"]))) for m in r1 for c in r1[m]])
        R.to_csv(os.path.join(args.out, f"noleak_fold{f}.csv"), index=False); print(R.to_string())
        ok = bool((R.max_abs_diff == 0).all() and R.same_eval_order.all())
        P(f"标签置乱 (fold {f}): 全部 logits 逐位相同 = {ok}"); raise SystemExit(0 if ok else 1)

    if args.equiv_fold is not None:      # D 与 D_orth: 同一目标的数值检查 (不评估、不报告成绩)
        f = args.equiv_fold; train, test = split(f)
        res, TR, EV, a, meta = run_pipeline(DATA, KEEP, train, test, ["D", "D_orth"], Cgrid, cfg, args.n_jobs, keep=True, want_coef=True)
        rows = equiv_rows(res, TR, EV, a, Cgrid)
        R = pd.DataFrame(rows); R.to_csv(os.path.join(args.out, f"equiv_fold{f}.csv"), index=False)
        with pd.option_context("display.float_format", "{:.3e}".format, "display.width", 250):
            print(R.to_string())
        ok = bool(R.pass_all.all()); P(f"D ≡ D_orth 等价性 (fold {f}): 全部通过 = {ok}"); raise SystemExit(0 if ok else 1)

    json.dump(dict(config=cfg, folds=folds, models=models, env=env), open(os.path.join(args.out, "protocol_used.json"), "w"), indent=1, ensure_ascii=False)
    inner_rows, outer_sel, outer_curve, sel_rows, meta_rows, audit_rows, warn_rows = [], [], [], [], [], [], []
    for f in folds:
        tf = time.time(); train, test = split(f); train, test = sorted(train), sorted(test)
        rng = np.random.default_rng(cfg["seed"] + 101 * f); tm = np.array(train, dtype=object); rng.shuffle(tm)   # 与第二、三轮相同
        groups = [sorted(tm[i::cfg["n_inner"]]) for i in range(cfg["n_inner"])]
        for gi, g in enumerate(groups):
            itr = [m for m in train if m not in g]
            audit_rows.append(dict(fold=f, inner=gi, train_mice=";".join(itr), val_mice=";".join(g), test_mice=";".join(test)))
            res, _, _, _, meta = run_pipeline(DATA, KEEP, set(itr), set(g), models, Cgrid, cfg, args.n_jobs, keep=False)
            meta_rows.append(dict(fold=f, stage=f"inner{gi}", **meta))
            for m, dd in res.items():
                for ci, (sc, info) in dd.items():
                    warn_rows.append(dict(fold=f, stage=f"inner{gi}", method=m, C=Cgrid[ci], **{k: v for k, v in info.items() if k in ("n_iter", "conv_warn", "fit_s")}))
                    for mo, (pri, sec_) in sc.items():
                        inner_rows.append(dict(fold=f, inner=gi, method=m, cand=ci, C=Cgrid[ci], mouse=mo, primary=pri, secondary=sec_))
            P(f"折 {f} 内层 {gi + 1}/{len(groups)} 完成 ({meta['seconds']:.0f}s)")
        IN = pd.DataFrame([r for r in inner_rows if r["fold"] == f]); chosen = {}
        for m in models:
            sc = IN[IN.method == m].groupby("cand").primary.mean().sort_index()
            best = int(sc.index[np.argmax(sc.values > sc.max() - 1e-9)]); chosen[m] = best          # 最小的 C (候选按 C 升序)
            sel_rows.append(dict(fold=f, method=m, cand=best, C=Cgrid[best], inner_primary=float(sc.max())))
        res, TR, EV, a, meta = run_pipeline(DATA, KEEP, set(train), set(test), models, Cgrid, cfg, args.n_jobs, keep=True)
        meta_rows.append(dict(fold=f, stage="outer", **meta))
        cols = {}
        for m in models:
            for ci, C_ in enumerate(Cgrid):
                L, info = res[m][ci]; cols[(m, ci)] = L
                warn_rows.append(dict(fold=f, stage="outer", method=m, C=C_, **{k: v for k, v in info.items() if k in ("n_iter", "conv_warn", "fit_s")}))
                for mo, (pri, sec_) in V.score_mice(EV["y"], L.argmax(1), EV["mouse"], EV["sec"]).items():
                    outer_curve.append(dict(fold=f, method=m, C=C_, mouse=mo, primary=pri, secondary=sec_))
                    if ci == chosen[m]:
                        outer_sel.append(dict(fold=f, method=m, C=C_, mouse=mo, primary=pri, secondary=sec_))
        # 点级: 每个模型 × 每个 C 的硬标签; 选中的 C 另列; float32 对数概率
        xy = np.vstack([DATA[s]["xy"][idx] for s, idx in zip(EV["secs"], EV["idx"])])
        pts = pd.DataFrame(dict(fold=f, section=EV["sec"], mouse=EV["mouse"], x=xy[:, 0], y_coord=xy[:, 1], y_true=[KEEP[i] for i in EV["y"]]))
        for m in models:
            pts[f"pred_{m}"] = [KEEP[i] for i in cols[(m, chosen[m])].argmax(1)]
            for ci, C_ in enumerate(Cgrid):
                pts[f"pred_{m}_C{C_:g}"] = [KEEP[i] for i in cols[(m, ci)].argmax(1)]
        pts.to_csv(os.path.join(args.out, f"points_fold{f}.csv.gz"), index=False)
        np.savez_compressed(os.path.join(args.out, f"logprobs_fold{f}.npz"), classes=np.array(KEEP), C_grid=np.array(Cgrid),
                            **{f"{m}_C{C_:g}": cols[(m, ci)].astype(np.float32) for m in models for ci, C_ in enumerate(Cgrid)})
        rows = []
        for s in np.unique(EV["sec"]):
            ks = EV["sec"] == s
            for c in np.unique(EV["y"][ks]):
                kc = ks & (EV["y"] == c)
                r = dict(fold=f, section=s, mouse=EV["mouse"][ks][0], cls=KEEP[c], n_true=int(kc.sum()))
                for m in models:
                    r[f"correct_{m}"] = int((cols[(m, chosen[m])][kc].argmax(1) == c).sum())
                rows.append(r)
        pd.DataFrame(rows).to_csv(os.path.join(args.out, f"array_class_counts_fold{f}.csv"), index=False)
        rows = []
        for s in np.unique(EV["sec"]):
            ks = EV["sec"] == s
            for c in np.unique(EV["y"][ks]):
                kc = ks & (EV["y"] == c)
                r = dict(fold=f, section=s, mouse=EV["mouse"][ks][0], cls=KEEP[c], n_true=int(kc.sum()))
                for m in models:
                    for ci, C_ in enumerate(Cgrid):
                        r[f"correct_{m}_C{C_:g}"] = int((cols[(m, ci)][kc].argmax(1) == c).sum())
                rows.append(r)
        pd.DataFrame(rows).to_csv(os.path.join(args.out, f"curve_array_class_counts_fold{f}.csv"), index=False)
        for name, tab in (("inner_scores", inner_rows), ("outer_per_mouse", outer_sel), ("outer_curve_per_mouse", outer_curve), ("selected", sel_rows),
                          ("pipeline_meta", meta_rows), ("split_audit", audit_rows), ("fit_warnings", warn_rows)):
            pd.DataFrame(tab).to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
        P(f"===== 折 {f} 完成, {time.time()-tf:.0f}s; 峰值内存 {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB")
    json.dump(dict(env=env, total_seconds=time.time() - T0, peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6),
              open(os.path.join(args.out, "run_info.json"), "w"), indent=1)
    P("全部完成")


def equiv_rows(res, TR, EV, a, Cgrid, tol_obj_rel=1e-6, tol_logit=1e-3, tie_gap=1e-3):
    """预先写定的容差: 目标值相对差 < 1e-6; 折外 logit 最大绝对差 < 1e-3; 最高类不同只允许出现在前两名差 < 1e-3 的点。"""
    rows = []
    FtrD, FtrO = design(TR["B"], "D"), design(TR["B"], "D_orth")
    p = TR["B"]["x"].shape[1]; q = TR["B"]["mu"].shape[1]
    for ci, C_ in enumerate(Cgrid):
        LD, iD = res["D"][ci]; LO, iO = res["D_orth"][ci]
        # 代数变换: 把 D 的系数变到 [x,u,v] 参数化, 在 D_orth 设计上重算
        W = iD["coef"]; Wx, Wa, Wm = W[:, :p], W[:, p:p + q], W[:, p + q:]
        Wt = np.c_[Wx, (Wm - Wa) / R2, (Wm + Wa) / R2]
        lg_D = FtrD @ W.T + iD["intercept"]; lg_T = FtrO @ Wt.T + iD["intercept"]
        objD = objective(FtrD, TR["y"], a, W, iD["intercept"], iD["classes"], C_)
        objT = objective(FtrO, TR["y"], a, Wt, iD["intercept"], iD["classes"], C_)
        objO = objective(FtrO, TR["y"], a, iO["coef"], iO["intercept"], iO["classes"], C_)
        fin = np.isfinite(LD) & np.isfinite(LO)
        dmax = float(np.abs(LD[fin].astype(np.float64) - LO[fin].astype(np.float64)).max())
        pD, pO = LD.argmax(1), LO.argmax(1); diff = pD != pO
        srt = np.sort(np.where(np.isfinite(LD), LD, -np.inf), 1); gap = srt[:, -1] - srt[:, -2]
        rel = abs(objD - objO) / abs(objD)
        r = dict(C=C_, algebra_logit_maxdiff=float(np.abs(lg_D - lg_T).max()), algebra_obj_diff=abs(objD - objT),
                 obj_D=objD, obj_Dorth=objO, obj_rel_diff=rel, refit_eval_logit_maxdiff=dmax, n_pred_diff=int(diff.sum()),
                 n_pred_diff_not_near_tie=int((diff & (gap >= tie_gap)).sum()), n_iter_D=iD["n_iter"], n_iter_Dorth=iO["n_iter"],
                 conv_warn_D=iD["conv_warn"], conv_warn_Dorth=iO["conv_warn"])
        r["pass_algebra"] = r["algebra_logit_maxdiff"] < 1e-9 and r["algebra_obj_diff"] < 1e-6 * abs(objD)
        r["pass_refit"] = rel < tol_obj_rel and dmax < tol_logit and r["n_pred_diff_not_near_tie"] == 0
        r["pass_all"] = r["pass_algebra"] and r["pass_refit"]
        rows.append(r)
    return rows


if __name__ == "__main__":
    main()
