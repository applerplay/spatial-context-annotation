# -*- coding: utf-8 -*-
"""第四轮 A 正式运行程序 (docs/12_第四轮A协议_待冻结.md)。spinal_cv_v4a.py (草案版) 原样保留, 本程序只从中复用
数据读取 / 预处理 / 特征块 / 设计矩阵 (build_data, prepare, design), 不改其内容。
与草案版的区别:
  - 名单: 直接读取 make_splits_v4a.py 生成的 M / Q / G 名单 (sections.csv, folds.csv, inner.csv, point_keys.csv.gz),
    不再自行排序分折或洗牌内层; 逐次断言 section、鼠、折、内层、评分点键 (section, x, y, 真值类) 与 11 类覆盖。
  - 求解: 每个拟合先得第三轮相同的 lbfgs 初始解, 再做 float64 trust-ncg 精细求解并按 solver_v4a2 的数值验收标准检查;
    内层选 C、外层评分、同 C 曲线全部用精细解 (主结果); 初始解的预测、内层分数与选 C 另行完整保留 (第三轮复现与数值敏感性)。
    任一拟合未通过验收或退出状态异常 → 写出拟合记录后以非零状态停止, 不回退。
  - D_orth 只在外层拟合, 与 D 做等价性自检 (8 个 C), 不进入内层、不进入任何比较。
  - 预测类别一律在 float64 log 概率上取 argmax, 再转 float32 归档。
模式:
  --check_lists           只读数据与名单, 对全部外折和内层做断言, 不拟合
  --noleak_fold f         外层折 f: 全部 5 个模型 × noleak_C_grid, 置乱测试鼠标签前后初始与精细 log 概率必须逐位相同
  --equiv_fold f          外层折 f: D 与 D_orth 在八点 C 下的等价性 (初始解与精细解分别报告)
  (默认) 完整运行       --folds 可选子集; --resume 允许在同一输出目录续跑 (代码、配置、名单的哈希必须一致)
用法 (WSL, spatial_diff, code 目录):
  python spinal_cv_v4a2.py --config ../configs/spinal_cv_v4a2.json --splits ../results/v4a_splits --scheme M --out ../results/v4a2_M --n_jobs 20"""
import os, sys, json, time, argparse, platform, hashlib, glob, resource
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spinal_cv_v4a as A
import spinal_cv_v2 as V
import solver_v4a2 as SV

T0 = time.time()
def P(*a):
    print(f"[{time.time()-T0:8.1f}s]", *a, flush=True)

FORMAL = ["C_arr", "C_match", "D", "D_plus"]
SELF = "D_orth"
CODE_FILES = ["spinal_cv_v4a2.py", "solver_v4a2.py", "spinal_cv_v4a.py", "spinal_cv_v2.py", "spinal_devfold.py", "spcorr.py"]


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


class Lists:
    def __init__(self, splits, scheme):
        d = os.path.join(splits, scheme)
        self.dir = d
        self.sections = pd.read_csv(os.path.join(d, "sections.csv"), dtype={"mouse": str})
        self.folds = pd.read_csv(os.path.join(d, "folds.csv"), dtype={"mouse": str})
        self.inner = pd.read_csv(os.path.join(d, "inner.csv"), dtype={"mouse": str})
        self.keys = pd.read_csv(os.path.join(d, "point_keys.csv.gz"), dtype={"mouse": str})
        self.keys_sha = open(os.path.join(d, "point_keys.sha256")).read().strip()
        self.fold = dict(zip(self.folds.mouse, self.folds.fold))
        self.fold_M = dict(zip(self.folds.mouse, self.folds.fold_M))
        self.inner_of = {(int(f), m): int(g) for f, m, g in zip(self.inner.fold, self.inner.mouse, self.inner.inner)}
        assert self.sections.section.is_unique and self.folds.mouse.is_unique
        assert not self.inner.duplicated(["fold", "mouse"]).any()
        assert not self.keys.duplicated(["section", "x", "y_coord"]).any()

    def hashes(self):
        return {f: md5(os.path.join(self.dir, f)) for f in ("sections.csv", "folds.csv", "inner.csv", "point_keys.csv.gz")}


def check_data_vs_lists(DATA, KEEP, L):
    """DATA 已限制到名单 section; 断言鼠、评分点键与真值类和名单完全一致。"""
    secs = sorted(DATA); assert secs == sorted(L.sections.section), "section 集合与名单不符"
    for s, m in zip(L.sections.section, L.sections.mouse):
        assert DATA[s]["mouse"] == m, f"{s} 的鼠与名单不符"
    assert set(d["mouse"] for d in DATA.values()) == set(L.fold), "鼠集合与 folds.csv 不符"
    rows = []
    for s in secs:
        d = DATA[s]; k = d["y"] >= 0
        rows.append(pd.DataFrame(dict(section=s, x=d["xy"][k, 0], y_coord=d["xy"][k, 1], y_true=np.array(KEEP, dtype=object)[d["y"][k]])))
    got = pd.concat(rows, ignore_index=True)
    assert len(got) == len(L.keys), f"评分点数 {len(got)} ≠ 名单 {len(L.keys)}"
    mg = got.merge(L.keys, on=["section", "x", "y_coord"], how="outer", indicator=True, suffixes=("", "_list"))
    assert (mg._merge == "both").all(), f"评分点键不一致: {mg._merge.value_counts().to_dict()}"
    assert (mg.y_true == mg.y_true_list).all(), "评分点真值类与名单不符"
    return len(got)


def split_sets(L, f):
    mice = sorted(L.fold)
    test = [m for m in mice if L.fold[m] == f]; train = [m for m in mice if L.fold[m] != f]
    groups = [[m for m in train if L.inner_of[(f, m)] == g] for g in range(3)]
    assert sorted(sum(groups, [])) == sorted(train), f"fold {f}: 内层名单未覆盖全部训练鼠"
    assert all(len(g) > 0 for g in groups) and len(test) > 0
    return train, test, groups


def class_cover(DATA, mice):
    ms = set(mice); return len(set(np.concatenate([d["y"][d["y"] >= 0] for d in DATA.values() if d["mouse"] in ms])))


def run_stage(DATA, KEEP, tr, ev, models, Cgrid, cfg, n_jobs, keep):
    from joblib import Parallel, delayed
    t0 = time.time(); nC = len(KEEP)
    TR, EV = A.prepare(DATA, set(tr), set(ev), cfg); a = V.weights(TR["y"], TR["mouse"])
    DES = {m: (A.design(TR["B"], m), A.design(EV["B"], m)) for m in models}
    jobs = [(m, C_) for m in models for C_ in Cgrid]
    out = Parallel(n_jobs=n_jobs)(delayed(SV.fit_refine)(m, C_, DES[m][0], TR["y"], a, DES[m][1], nC, None, False) for m, C_ in jobs)
    res = {}
    for (m, C_), o in zip(jobs, out):
        r = dict(info=o["info"], pred0=o["pred0"], pred1=o["pred1"])
        if keep:
            r.update(L0=o["L0"], L1=o["L1"], W0=o["W0"], b0=o["b0"], W1=o["W1"], b1=o["b1"], classes=o["classes"])
        res[(m, C_)] = r
    return res, TR, EV, a, DES, time.time() - t0


def stop_if_failed(res, records, out, tag):
    bad = [r["info"] for r in res.values() if r["info"]["verdict"].startswith("stop")]
    if bad:
        pd.DataFrame(records).to_csv(os.path.join(out, "fit_records.csv"), index=False)
        pd.DataFrame(bad).to_csv(os.path.join(out, f"FAILED_{tag}.csv"), index=False)
        P(f"!!! {tag}: {len(bad)} 个拟合未通过数值验收或退出状态异常, 已写出记录并停止"); raise SystemExit(2)


def equiv_rows(res, TR, EV, DES, Cgrid, nC):
    """D 与 D_orth: 训练 logits (原始 / 按行中心化)、折外 log 概率、目标、预测; 初始解与精细解分别报告。"""
    p = TR["B"]["x"].shape[1]; q = TR["B"]["mu"].shape[1]; R2 = np.sqrt(2.0); rows = []
    FtrD, FevD = DES["D"]; FtrO, FevO = DES[SELF]
    for C_ in Cgrid:
        oD, oO = res[("D", C_)], res[(SELF, C_)]
        for sol, k in (("initial", "0"), ("refined", "1")):
            WD, bD, WO, bO = oD["W" + k], oD["b" + k], oO["W" + k], oO["b" + k]
            Wx, Wa, Wm = WD[:, :p], WD[:, p:p + q], WD[:, p + q:]; WT = np.c_[Wx, (Wm - Wa) / R2, (Wm + Wa) / R2]
            ZD, ZT, ZO = SV.logits(FtrD, WD, bD), SV.logits(FtrO, WT, bD), SV.logits(FtrO, WO, bO)
            LD, LO = oD["L" + k], oO["L" + k]; fin = np.isfinite(LD) & np.isfinite(LO)
            srt = np.sort(np.where(np.isfinite(LD), LD, -np.inf), 1); gap = srt[:, -1] - srt[:, -2]; diff = LD.argmax(1) != LO.argmax(1)
            fD = oD["info"]["init_obj" if k == "0" else "refine_obj"]; fO = oO["info"]["init_obj" if k == "0" else "refine_obj"]
            rows.append(dict(C=C_, solution=sol, algebra_train_logit_maxdiff=float(np.abs(ZD - ZT).max()),
                             train_logit_raw_maxdiff=float(np.abs(ZD - ZO).max()), train_logit_centered_maxdiff=float(np.abs(SV.cen(ZD) - SV.cen(ZO)).max()),
                             eval_logprob_maxdiff=float(np.abs(LD[fin] - LO[fin]).max()), eval_argmax_diff=int(diff.sum()),
                             eval_argmax_diff_not_near_tie=int((diff & (gap >= 1e-3)).sum()), obj_rel_diff=abs(fD - fO) / max(1.0, abs(fD))))
    R = pd.DataFrame(rows); T = R[R.solution == "refined"]
    # 预写判据 (与 diag_equiv_refine_v4a.py 相同): 精细解 logprob < 1e-5, 中心化训练 logits < 1e-5, 目标相对差 < 1e-10, 代数 < 1e-9
    ok = bool((T.eval_logprob_maxdiff < 1e-5).all() and (T.train_logit_centered_maxdiff < 1e-5).all() and (T.obj_rel_diff < 1e-10).all()
              and (R.algebra_train_logit_maxdiff < 1e-9).all())
    return R, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--splits", required=True); ap.add_argument("--scheme", required=True, choices=["M", "Q", "G"])
    ap.add_argument("--out", required=True); ap.add_argument("--n_jobs", type=int, default=8); ap.add_argument("--folds", default=None)
    ap.add_argument("--check_lists", action="store_true"); ap.add_argument("--noleak_fold", type=int, default=None); ap.add_argument("--equiv_fold", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(); cfg = json.load(open(args.config)); here = os.path.dirname(os.path.abspath(__file__))
    Cgrid = cfg["C_grid"]; L = Lists(args.splits, args.scheme)
    env = dict(python=platform.python_version(), numpy=np.__version__, scipy=__import__("scipy").__version__, sklearn=__import__("sklearn").__version__,
               pandas=pd.__version__, host=platform.node(), cpus=os.cpu_count())
    stamp = dict(scheme=args.scheme, config=cfg, code_md5={f: md5(os.path.join(here, f)) for f in CODE_FILES}, lists_md5=L.hashes(),
                 point_keys_sha256=L.keys_sha, accept=SV.ACCEPT, gtol_internal=SV.GTOL_INTERNAL, maxiter=SV.MAXITER, env=env)
    if os.path.exists(args.out):
        if not args.resume:
            sys.exit(f"输出目录 {args.out} 已存在 (续跑请加 --resume)")
        old = json.load(open(os.path.join(args.out, "protocol_used.json")))
        for k in ("scheme", "config", "code_md5", "lists_md5", "point_keys_sha256", "accept"):
            if old[k] != stamp[k]:
                sys.exit(f"续跑被拒: {k} 与已有运行不同")
    else:
        os.makedirs(args.out); json.dump(stamp, open(os.path.join(args.out, "protocol_used.json"), "w"), indent=1, ensure_ascii=False)
    P("环境", env); P("方案", args.scheme, "名单哈希", L.keys_sha[:16])

    DATA, KEEP = A.build_data(cfg)
    NCL = cfg.get("n_classes", 11); assert len(KEEP) == NCL, KEEP
    DATA = {s: d for s, d in DATA.items() if s in set(L.sections.section)}
    n_pts = check_data_vs_lists(DATA, KEEP, L)
    P(f"数据与名单一致: {len(DATA)} 个 section, {len(L.fold)} 只鼠, 评分点 {n_pts}, {NCL} 类")
    audit = []
    for f in range(cfg["nfold"]):
        train, test, groups = split_sets(L, f)
        assert class_cover(DATA, train) == NCL, f"fold {f} 外层训练集缺类"
        for gi, g in enumerate(groups):
            itr = [m for m in train if m not in g]
            assert class_cover(DATA, itr) == NCL, f"fold {f} inner {gi} 训练集缺类"
            assert not (set(itr) & set(g)) and not (set(itr) & set(test)) and not (set(g) & set(test))
            audit.append(dict(fold=f, inner=gi, train_mice=";".join(itr), val_mice=";".join(g), test_mice=";".join(test)))
    pd.DataFrame(audit).to_csv(os.path.join(args.out, "split_audit.csv"), index=False)
    P(f"全部外折与内层: 名单完整, 训练/验证/测试互斥, 每个训练集含 {NCL} 类")
    if args.check_lists:
        P("check_lists 完成"); return

    if args.noleak_fold is not None:
        f = args.noleak_fold; train, test, _ = split_sets(L, f); Cg = cfg["noleak_C_grid"]; models = FORMAL + [SELF]
        r1, _, E1, _, _, _ = run_stage(DATA, KEEP, train, test, models, Cg, cfg, args.n_jobs, keep=True)
        D2 = dict(DATA); rng = np.random.default_rng(0)
        for s, d in DATA.items():
            if d["mouse"] in set(test):
                d2 = dict(d); y = d["y"].copy(); k = y >= 0; y[k] = rng.permutation(y[k]); d2["y"] = y; D2[s] = d2
        r2, _, E2, _, _, _ = run_stage(D2, KEEP, train, test, models, Cg, cfg, args.n_jobs, keep=True)
        rows = []
        for key in r1:
            for sol in ("L0", "L1"):
                x1, x2 = r1[key][sol], r2[key][sol]
                rows.append(dict(method=key[0], C=key[1], solution={"L0": "initial", "L1": "refined"}[sol],
                                 max_abs_diff=float(np.nanmax(np.abs(np.where(np.isfinite(x1), x1, 0) - np.where(np.isfinite(x2), x2, 0)))),
                                 same_eval_order=bool(np.array_equal(E1["sec"], E2["sec"])), verdict1=r1[key]["info"]["verdict"], verdict2=r2[key]["info"]["verdict"]))
        R = pd.DataFrame(rows); R.to_csv(os.path.join(args.out, f"noleak_fold{f}.csv"), index=False); print(R.to_string())
        recs = [dict(stage="noleak_orig", **r["info"]) for r in r1.values()] + [dict(stage="noleak_perm", **r["info"]) for r in r2.values()]
        pd.DataFrame(recs).to_csv(os.path.join(args.out, f"noleak_fit_records_fold{f}.csv"), index=False)
        ok = bool((R.max_abs_diff == 0).all() and R.same_eval_order.all())
        P(f"标签置乱 (fold {f}): 初始与精细 log 概率逐位相同 = {ok}; 验收: {pd.Series([x['verdict'] for x in recs]).value_counts().to_dict()}")
        raise SystemExit(0 if ok else 1)

    if args.equiv_fold is not None:
        f = args.equiv_fold; train, test, _ = split_sets(L, f)
        res, TR, EV, a, DES, sec = run_stage(DATA, KEEP, train, test, ["D", SELF], Cgrid, cfg, args.n_jobs, keep=True)
        R, ok = equiv_rows(res, TR, EV, DES, Cgrid, len(KEEP)); R.to_csv(os.path.join(args.out, f"equiv_fold{f}.csv"), index=False)
        pd.DataFrame([r["info"] for r in res.values()]).to_csv(os.path.join(args.out, f"equiv_fit_records_fold{f}.csv"), index=False)
        with pd.option_context("display.float_format", "{:.3e}".format, "display.width", 250):
            print(R.to_string())
        P(f"D ≡ D_orth (fold {f}, 精细解, 预写判据) = {ok}"); raise SystemExit(0 if ok else 1)

    # ---------------- 完整运行 ----------------
    folds = [int(x) for x in args.folds.split(",")] if args.folds else cfg["folds"]
    nC = len(KEEP)
    for f in folds:
        done = os.path.join(args.out, f"fold{f}_done.json")
        if os.path.exists(done):
            P(f"fold {f} 已完成, 跳过"); continue
        tf = time.time(); train, test, groups = split_sets(L, f)
        records, inner_rows, meta = [], [], []
        for gi, g in enumerate(groups):
            itr = [m for m in train if m not in g]
            res, TR, EV, a, DES, sec = run_stage(DATA, KEEP, itr, g, FORMAL, Cgrid, cfg, args.n_jobs, keep=False)
            meta.append(dict(fold=f, stage=f"inner{gi}", n_train_spots=len(TR["y"]), n_eval_spots=len(EV["y"]), seconds=sec, n_fits=len(res)))
            for (m, C_), r in res.items():
                records.append(dict(fold=f, stage=f"inner{gi}", **r["info"]))
                for sol, pr in (("refined", r["pred1"]), ("initial", r["pred0"])):
                    for mo, (pri, sec_) in V.score_mice(EV["y"], pr, EV["mouse"], EV["sec"]).items():
                        inner_rows.append(dict(solution=sol, fold=f, inner=gi, method=m, C=C_, mouse=mo, primary=pri, secondary=sec_))
            stop_if_failed(res, records, args.out, f"fold{f}_inner{gi}")
            P(f"fold {f} 内层 {gi + 1}/3 完成 ({sec:.0f}s)")
        IN = pd.DataFrame(inner_rows); sel = []
        for sol in ("refined", "initial"):
            for m in FORMAL:
                sc = IN[(IN.solution == sol) & (IN.method == m)].groupby("C").primary.mean().sort_index()
                best = float(sc.index[np.argmax(sc.values > sc.max() - 1e-9)])        # 与第三轮相同: 差 < 1e-9 时取最小 C
                sel.append(dict(solution=sol, fold=f, method=m, C=best, inner_primary=float(sc.max())))
        SEL = pd.DataFrame(sel); chosen = {(r.solution, r.method): r.C for r in SEL.itertuples()}
        res, TR, EV, a, DES, sec = run_stage(DATA, KEEP, train, test, FORMAL + [SELF], Cgrid, cfg, args.n_jobs, keep=True)
        meta.append(dict(fold=f, stage="outer", n_train_spots=len(TR["y"]), n_eval_spots=len(EV["y"]), seconds=sec, n_fits=len(res)))
        for (m, C_), r in res.items():
            records.append(dict(fold=f, stage="outer", **r["info"]))
        stop_if_failed(res, records, args.out, f"fold{f}_outer")
        EQ, ok = equiv_rows(res, TR, EV, DES, Cgrid, nC); EQ.insert(0, "fold", f)
        EQ.to_csv(os.path.join(args.out, f"dorth_equiv_fold{f}.csv"), index=False)
        if not ok:
            pd.DataFrame(records).to_csv(os.path.join(args.out, f"fit_records_fold{f}.csv"), index=False)
            P(f"!!! fold {f}: D ≡ D_orth 自检未通过, 停止"); raise SystemExit(3)
        # 外层: 每个模型 × 每个 C 的初始与精细预测; 选中 C 两套; 逐鼠评分
        curve, outer = [], []
        xy = np.vstack([DATA[s]["xy"][idx] for s, idx in zip(EV["secs"], EV["idx"])])
        pts = pd.DataFrame(dict(fold=f, section=EV["sec"], mouse=EV["mouse"], x=xy[:, 0], y_coord=xy[:, 1], y_true=np.array(KEEP, dtype=object)[EV["y"]]))
        npz = {}
        for m in FORMAL:
            for C_ in Cgrid:
                r = res[(m, C_)]
                for sol, pr, Lk in (("refined", r["pred1"], "L1"), ("initial", r["pred0"], "L0")):
                    tag = "ref" if sol == "refined" else "init"
                    pts[f"pred_{m}_C{C_:g}_{tag}"] = np.array(KEEP, dtype=object)[pr]
                    npz[f"{m}_C{C_:g}_{tag}"] = r[Lk].astype(np.float32)
                    for mo, (pri, sec_) in V.score_mice(EV["y"], pr, EV["mouse"], EV["sec"]).items():
                        row = dict(solution=sol, fold=f, method=m, C=C_, mouse=mo, primary=pri, secondary=sec_)
                        curve.append(row)
                        if C_ == chosen[(sol, m)]:
                            outer.append(row)
            for sol, tag in (("refined", "ref"), ("initial", "init")):
                pts[f"pred_{m}_sel_{tag}"] = pts[f"pred_{m}_C{chosen[(sol, m)]:g}_{tag}"]
        for C_ in Cgrid:
            npz[f"{SELF}_C{C_:g}_ref"] = res[(SELF, C_)]["L1"].astype(np.float32)
        pts.to_csv(os.path.join(args.out, f"points_fold{f}.csv.gz"), index=False)
        np.savez_compressed(os.path.join(args.out, f"logprobs_fold{f}.npz"), classes=np.array(KEEP), C_grid=np.array(Cgrid), **npz)
        for name, rows in (("inner_scores", inner_rows), ("selected", sel), ("outer_per_mouse", outer), ("outer_curve_per_mouse", curve),
                           ("fit_records", records), ("pipeline_meta", meta)):
            pd.DataFrame(rows).to_csv(os.path.join(args.out, f"{name}_fold{f}.csv"), index=False)
        json.dump(dict(fold=f, seconds=time.time() - tf, n_fits=len(records), peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                       verdicts=pd.Series([r["verdict"] for r in records]).value_counts().to_dict()), open(done, "w"), indent=1)
        P(f"===== fold {f} 完成 {time.time()-tf:.0f}s; 拟合 {len(records)}; 验收 {pd.Series([r['verdict'] for r in records]).value_counts().to_dict()}")
    P("全部完成")


if __name__ == "__main__":
    main()
