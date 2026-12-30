# -*- coding: utf-8 -*-
"""第四轮 A 正式流程的合成数据自检 (不用真实数据)。
步骤:
  1. 用合成数据生成 M / Q / G 三套名单 (格式与 make_splits_v4a.py 相同; M 的内层按第三轮规则洗牌, 以便对照草案程序)。
  2. 三套 --check_lists; M 的 --noleak_fold 0 与 --equiv_fold 0。
  3. 三套完整运行 (nfold = 3) 与汇总; M 用草案程序 spinal_cv_v4a.py (lbfgs, 同一内层规则) 的结果当作"第三轮",
     检查初始解的 C_arr 与 D 能否逐位复现; Q 计算 M|Q。
  4. 失败注入: 名单点键缺一行 → 运行程序必须报错; 点文件缺一行 / 重复一行 → 汇总必须终止;
     数值验收阈值调到不可能满足 / maxiter = 1 → 运行程序写出 FAILED 记录并以状态 2 停止, 不回退。
用法: python test_v4a2_pipeline.py --fake <合成数据目录> --work <新工作目录>"""
import os, sys, json, glob, shutil, argparse, subprocess, hashlib
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import spinal_cv_v4a as A

PY = sys.executable
results = []


def rec(name, ok, detail=""):
    results.append(dict(test=name, ok=bool(ok), detail=str(detail))); print(("PASS " if ok else "FAIL ") + name, detail, flush=True)


def run(args, expect=0, log=None):
    p = subprocess.run([PY] + args, cwd=HERE, capture_output=True, text=True)
    if log:
        open(log, "w").write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    return p.returncode == expect if isinstance(expect, int) else p.returncode in expect, p


def write_lists(root, name, DATA, KEEP, fold, inner, group):
    d = os.path.join(root, name); os.makedirs(d)
    secs = sorted(DATA)
    pd.DataFrame(dict(section=secs, mouse=[DATA[s]["mouse"] for s in secs])).to_csv(os.path.join(d, "sections.csv"), index=False)
    mice = sorted(fold)
    gt = {DATA[s]["mouse"]: (DATA[s]["genotype"], DATA[s]["age"]) for s in secs}
    pd.DataFrame(dict(mouse=mice, genotype=[gt[m][0] for m in mice], age=[gt[m][1] for m in mice], fold=[fold[m] for m in mice],
                      fold_M=[fold[m] for m in mice], group_G=[group[m] for m in mice])).to_csv(os.path.join(d, "folds.csv"), index=False)
    pd.DataFrame([dict(fold=f, mouse=m, inner=g) for (f, m), g in sorted(inner.items())]).to_csv(os.path.join(d, "inner.csv"), index=False)
    rows = []
    for s in secs:
        k = DATA[s]["y"] >= 0
        rows.append(pd.DataFrame(dict(section=s, mouse=DATA[s]["mouse"], x=DATA[s]["xy"][k, 0], y_coord=DATA[s]["xy"][k, 1],
                                      y_true=np.array(KEEP, dtype=object)[DATA[s]["y"][k]])))
    pk = pd.concat(rows).sort_values(["section", "x", "y_coord"]); pk.to_csv(os.path.join(d, "point_keys.csv.gz"), index=False)
    open(os.path.join(d, "point_keys.sha256"), "w").write(hashlib.sha256(pk.to_csv(index=False).encode()).hexdigest() + "\n")
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fake", required=True); ap.add_argument("--work", required=True); ap.add_argument("--n_jobs", type=int, default=4)
    a = ap.parse_args()
    if os.path.exists(a.work):
        sys.exit("工作目录已存在")
    os.makedirs(a.work)
    cfg = json.load(open(os.path.join(a.fake, "cfg_v4a.json"))); cfg.update(nfold=3, folds=[0, 1, 2], n_classes=4, cache="", als_dir=os.path.abspath(a.fake))
    cfgp = os.path.join(a.work, "cfg.json"); json.dump(cfg, open(cfgp, "w"))
    DATA, KEEP = A.build_data(cfg); assert len(KEEP) == 4
    mice = pd.DataFrame([(d["mouse"], d["genotype"], d["age"]) for d in DATA.values()], columns=["mouse", "genotype", "age"]).drop_duplicates("mouse")
    mice = mice.sort_values(["genotype", "age", "mouse"]).reset_index(drop=True); mice["fold"] = np.arange(len(mice)) % cfg["nfold"]
    fold = dict(zip(mice.mouse, mice.fold)); inner = {}
    for f in range(cfg["nfold"]):
        train = sorted(m for m, k in fold.items() if k != f); rng = np.random.default_rng(cfg["seed"] + 101 * f); tm = np.array(train, dtype=object); rng.shuffle(tm)
        for gi in range(3):
            for m in tm[gi::3]:
                inner[(f, m)] = gi
    sp = os.path.join(a.work, "splits"); os.makedirs(sp)
    write_lists(sp, "M", DATA, KEEP, fold, inner, {m: i for i, m in enumerate(sorted(fold))})
    # Q: 去掉两只鼠的全部 section 和另一只鼠的一个 section
    allm = sorted(fold); drop_m = allm[:2]; part = allm[5]
    one = sorted(s for s, d in DATA.items() if d["mouse"] == part)[0]
    DQ = {s: d for s, d in DATA.items() if d["mouse"] not in drop_m and s != one}; keepm = {d["mouse"] for d in DQ.values()}
    write_lists(sp, "Q", DQ, KEEP, {m: fold[m] for m in keepm}, {k: g for k, g in inner.items() if k[1] in keepm}, {m: i for i, m in enumerate(sorted(keepm))})
    # G: 把两只分在不同折的同层鼠绑成一组 (与目标折中同层鼠互换), 内层同组
    st = {m: (r.genotype, r.age) for m, r in mice.set_index("mouse").iterrows()}
    m1 = allm[3]; m2 = next(m for m in allm if st[m] == st[m1] and fold[m] != fold[m1])
    m3 = next(m for m in allm if st[m] == st[m2] and fold[m] == fold[m1] and m not in (m1, m2))
    fG = dict(fold); fG[m2], fG[m3] = fold[m1], fold[m2]; iG = {}
    for f in range(cfg["nfold"]):
        train = sorted(m for m, k in fG.items() if k != f)
        for m in train:
            iG[(f, m)] = inner.get((f, m), inner.get((f, m3 if m == m2 else m2), 0))
        if m1 in train and m2 in train:
            iG[(f, m2)] = iG[(f, m1)]
        for gi in range(3):
            if not any(iG[(f, m)] == gi for m in train):
                x = next(m for m in train if m not in (m1, m2)); iG[(f, x)] = gi
    grp = {m: i for i, m in enumerate(sorted(fG))}; grp[m2] = grp[m1]
    write_lists(sp, "G", DATA, KEEP, fG, iG, grp)
    rec("合成名单生成", True, f"30 鼠 / 3 折; Q 去 {drop_m} 与 {one}; G 绑定 {m1}+{m2} (互换 {m3})")

    R = lambda *x: os.path.join(a.work, *x)
    for s in ("M", "Q", "G"):
        ok, p = run(["spinal_cv_v4a2.py", "--config", cfgp, "--splits", sp, "--scheme", s, "--out", R(f"chk_{s}"), "--check_lists"], log=R(f"chk_{s}.log"))
        rec(f"{s} --check_lists", ok, p.stdout.strip().splitlines()[-1] if p.stdout else p.stderr[-300:])
    ok, p = run(["spinal_cv_v4a2.py", "--config", cfgp, "--splits", sp, "--scheme", "M", "--out", R("noleak"), "--noleak_fold", "0", "--n_jobs", str(a.n_jobs)], log=R("noleak.log"))
    rec("M 标签置乱 fold 0 (初始与精细逐位相同)", ok, p.stdout.strip().splitlines()[-1])
    ok, p = run(["spinal_cv_v4a2.py", "--config", cfgp, "--splits", sp, "--scheme", "M", "--out", R("equiv"), "--equiv_fold", "0", "--n_jobs", str(a.n_jobs)], log=R("equiv.log"))
    rec("M D ≡ D_orth fold 0 (精细解)", ok, p.stdout.strip().splitlines()[-1])
    # 草案程序 (第三轮式 lbfgs; 同一内层规则) 作为复现对照
    cfg3 = dict(cfg); cfg3["models"] = ["C_arr", "D"]; c3 = R("cfg_v3like.json"); json.dump(cfg3, open(c3, "w"))
    ok, p = run(["spinal_cv_v4a.py", "--config", c3, "--out", R("v3like"), "--n_jobs", str(a.n_jobs)], log=R("v3like.log"))
    ok2, p2 = run(["summarize_v4a.py", "--res", R("v3like"), "--boot", "200"], expect=(0, 1), log=R("v3like_sum.log"))
    rec("草案程序对照运行", ok and os.path.exists(R("v3like", "rescored_per_mouse.csv")))
    for s in ("M", "Q", "G"):
        ok, p = run(["spinal_cv_v4a2.py", "--config", cfgp, "--splits", sp, "--scheme", s, "--out", R(f"run_{s}"), "--n_jobs", str(a.n_jobs)], log=R(f"run_{s}.log"))
        rec(f"{s} 完整运行 (3 折)", ok, p.stdout.strip().splitlines()[-1] if ok else p.stderr[-500:])
    ok, p = run(["summarize_v4a2.py", "--res", R("run_M"), "--splits", sp, "--scheme", "M", "--v3", R("v3like"), "--boot", "500"], log=R("sum_M.log"))
    rec("M 汇总 (独立评分核对)", ok, "" if ok else p.stdout[-500:] + p.stderr[-500:])
    if ok:
        rp = pd.read_csv(R("run_M", "summary_round3_reproduction.csv"))
        rec("初始解复现草案程序的 C_arr 与 D (选 C 全同, 逐点预测相同, 逐鼠评分差 < 1e-12)", rp.reproduced.all(), rp.to_dict("records"))
    ok, p = run(["summarize_v4a2.py", "--res", R("run_Q"), "--splits", sp, "--scheme", "Q", "--m_res", R("run_M"), "--boot", "500"], log=R("sum_Q.log"))
    rec("Q 汇总 + M|Q", ok and os.path.exists(R("run_Q", "summary_MQ_rescored_per_mouse.csv")), "" if ok else p.stdout[-500:] + p.stderr[-500:])
    ok, p = run(["summarize_v4a2.py", "--res", R("run_G"), "--splits", sp, "--scheme", "G", "--boot", "500"], log=R("sum_G.log"))
    rec("G 汇总 (按组重采样)", ok and (pd.read_csv(R("run_G", "summary_contrasts.csv")).resample_unit == "组").all(), "" if ok else p.stdout[-500:] + p.stderr[-500:])
    # M|Q 手工核对: 某只鼠在 M 中去掉一个 section 后重新平均
    if os.path.exists(R("run_Q", "summary_MQ_rescored_per_mouse.csv")):
        mq = pd.read_csv(R("run_Q", "summary_MQ_rescored_per_mouse.csv"), dtype={"mouse": str})
        Pm = pd.concat([pd.read_csv(f, dtype={"mouse": str}) for f in sorted(glob.glob(R("run_M", "points_fold*.csv.gz")))])
        t = Pm[(Pm.mouse == part) & (Pm.section != one)]; worst = 0.0; n = 0
        for col in [c for c in Pm.columns if c.startswith("pred_") and c.endswith("_ref")]:
            man = np.mean([np.mean([np.mean(g[col].values[g.y_true.values == c] == c) for c in np.unique(g.y_true)]) for _, g in t.groupby("section")])
            m_, rest = col[5:-4].split("_C", 1) if "_C" in col[5:-4] else (col[5:-8], "sel")
            got = mq[(mq.mouse == part) & (mq.method == m_) & (mq.C.astype(str) == (rest if rest == "sel" else str(float(rest)))) & (mq.solution == "refined")].primary
            worst = max(worst, abs(man - got.iloc[0])); n += 1
        rec("M|Q 按保留 section 在鼠内重新平均 (手工核对全部精细解列)", worst < 1e-12 and n == 36, f"{n} 列, 最大差 {worst}")
    # ---- 失败注入 ----
    bad = os.path.join(a.work, "splits_bad"); shutil.copytree(sp, bad)
    k = pd.read_csv(os.path.join(bad, "M", "point_keys.csv.gz")); k.iloc[1:].to_csv(os.path.join(bad, "M", "point_keys.csv.gz"), index=False)
    ok, p = run(["spinal_cv_v4a2.py", "--config", cfgp, "--splits", bad, "--scheme", "M", "--out", R("bad_keys"), "--check_lists"], expect=1, log=R("bad_keys.log"))
    rec("名单缺一个点键 → 运行程序报错", ok and "评分点" in p.stderr, p.stderr.strip().splitlines()[-1] if p.stderr else "")
    for kind in ("missing", "dup"):
        cp = R(f"run_M_{kind}"); shutil.copytree(R("run_M"), cp)
        f0 = os.path.join(cp, "points_fold0.csv.gz"); d0 = pd.read_csv(f0, dtype={"mouse": str})
        (d0.iloc[1:] if kind == "missing" else pd.concat([d0, d0.iloc[:1]])).to_csv(f0, index=False)
        ok, p = run(["summarize_v4a2.py", "--res", cp, "--splits", sp, "--scheme", "M", "--boot", "50"], expect=2, log=cp + ".log")
        rec(f"点文件{'缺一行' if kind == 'missing' else '重复一行'} → 汇总终止", ok, [l for l in p.stdout.splitlines() if "终止" in l][:1])
    # 数值验收失败 / 退出状态异常: 进程内运行 (n_jobs = 1, joblib 顺序执行), 修改阈值后应写出 FAILED 并以 2 停止
    import solver_v4a2 as SV, spinal_cv_v4a2 as RUN
    for tag, patch in (("A1 阈值不可满足", lambda: SV.ACCEPT.update(gmax=1e-300)), ("maxiter = 1 (退出状态 1)", lambda: setattr(SV, "MAXITER", 1))):
        saved = (dict(SV.ACCEPT), SV.MAXITER); patch()
        out = R("fail_" + ("A1" if "A1" in tag else "maxiter")); code = None
        sys.argv = ["x", "--config", cfgp, "--splits", sp, "--scheme", "M", "--out", out, "--folds", "0", "--n_jobs", "1"]
        try:
            RUN.main()
        except SystemExit as e:
            code = e.code
        SV.ACCEPT.clear(); SV.ACCEPT.update(saved[0]); SV.MAXITER = saved[1]
        fails = glob.glob(os.path.join(out, "FAILED_*.csv"))
        rec(f"{tag} → 写出 FAILED 记录并以状态 2 停止, 无完成标记", code == 2 and len(fails) == 1 and not glob.glob(os.path.join(out, "fold*_done.json")),
            f"exit={code}; {os.path.basename(fails[0]) if fails else ''}; verdicts={pd.read_csv(fails[0]).verdict.unique().tolist() if fails else ''}")
    T = pd.DataFrame(results); T.to_csv(os.path.join(a.work, "test_results.csv"), index=False)
    print(f"\n合成数据自检: {int(T.ok.sum())}/{len(T)} 通过"); sys.exit(0 if T.ok.all() else 1)


if __name__ == "__main__":
    main()
