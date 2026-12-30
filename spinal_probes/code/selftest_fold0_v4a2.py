# -*- coding: utf-8 -*-
"""第四轮 A 真实数据 fold 0 数值自检的判读 (只读 spinal_cv_v4a2.py --folds 0 的输出与第三轮归档; 不计算任何比较或效应)。
检查:
  1. 第三轮复现 (M, fold 0, 初始解): C_arr 与 D 的内层分数 (8 个 C × 内层验证鼠)、所选 C、折外逐点预测、逐鼠主次评分
     与 results/v3 完全一致 (评分差 < 1e-12, 预测逐点相同)。
  2. 全部拟合的退出状态与数值验收 (A1–A3) 汇总; 状态 2 的数目与梯度; 监测量 (Newton 步 logit 改变、CG 残差)。
  3. D ≡ D_orth (精细解) 自检。
  4. 精细解 vs 初始解: 所选 C 是否改变、折外最高类改变的点数 (只数点, 不算评分差的统计)。
  5. 计时: 各阶段耗时与每个拟合的 CPU 时间, 外推三套方案完整十折的预计耗时 (推导值)。
用法: python selftest_fold0_v4a2.py --res ../results/v4a2_selftest_M_fold0 --v3 ../results/v3 --n_jobs 20"""
import os, sys, json, argparse
import numpy as np, pandas as pd


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", required=True); ap.add_argument("--v3", required=True); ap.add_argument("--n_jobs", type=int, default=20)
    a = ap.parse_args(); out = []; pd.set_option("display.width", 250)
    def rec(name, ok, detail=""):
        out.append(dict(check=name, ok=bool(ok), detail=str(detail))); print(("PASS " if ok else "FAIL ") + name, detail, flush=True)
    f = 0
    IN = pd.read_csv(os.path.join(a.res, "inner_scores_fold0.csv"), dtype={"mouse": str}); SEL = pd.read_csv(os.path.join(a.res, "selected_fold0.csv"))
    OP = pd.read_csv(os.path.join(a.res, "outer_per_mouse_fold0.csv"), dtype={"mouse": str}); FR = pd.read_csv(os.path.join(a.res, "fit_records_fold0.csv"))
    PT = pd.read_csv(os.path.join(a.res, "points_fold0.csv.gz"), dtype={"mouse": str}); EQ = pd.read_csv(os.path.join(a.res, "dorth_equiv_fold0.csv"))
    MT = pd.read_csv(os.path.join(a.res, "pipeline_meta_fold0.csv"))
    v3i = pd.read_csv(os.path.join(a.v3, "inner_scores.csv"), dtype={"mouse": str}); v3s = pd.read_csv(os.path.join(a.v3, "selected.csv"))
    v3o = pd.read_csv(os.path.join(a.v3, "outer_per_mouse.csv"), dtype={"mouse": str}); v3p = pd.read_csv(os.path.join(a.v3, "points_fold0.csv.gz"), dtype={"mouse": str})
    for m in ("C_arr", "D"):
        x = IN[(IN.solution == "initial") & (IN.method == m)][["inner", "C", "mouse", "primary", "secondary"]]
        y = v3i[(v3i.fold == f) & (v3i.method == m)][["inner", "C", "mouse", "primary", "secondary"]]
        j = x.merge(y, on=["inner", "C", "mouse"], how="outer", suffixes=("", "_v3"), indicator=True)
        d = float(max((j.primary - j.primary_v3).abs().max(), (j.secondary - j.secondary_v3).abs().max()))
        rec(f"第三轮复现 {m}: 内层分数 ({len(j)} 行)", (j._merge == "both").all() and d < 1e-12, f"最大差 {d:.2e}")
        c4 = SEL[(SEL.solution == "initial") & (SEL.method == m)].C.iloc[0]; c3 = v3s[(v3s.fold == f) & (v3s.method == m)].C.iloc[0]
        rec(f"第三轮复现 {m}: 所选 C", c4 == c3, f"本次 {c4} / 第三轮 {c3}")
        x = OP[(OP.solution == "initial") & (OP.method == m)].set_index("mouse"); y = v3o[(v3o.fold == f) & (v3o.method == m)].set_index("mouse")
        d = float(max((x.primary - y.primary.reindex(x.index)).abs().max(), (x.secondary - y.secondary.reindex(x.index)).abs().max()))
        rec(f"第三轮复现 {m}: 折外逐鼠评分 ({len(x)} 鼠)", len(x) == len(y) and d < 1e-12, f"最大差 {d:.2e}")
        j = PT[["section", "x", "y_coord", f"pred_{m}_sel_init"]].merge(v3p[["section", "x", "y_coord", f"pred_{m}"]], on=["section", "x", "y_coord"], how="outer", indicator=True)
        rec(f"第三轮复现 {m}: 折外逐点预测 ({len(j)} 点)", (j._merge == "both").all() and (j[f"pred_{m}_sel_init"] == j[f"pred_{m}"]).all(),
            f"不同 {int((j[f'pred_{m}_sel_init'] != j[f'pred_{m}']).sum())}")
    rec("全部拟合通过数值验收 (A1–A3) 且退出状态为 0 或 2", FR.verdict.isin(["accepted", "accepted_with_warning"]).all(),
        f"{FR.verdict.value_counts().to_dict()}; 状态 {FR.refine_status.value_counts().to_dict()}")
    print(FR.groupby(["stage", "refine_status"]).agg(n=("model", "size"), gmax_max=("refine_gmax", "max"), g2_max=("refine_g2", "max"),
                                                    newton_logit_max=("newton_step_logit_max", "max"), cg_res_max=("cg_rel_residual", "max")).to_string())
    print("状态 2 的消息:", FR[FR.refine_status == 2].refine_message.unique().tolist(), "; 警告:", FR.refine_warnings.dropna().unique().tolist()[:3])
    print("监测量: Newton 步 logit 改变 > 1e-6 的拟合数", int((FR.newton_step_logit_max > 1e-6).sum()), "; CG 未达相对残差 1e-8 的拟合数", int((FR.cg_rel_residual >= 1e-8).sum()))
    print("初始解收敛警告:", int(FR.init_conv_warn.sum()), "; 目标相对改善 最大", FR.obj_rel_change.max(), "最小", FR.obj_rel_change.min())
    T = EQ[EQ.solution == "refined"]
    rec("D ≡ D_orth (精细解, 8 个 C)", (T.eval_logprob_maxdiff < 1e-5).all() and (T.train_logit_centered_maxdiff < 1e-5).all() and (T.obj_rel_diff < 1e-10).all(),
        f"折外 log 概率最大差 {T.eval_logprob_maxdiff.max():.2e}; 目标相对差 {T.obj_rel_diff.max():.2e}")
    s = SEL.pivot(index="method", columns="solution", values="C"); print("所选 C (fold 0):"); print(s.to_string())
    ch = []
    for m in ("C_arr", "C_match", "D", "D_plus"):
        pre = f"pred_{m}_C"
        for C in sorted({float(c[len(pre):].rsplit("_", 1)[0]) for c in PT.columns if c.startswith(pre)}):
            ch.append(dict(method=m, C=C, n_points_changed=int((PT[f"pred_{m}_C{C:g}_ref"] != PT[f"pred_{m}_C{C:g}_init"]).sum())))
    CH = pd.DataFrame(ch).pivot(index="method", columns="C", values="n_points_changed"); print(f"精细解 vs 初始解: 折外最高类改变的点数 (共 {len(PT)} 点)"); print(CH.to_string())
    # 计时与外推 (推导值)
    cpu = FR.groupby("stage")[["t_init", "t_refine"]].sum().sum(axis=1); wall = MT.set_index("stage").seconds
    print("各阶段墙钟秒:", wall.round(0).to_dict(), "; 拟合 CPU 秒:", cpu.round(0).to_dict())
    fold_wall = float(json.load(open(os.path.join(a.res, "fold0_done.json")))["seconds"]); est = dict(M=fold_wall * 10, G=fold_wall * 10, Q=fold_wall * 10 * 70339 / 77654)
    print(f"外推 (推导, 按 fold 0 墙钟 {fold_wall:.0f}s × 10 折; Q 按评分点比例缩放): " + ", ".join(f"{k} ≈ {v/3600:.1f} h" for k, v in est.items()) +
          f"; 合计 ≈ {sum(est.values())/3600:.1f} h (n_jobs={a.n_jobs}; 各折训练规模相近, 不同折的拟合迭代数会有差异)")
    R = pd.DataFrame(out); R.to_csv(os.path.join(a.res, "selftest_fold0_checks.csv"), index=False)
    json.dump(dict(fold0_wall_s=fold_wall, est_hours={k: v / 3600 for k, v in est.items()}), open(os.path.join(a.res, "selftest_fold0_timing.json"), "w"), indent=1)
    print(f"\n真实 fold 0 自检: {int(R.ok.sum())}/{len(R)} 通过"); sys.exit(0 if R.ok.all() else 1)


if __name__ == "__main__":
    main()
