# -*- coding: utf-8 -*-
"""第四轮 A · 三套名单 M / Q / G 的独立生成与自检 (2026-12-14; 按 docs/12A 第 1 部分; 不拟合模型, 不读预测, 不计算评分)。
12A 所称附件 (12A_第7节决策附件/) 不在本机, 本脚本从下列输入独立重算, 再与 12A 正文数字对照:
  --qc   results/v4_qc_wsl/section_qc.csv      (345 个 section; Moran's I、建图点数、评分点数、原折号)
  --meta results/v4_qc_wsl/metadata_joined.csv (样本 → 鼠、Slide、捕获区、文库 ID)
  --v3   results/v3/                           (fold_assignment.csv、split_audit.csv 的原内外折; points_fold*.csv.gz 只取
                                               section, x, y_coord, y_true 四列作评分点键, 不读任何 pred_ 列)
规则 (12A 7.1):
  M: 原 67 鼠 / 345 section / 原外十折 / 每个外折的原内三组 (取自 split_audit.csv)。
  Q: 排除 moran_logdepth < 0.10 且 moran_myelin < 0.10 的整份 section (未四舍五入值); 鼠无剩余 section 才移除;
     原折号与原内层名单各自与剩余鼠取交集, 不重新排序、不重新洗牌。
  G: 鼠与 Slide、捕获区、非空文库 ID 的连通分量为组; 外层把同组鼠放到同一外折, 内层把同组鼠放到同一内层组。
     外层: 组内保留 ID 字符串最小的鼠所在折, 其余成员移入该折, 并与目标折中同基因型×年龄的单鼠组成员互换
           (候选按 ID 字符串升序取第一个), 保持各折基因型×年龄构成。
     内层: 每个外折内, 只重排含多鼠组成员的基因型×年龄层; 各内层组每层鼠数与原内层相同; 在所有满足 "同组同内层"
           的分配中, 最小化可比较训练鼠 (同时在 M 与 G 训练集中) 内层组号改变的数目; 同分时取按鼠 ID 字符串升序
           排列的组号序列字典序最小者。
输出 (--out 必须是新目录): {M,Q,G}/sections.csv, folds.csv, inner.csv, point_keys.csv.gz, point_keys.sha256;
  checks.csv (逐项断言及结果), summary.csv, groups_G.csv。任一断言失败时以非零状态退出。
用法 (桌面 shell 或 WSL):
  python make_splits_v4a.py --qc ../results/v4_qc_wsl/section_qc.csv --meta ../results/v4_qc_wsl/metadata_joined.csv \
         --v3 ../results/v3 --out ../results/v4a_splits"""
import os, sys, glob, json, hashlib, argparse, itertools
import numpy as np, pandas as pd

THR = 0.10
N_CLASSES = 11


def distinct_perms(labels):
    """多重集的全部不同排列 (按字典序)。"""
    labels = sorted(labels)
    def rec(rem):
        if not rem:
            yield ()
            return
        seen = set()
        for i, l in enumerate(rem):
            if l in seen:
                continue
            seen.add(l)
            for t in rec(rem[:i] + rem[i + 1:]):
                yield (l,) + t
    yield from rec(labels)


def main():
    ap = argparse.ArgumentParser()
    for k in ("qc", "meta", "v3", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"输出目录 {a.out} 已存在")
    checks = []
    def chk(name, cond, detail=""):
        checks.append(dict(check=name, ok=bool(cond), detail=str(detail)))

    S = pd.read_csv(a.qc, dtype={"mouse": str})
    MD = pd.read_csv(a.meta, dtype=str)
    FA = pd.read_csv(os.path.join(a.v3, "fold_assignment.csv"), dtype={"mouse": str})
    SA = pd.read_csv(os.path.join(a.v3, "split_audit.csv"), dtype=str)
    SA["fold"] = SA.fold.astype(int); SA["inner"] = SA.inner.astype(int)
    P = pd.concat([pd.read_csv(f, usecols=["fold", "section", "mouse", "x", "y_coord", "y_true"], dtype={"mouse": str})
                   for f in sorted(glob.glob(os.path.join(a.v3, "points_fold*.csv.gz")))], ignore_index=True)
    strat = FA.set_index("mouse")[["genotype", "age"]].astype(str).agg(" ".join, axis=1).to_dict()
    fold0 = FA.set_index("mouse").fold.to_dict()

    # ---------- 基本一致性 ----------
    chk("section 数 = 345", len(S) == 345, len(S)); chk("鼠数 = 67", S.mouse.nunique() == 67, S.mouse.nunique())
    chk("section 唯一", S.section.is_unique)
    chk("质控表折号 = 第三轮 fold_assignment", (S.fold == S.mouse.map(fold0)).all())
    chk("Moran 两指标无缺失", S[["moran_logdepth", "moran_myelin"]].notna().all().all())
    chk("评分点 = 77,654 (点文件)", len(P) == 77654, len(P))
    key = ["section", "x", "y_coord"]
    chk("评分点键 (section,x,y) 唯一", not P.duplicated(key).any(), int(P.duplicated(key).sum()))
    npts = P.groupby("section").size()
    chk("逐 section 评分点数 = 质控表 n_scored", (S.set_index("section").n_scored == npts.reindex(S.section).values).all())
    chk("点文件的鼠 = 质控表的鼠", (P.mouse == P.section.map(S.set_index("section").mouse)).all())
    chk("点文件类别数 = 11", P.y_true.nunique() == N_CLASSES, sorted(P.y_true.unique()))
    # 原内层与原外层
    for f in range(10):
        test = set(FA.mouse[FA.fold == f]); allm = set(FA.mouse)
        rows = SA[SA.fold == f]
        vals = [set(r.split(";")) for r in rows.val_mice]
        chk(f"M 原内层 fold{f}: 3 组互斥且并集 = 训练鼠", len(rows) == 3 and sum(map(len, vals)) == len(set().union(*vals)) and set().union(*vals) == allm - test)
        chk(f"M 原内层 fold{f}: 测试鼠记录一致", all(set(t.split(";")) == test for t in rows.test_mice))
        chk(f"M 原内层 fold{f}: 训练 = 外训练 − 验证", all(set(tr.split(";")) == (allm - test - v) for tr, v in zip(rows.train_mice, vals)))
    inner0 = {(int(r.fold), m): int(r.inner) for r in SA.itertuples() for m in r.val_mice.split(";")}

    # ---------- 方案定义 ----------
    S["flag_Q"] = (S.moran_logdepth < THR) & (S.moran_myelin < THR)
    schemes = {}
    # M
    schemes["M"] = dict(sections=S.section.tolist(), fold=dict(fold0), inner=dict(inner0))
    # Q
    keepS = S[~S.flag_Q]; keepM = set(keepS.mouse)
    schemes["Q"] = dict(sections=keepS.section.tolist(), fold={m: fold0[m] for m in keepM},
                        inner={(f, m): g for (f, m), g in inner0.items() if m in keepM})
    # 现有代码的重排规则对 Q 的影响 (仅报告)
    qm = FA[FA.mouse.isin(keepM)].sort_values(["genotype", "age", "mouse"]).reset_index(drop=True)
    resort_moved = int((qm.mouse.map(fold0) != (np.arange(len(qm)) % 10)).sum())
    # G: 连通分量
    md = MD[MD.sample_name.isin(S.section)].copy()
    chk("元数据覆盖全部 345 section", len(md) == 345, len(md))
    md["slide"] = md.arr_id.str.rsplit("_", n=1).str[0]
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(x, y):
        parent[find(x)] = find(y)
    for r in md.itertuples():
        m = "m:" + r.mouse
        union(m, "s:" + r.slide); union(m, "a:" + r.arr_id)
        if isinstance(r.library_ID, str) and r.library_ID.strip():
            union(m, "l:" + r.library_ID)
    comp = {}
    for m in sorted(S.mouse.unique()):
        comp.setdefault(find("m:" + m), []).append(m)
    groups = sorted([sorted(v) for v in comp.values()], key=lambda g: g[0])
    multi = [g for g in groups if len(g) > 1]
    gid = {m: i for i, g in enumerate(groups) for m in g}
    # 外层
    foldG = dict(fold0); swaps = []
    for g in multi:
        keep_m = g[0]; tf = foldG[keep_m]
        for m in g[1:]:
            if foldG[m] == tf:
                continue
            src = foldG[m]
            cand = sorted(x for x, k in foldG.items() if k == tf and strat[x] == strat[m] and len(groups[gid[x]]) == 1)
            if not cand:
                sys.exit(f"G 外层: 折 {tf} 中没有与 {m} 同层的单鼠组可互换")
            c = cand[0]; foldG[m], foldG[c] = tf, src; swaps.append(f"{m}↔{c} ({strat[m]}; {m}: {src}→{tf}, {c}: {tf}→{src})")
    # 内层
    innerG = {}; n_comp, n_changed, inner_log = 0, 0, []
    allm = sorted(S.mouse.unique())
    for f in range(10):
        trM = {m for m in allm if fold0[m] != f}; trG = {m for m in allm if foldG[m] != f}
        # 先把 M 的内层带过来: 可比较鼠保留原组号; 新进训练集的鼠暂不分配
        base = {m: inner0[(f, m)] for m in trG if m in trM}
        new = sorted(trG - trM)
        multi_in = [g for g in multi if set(g) <= trG]
        strata = sorted({strat[m] for g in multi_in for m in g})
        if not multi_in:
            for m in new:
                sys.exit("未预期: 无多鼠组的折出现新训练鼠")
            innerG.update({(f, m): g for m, g in base.items()}); continue
        # 各层原组数 (用 M 的内层, 层内鼠数在 M 与 G 训练集中相同, 已在下方断言)
        free = sorted([m for m in trG if strat[m] in strata], key=str)
        cnt_M = {s: sorted(inner0[(f, m)] for m in trM if strat[m] == s) for s in strata}
        cnt_G = {s: sorted(m for m in trG if strat[m] == s) for s in strata}
        assert all(len(cnt_M[s]) == len(cnt_G[s]) for s in strata)
        per_stratum = {s: list(distinct_perms(cnt_M[s])) for s in strata}
        best = None
        for combo in itertools.product(*[per_stratum[s] for s in strata]):
            asg = {}
            for s, labs in zip(strata, combo):
                for m, l in zip(cnt_G[s], labs):
                    asg[m] = l
            if any(len({asg.get(m, base.get(m)) for m in g}) > 1 for g in multi_in):
                continue
            ch = sum(1 for m in free if m in base and asg[m] != base[m])
            seq = tuple(asg[m] for m in free)
            if best is None or (ch, seq) < best[0]:
                best = ((ch, seq), dict(asg))
        if best is None:
            sys.exit(f"G 内层 fold{f}: 无可行分配")
        a_ = dict(base); a_.update(best[1])
        innerG.update({(f, m): g for m, g in a_.items()})
        inner_log.append(dict(fold=f, strata=";".join(strata), n_free=len(free), changed=best[0][0]))
    for f in range(10):
        trM = {m for m in allm if fold0[m] != f}; trG = {m for m in allm if foldG[m] != f}
        comp_m = trM & trG; n_comp += len(comp_m)
        n_changed += sum(innerG[(f, m)] != inner0[(f, m)] for m in comp_m)
    schemes["G"] = dict(sections=S.section.tolist(), fold=foldG, inner=innerG)

    # ---------- 输出与逐方案检查 ----------
    os.makedirs(a.out)
    Ssec = S.set_index("section"); lab_by_sec = P.groupby("section").y_true.apply(set).to_dict()
    summ = []
    for name, sc in schemes.items():
        d = os.path.join(a.out, name); os.makedirs(d)
        secs = sc["sections"]; mice = sorted({Ssec.mouse[s] for s in secs})
        sec_df = S[S.section.isin(secs)][["section", "mouse", "fold", "n_spots_kept", "n_scored", "moran_logdepth", "moran_myelin", "flag_Q"]].copy()
        sec_df["fold_scheme"] = sec_df.mouse.map(sc["fold"]); sec_df.to_csv(os.path.join(d, "sections.csv"), index=False)
        pd.DataFrame(dict(mouse=mice, genotype=[strat[m].split()[0] for m in mice], age=[strat[m].split()[1] for m in mice],
                          fold=[sc["fold"][m] for m in mice], fold_M=[fold0[m] for m in mice],
                          group_G=[gid[m] for m in mice])).to_csv(os.path.join(d, "folds.csv"), index=False)
        inn = pd.DataFrame([dict(fold=f, mouse=m, inner=g) for (f, m), g in sorted(sc["inner"].items(), key=lambda t: (t[0][0], str(t[0][1])))])
        inn.to_csv(os.path.join(d, "inner.csv"), index=False)
        pk = P[P.section.isin(secs)][["section", "mouse", "x", "y_coord", "y_true"]].sort_values(["section", "x", "y_coord"])
        pk.to_csv(os.path.join(d, "point_keys.csv.gz"), index=False)
        h = hashlib.sha256("\n".join(f"{r.section}\t{r.x!r}\t{r.y_coord!r}\t{r.y_true}" for r in pk.itertuples()).encode()).hexdigest()
        open(os.path.join(d, "point_keys.sha256"), "w").write(h + "\n")
        # 断言
        chk(f"{name}: section 无重复", len(secs) == len(set(secs)))
        chk(f"{name}: 每只鼠有折号且唯一", set(sc["fold"]) == set(mice))
        chk(f"{name}: 评分点键无重复", not pk.duplicated(["section", "x", "y_coord"]).any())
        chk(f"{name}: 评分点数 = section 评分点之和", len(pk) == int(sec_df.n_scored.sum()), (len(pk), int(sec_df.n_scored.sum())))
        lost = 0
        for f in range(10):
            te = [m for m in mice if sc["fold"][m] == f]; tr = [m for m in mice if sc["fold"][m] != f]
            chk(f"{name} fold{f}: 内层覆盖全部训练鼠且仅一次", sorted(m for (ff, m) in sc["inner"] if ff == f) == sorted(tr))
            for gi in range(3):
                val = [m for m in tr if sc["inner"][(f, m)] == gi]; itr = [m for m in tr if sc["inner"][(f, m)] != gi]
                if not val:
                    lost += 1
                cls = set().union(*[lab_by_sec[s] for s in secs if Ssec.mouse[s] in itr]) if itr else set()
                chk(f"{name} fold{f} inner{gi}: 内层训练集含 11 类", len(cls) == N_CLASSES, len(cls))
                chk(f"{name} fold{f} inner{gi}: 验证组非空", len(val) > 0, len(val))
            cls = set().union(*[lab_by_sec[s] for s in secs if Ssec.mouse[s] in tr])
            chk(f"{name} fold{f}: 外层训练集含 11 类", len(cls) == N_CLASSES, len(cls))
            chk(f"{name} fold{f}: 测试鼠非空", len(te) > 0, len(te))
            if name == "G":
                for g in multi:
                    folds_g = {sc["fold"][m] for m in g}
                    chk(f"G fold{f}: 组 {'/'.join(g)} 外层不跨界", len(folds_g) == 1)
                    if all(sc["fold"][m] != f for m in g):
                        chk(f"G fold{f}: 组 {'/'.join(g)} 内层同组", len({sc["inner"][(f, m)] for m in g}) == 1)
            # 每折基因型×年龄构成与 M 相同 (G)
            if name == "G":
                cm = sorted(strat[m] for m in mice if fold0[m] == f); cg = sorted(strat[m] for m in mice if sc["fold"][m] == f)
                chk(f"G fold{f}: 外层测试鼠基因型×年龄构成与 M 相同", cm == cg)
        summ.append(dict(scheme=name, mice=len(mice), sections=len(secs), graph_points=int(sec_df.n_spots_kept.sum()),
                         scored_points=len(pk), point_keys_sha256=h[:16], mice_excluding_M_fold0=sum(fold0[m] != 0 for m in mice),
                         test_mice_per_fold=";".join(str(sum(sc["fold"][m] == f for m in mice)) for f in range(10))))
    SU = pd.DataFrame(summ); SU.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    pd.DataFrame([dict(group=i, mice=";".join(g), n=len(g)) for i, g in enumerate(groups)]).to_csv(os.path.join(a.out, "groups_G.csv"), index=False)
    # 与 12A 正文数字对照
    sq = SU.set_index("scheme")
    exp = [("M 鼠/section/建图点/评分点", (67, 345, 84139, 77654), tuple(sq.loc["M", ["mice", "sections", "graph_points", "scored_points"]])),
           ("Q 鼠/section/建图点/评分点", (61, 315, 76228, 70339), tuple(sq.loc["Q", ["mice", "sections", "graph_points", "scored_points"]])),
           ("G 鼠/section/建图点/评分点", (67, 345, 84139, 77654), tuple(sq.loc["G", ["mice", "sections", "graph_points", "scored_points"]])),
           ("Q 标记 section / 评分点", (30, 7315), (int(S.flag_Q.sum()), int(S[S.flag_Q].n_scored.sum()))),
           ("G 组数 / 多鼠组", (65, "765/794;766/792"), (len(groups), ";".join("/".join(g) for g in multi))),
           ("G 外层互换", "794↔1238;792↔1248", ";".join(s.split(" ")[0] for s in swaps)),
           ("G 可比外训练位置 / 内层改变", (599, 18), (n_comp, n_changed)),
           ("去掉原 fold 0 后鼠数 M/Q/G", (60, 54, 60), tuple(sq.loc[["M", "Q", "G"], "mice_excluding_M_fold0"])),
           ("按现有代码重排 Q 换折鼠数", 38, resort_moved)]
    for nm, e, o in exp:
        o = tuple(int(x) if isinstance(x, (np.integer,)) else x for x in o) if isinstance(o, tuple) else o
        chk("对照 12A: " + nm, str(e) == str(o), f"12A={e}; 本次={o}")
    # 文库与共片记录
    nonempty = md.library_ID.dropna().str.strip(); nonempty = nonempty[nonempty != ""]
    allmd = MD.copy(); allmd["slide"] = allmd.arr_id.str.rsplit("_", n=1).str[0]
    lib_all = allmd.library_ID.dropna(); lib_all = lib_all[lib_all.str.strip() != ""]
    miss = allmd[allmd.library_ID.isna() | (allmd.library_ID.astype(str).str.strip() == "")][["sample_name", "mouse", "arr_id"]]
    chk("对照 12A: 元数据 Slide / 捕获区 / 非空文库 ID (全部 348 样本)", (allmd.slide.nunique(), allmd.arr_id.nunique(), lib_all.nunique()) == (85, 334, 331),
        (allmd.slide.nunique(), allmd.arr_id.nunique(), lib_all.nunique()))
    chk("对照 12A: 文库 ID 缺失记录 = 1310 的 L7CN68_D1/E1/E2", sorted(miss.sample_name) == ["L7CN68_D1", "L7CN68_E1", "L7CN68_E2"],
        ";".join(f"{r.sample_name}({r.mouse}, 入组={r.sample_name in set(S.section)})" for r in miss.itertuples()))
    four = {"765", "794", "766", "792"}
    sl = md[md.mouse.isin(four)]
    shared_slides = sl.groupby("slide").mouse.nunique(); shared_slides = shared_slides[shared_slides > 1].index
    chk("对照 12A: 共片 Slide 数 / 其上 section 数 / 4 鼠全部 section 数", (6, 23, 25),
        (len(shared_slides), int(md.slide.isin(shared_slides).sum()), len(sl)))
    CK = pd.DataFrame(checks); CK.to_csv(os.path.join(a.out, "checks.csv"), index=False)
    json.dump(dict(G_swaps=swaps, G_inner=inner_log, Q_resort_moved=resort_moved, G_comparable=n_comp, G_changed=n_changed,
                   missing_library=miss.to_dict("records"), shared_slides=list(shared_slides)), open(os.path.join(a.out, "notes.json"), "w"), indent=1, ensure_ascii=False)
    print(SU.to_string()); print(CK[~CK.ok].to_string() if (~CK.ok).any() else f"全部 {len(CK)} 项检查通过")
    print("\n".join(f"{r.check}: {r.detail}" for r in CK[CK.check.str.startswith("对照")].itertuples()))
    print("G 外层互换:", swaps); print("G 内层:", inner_log)
    sys.exit(0 if CK.ok.all() else 1)


if __name__ == "__main__":
    main()
