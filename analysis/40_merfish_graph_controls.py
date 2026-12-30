"""
90. 单细胞分辨率、多个体的验证: 小鼠下丘脑视前区 MERFISH (Moffitt, Bambah-Mukku et al. 2018, Science 362:eaau5324)
    36 只小鼠, 181 张切片 (每只小鼠 4–6 个 Bregma 层面), 约 103 万个细胞, 155 个基因 (另有 5 个 Blank 探针, 去掉)。
    细胞类别 (Cell_class) 来自原文对表达谱的非空间聚类 —— 不由空间位置定义, 所以拿来检验空间增益不是循环论证。
    这也是 Garg & Vuppala 2026 (NeurIPS workshop) 里同配性最低的组织 (校正同配性 0.17)。
目的: 回应 "全部是 spot 级平台" 的局限 —— 在单细胞分辨率、成像平台、足够多个体的数据上, 检验主要发现能否成立:
      真图 > 严格保度图 (训练阶段), 推理时需要真实邻居, 上下文 vs 平滑, 标签统计量与增益。

=== 预先设定 (在看到任何结果之前写定, 请勿在看到结果后改动) ===
数据: Moffitt_and_Bambah-Mukku_et_al_merfish_all_cells.csv (MERFISH_DIR, 默认 /mnt/e/spatial_diff/dataset/MERFISH)
      去掉 Cell_class = Ambiguous 的细胞和 Blank_* 探针; 有缺失值的基因整列去掉; 切片 = (Animal_ID, Bregma);
      每张切片至少 30 个细胞; 保留至少在一半切片中出现的类别 (同 85 号)。
任务:  LABEL=class (主分析): Cell_class (原文 15 类, 去掉 Ambiguous)
       LABEL=neuron (次要): 神经元亚群 Neuron_cluster_ID (只取兴奋性 / 抑制性神经元; 同样只保留出现在至少一半切片中的亚群)
协议:  按小鼠分组的 NFOLD 折 (默认 6; 按 行为 × 性别 × 编号 排序后轮流分配), 统计单位 = 小鼠 (n = 36)。
       表达: log1p 后 StandardScaler + PCA(50), 只在训练小鼠的细胞上拟合 (只有 155 个基因, 不做 HVG)。
       图: 每张切片单独建 kNN (K = 10, 微米坐标), 训练时块对角拼接, 从不跨切片连边; 严格保度图与 79/85 相同 (双边交换)。
       模型与训练与 dlpfc_common.train_sage 完全相同 (2 层, hidden 128, dropout 0.3, Adam 0.01, 15% 验证点早停); 种子 0,1,2。
主要比较 (3 个, Holm 校正, 单位 = 小鼠):  ① SAGE 真图 − 严格保度图   ② SAGE 真图 − 无图 logistic   ③ SAGE 真图 − 同骨架 MLP
次要比较 (描述): 真图 − 全随机; 推理去掉邻居 / 用严格保度图; 随机图训练、推理用真图; 上下文 vs 平滑探针 (同 87 号);
       逐小鼠的同配性 / 校正同配性 / LI 与增益的 Spearman 相关; ARCHS 中的 GCN / GAT (同 89 号); K = 20 敏感性分析。
不预设增益的大小或方向。下丘脑细胞类型在空间上高度混杂 (同配性低), 本文的结论之一正是 "同配性预测不了增益"。

运行 (WSL, spatial_diff 环境, 与 dlpfc_common.py 放在同一目录):
    cd /mnt/e/whole_body/scripts
    python 90_merfish_hypothalamus.py 2>&1 | tee 90_main_log.txt                          # 主分析 (SAGE + 探针)
    ARCHS=gcn,gat PROBES=0 python 90_merfish_hypothalamus.py 2>&1 | tee 90_archs_log.txt   # 可选: GCN / GAT (显存不够时只跑 gcn)
    K=20 PROBES=0 python 90_merfish_hypothalamus.py 2>&1 | tee 90_k20_log.txt              # 可选: K 敏感性
    LABEL=neuron python 90_merfish_hypothalamus.py 2>&1 | tee 90_neuron_log.txt             # 可选: 神经元亚群
可选环境变量: NFOLD=6  SEEDS=0,1,2  ARCHS=sage  PROBES=1  NPC=50  ONLY_INSPECT=1 (只读数据、打印概况)
      MAX_ANIMALS / MAX_EPOCHS (仅用于冒烟测试)
运行时间 (估计, 未实测): 主分析在 RTX 4090 上约 1–2 小时 (约 73 万个训练细胞的整图训练, 每折 12 次; 严格保度图首次构建较慢, 之后缓存)。
显存: 整图训练, SAGE / GCN 预计 < 12 GB; GAT 每层要保存 E × 128 的消息, 可能超过 24 GB, 超出时只跑 gcn。
输出 (OUT, 不覆盖已有文件):  90_merfish_{inspect,persection,peranimal,summary,labelstats,probes}_<tag>.csv/txt
      90_merfish_cells_<tag>.csv.gz (每个细胞的小鼠 / 切片 / 标签 / 折, 供 91 号基础模型对比使用同一套划分)
      <tag> = <LABEL>_k<K>
"""
import os, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

MDIR = os.environ.get("MERFISH_DIR", "/mnt/e/spatial_diff/dataset/MERFISH")
OUT = os.environ.get("OUT_DIR", C.OUT)
LABEL = os.environ.get("LABEL", "class")
K = int(os.environ.get("K", "10"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
ARCHS = [a for a in os.environ.get("ARCHS", "sage").split(",") if a]
PROBES = os.environ.get("PROBES", "1") == "1"
NPC = int(os.environ.get("NPC", "50"))
NFOLD = int(os.environ.get("NFOLD", "6"))
GRAPHS = ["real", "strict", "rand"]
TAG = f"{LABEL}_k{K}" + ("" if ARCHS == ["sage"] else "_" + "-".join(ARCHS))
MIN_CELLS = 30
assert LABEL in ("class", "neuron") and set(ARCHS) <= {"sage", "gcn", "gat"}
os.makedirs(OUT, exist_ok=True)
for f in [f"90_merfish_summary_{TAG}.csv", f"90_merfish_peranimal_{TAG}.csv"]:
    if os.path.exists(os.path.join(OUT, f)) and os.environ.get("OVERWRITE") != "1":
        sys.exit(f"{f} 已存在; 为避免覆盖, 请先改名或设 OVERWRITE=1")
log_lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log_lines.append(s)
t0 = time.time()

# ---------- 图: 使用本脚本的 K; 严格保度图按 (切片坐标, 种子) 缓存 (构建是纯 Python 循环, 百万级细胞时较慢) ----------
_cache = {}
def edges_for_k(coo, gtype, seed=0):
    if gtype == "none": return np.zeros((2, 0), dtype=np.int64)
    key = (gtype, seed, len(coo), float(coo[:, 0].sum()), float(coo[:, 1].sum()))
    if gtype in ("strict", "rand", "real") and key in _cache: return _cache[key]
    if gtype == "real": e = C.e_real(coo, k=K)
    elif gtype == "strict": e = C.e_strict_degpres(coo, k=K, seed=seed)
    elif gtype == "rand": e = C.e_rand(coo, k=K, seed=seed)
    elif gtype in ("degpres", "outdeg"): e = C.e_degpres(coo, k=K, seed=seed)
    else: raise ValueError(gtype)
    if gtype != "outdeg": _cache[key] = e
    return e
C.edges_for = edges_for_k

# ---------- GCN / GAT (同 89 号): 通过替换 C._sage_class 复用 C.train_sage ----------
def _arch_class(arch):
    import torch.nn as nn, torch.nn.functional as F
    from torch_geometric.nn import SAGEConv, GCNConv, GATConv
    conv = {"sage": lambda i, o: SAGEConv(i, o), "gcn": lambda i, o: GCNConv(i, o),
            "gat": lambda i, o: GATConv(i, o // 4, heads=4)}[arch]
    class Net(nn.Module):
        def __init__(self, ind, nc, hid=128):
            super().__init__(); self.dp = nn.Dropout(0.3)
            self.a = conv(ind, hid); self.b = conv(hid, hid); self.o = nn.Linear(hid, nc)
        def forward(self, x, ei):
            h = F.relu(self.a(x, ei)); h = self.dp(h); h = F.relu(self.b(h, ei)); return self.o(h)
    return Net
CUR = {"arch": "sage"}
C._sage_class = lambda: _arch_class(CUR["arch"])

if os.environ.get("MAX_EPOCHS"):                      # 冒烟测试用, 正式运行不要设置
    import builtins
    _range = builtins.range; _cap = int(os.environ["MAX_EPOCHS"]); _orig = C.train_sage
    def _capped(*a, **k):
        builtins.range = lambda *r: _range(min(r[0], _cap)) if r == (200,) else _range(*r)
        try: return _orig(*a, **k)
        finally: builtins.range = _range
    C.train_sage = _capped

# ======================= 1. 读数据 =======================
fp = os.path.join(MDIR, "Moffitt_and_Bambah-Mukku_et_al_merfish_all_cells.csv")
if not os.path.exists(fp): sys.exit(f"找不到 {fp} (设置 MERFISH_DIR)")
df = pd.read_csv(fp)
P(f"读入 {len(df)} 个细胞, {df.Animal_ID.nunique()} 只小鼠  ({(time.time() - t0) / 60:.1f} 分钟)")
if os.environ.get("MAX_ANIMALS"):
    keep_a = sorted(df.Animal_ID.unique())[:int(os.environ["MAX_ANIMALS"])]; df = df[df.Animal_ID.isin(keep_a)]
meta_cols = ["Cell_ID", "Animal_ID", "Animal_sex", "Behavior", "Bregma", "Centroid_X", "Centroid_Y", "Cell_class", "Neuron_cluster_ID"]
genes = [c for c in df.columns if c not in meta_cols and not c.startswith("Blank")]
nan_genes = [g for g in genes if df[g].isna().any()]
genes = [g for g in genes if g not in nan_genes]
P(f"  基因 {len(genes)} 个 (去掉 Blank 探针; 有缺失值而去掉的基因: {nan_genes if nan_genes else '无'})")
df = df[df.Cell_class != "Ambiguous"].copy()
if LABEL == "class":
    df["label"] = df.Cell_class.astype(str)
else:
    df = df[df.Cell_class.isin(["Excitatory", "Inhibitory"]) & df.Neuron_cluster_ID.notna()].copy()
    df["label"] = df.Neuron_cluster_ID.astype(str)
df["section"] = df.Animal_ID.astype(str) + "_" + df.Bregma.astype(str)
df["animal"] = df.Animal_ID.astype(str)
n_sec = df.groupby("section").size(); df = df[df.section.isin(n_sec[n_sec >= MIN_CELLS].index)]
sec_has = df.groupby("label").section.nunique() / df.section.nunique()
KEEP = sorted(sec_has[sec_has >= 0.5].index)
P(f"  各类别出现的切片比例: " + ", ".join(f"{c} {v:.2f}" for c, v in sec_has.sort_values(ascending=False).items()))
P(f"  保留类别 ({len(KEEP)}): {KEEP}")
df = df[df.label.isin(KEEP)]
n_sec = df.groupby("section").size(); df = df[df.section.isin(n_sec[n_sec >= MIN_CELLS].index)].reset_index(drop=True)
P(f"  {len(df)} 个细胞, {df.section.nunique()} 张切片, {df.animal.nunique()} 只小鼠; 每张切片细胞数中位数 "
  f"{int(n_sec.median())} (范围 {n_sec.min()}–{n_sec.max()})")
P(pd.crosstab(df.label, df.Behavior).to_string())

X_all = np.log1p(df[genes].values.astype(np.float32))
DATA = {}
for s, idx in df.groupby("section").indices.items():
    r = df.iloc[idx[0]]
    DATA[s] = dict(idx=idx, coo=df[["Centroid_X", "Centroid_Y"]].values[idx].astype(float), y=df.label.values[idx],
                   animal=r.animal, sex=r.Animal_sex, behavior=r.Behavior)
dd = [np.median(NearestNeighbors(n_neighbors=2).fit(d["coo"]).kneighbors(d["coo"])[0][:, 1]) for d in list(DATA.values())[:30]]
P(f"  最近邻距离中位数 {np.median(dd):.1f} µm; K = {K}")

# 标签统计量 (逐切片; 与 86 号相同的定义)
def label_stats(y, coo, k):
    y = np.asarray(y).astype(str)
    _, idx = NearestNeighbors(n_neighbors=min(k + 1, len(coo))).fit(coo).kneighbors(coo); idx = idx[:, 1:]
    a = np.repeat(np.arange(len(coo)), idx.shape[1]); b = idx.reshape(-1)
    h = float((y[idx] == y[:, None]).mean()); p = pd.Series(y).value_counts(normalize=True).values; hr = float((p ** 2).sum())
    cls, yi = np.unique(y, return_inverse=True); nc = len(cls)
    J = np.zeros((nc, nc)); np.add.at(J, (yi[a], yi[b]), 1); np.add.at(J, (yi[b], yi[a]), 1); J /= J.sum(); pb = J.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        num = np.nansum(np.where(J > 0, J * np.log(J), 0)); den = np.nansum(np.where(pb > 0, pb * np.log(pb), 0))
    return dict(homophily=h, adjusted=(h - hr) / (1 - hr), LI=float(2 - num / den) if den != 0 else np.nan, n_classes=nc, n_cells=len(y))
LS = pd.DataFrame([dict(section=s, animal=d["animal"], **label_stats(d["y"], d["coo"], K)) for s, d in DATA.items()])
P(f"  同配性 {LS.homophily.mean():.3f}, 校正同配性 {LS.adjusted.mean():.3f}, LI {LS.LI.mean():.3f} (切片均值)")
open(os.path.join(OUT, f"90_merfish_inspect_{TAG}.txt"), "w").write("\n".join(log_lines))
if os.environ.get("ONLY_INSPECT") == "1": sys.exit(0)

# ======================= 2. 按小鼠分折 =======================
an = df.drop_duplicates("animal")[["animal", "Behavior", "Animal_sex", "Animal_ID"]].sort_values(["Behavior", "Animal_sex", "Animal_ID"])
an["fold"] = np.arange(len(an)) % NFOLD
FOLD = dict(zip(an.animal, an.fold))
df["fold"] = df.animal.map(FOLD)
df[["Cell_ID", "animal", "section", "label", "fold", "Centroid_X", "Centroid_Y"]].to_csv(
    os.path.join(OUT, f"90_merfish_cells_{TAG}.csv.gz"), index=False)
P(f"  {len(an)} 只小鼠, {NFOLD} 折; 每折测试小鼠数 {an.groupby('fold').size().tolist()}")


def make_fold(k):
    trs = [s for s, d in DATA.items() if FOLD[d["animal"]] != k]; tes = [s for s, d in DATA.items() if FOLD[d["animal"]] == k]
    Etr = np.vstack([X_all[DATA[s]["idx"]] for s in trs])
    scl = StandardScaler().fit(Etr); pca = PCA(min(NPC, Etr.shape[1] - 1), random_state=C.SEED).fit(scl.transform(Etr))
    Pj = lambda X: pca.transform(scl.transform(X)).astype(np.float32)
    ytr_raw = np.concatenate([DATA[s]["y"] for s in trs]); le = LabelEncoder().fit(ytr_raw)
    f = dict(Etr=Pj(Etr), ytr=le.transform(ytr_raw), nc=len(le.classes_), trs=trs, trs_coo=[DATA[s]["coo"] for s in trs], te=[])
    for s in tes:
        d = DATA[s]; ke = np.isin(d["y"], le.classes_); y = le.transform(d["y"][ke]); coo = d["coo"][ke]
        f["te"].append(dict(section=s, X=Pj(X_all[d["idx"]][ke]), y=y, coo=coo, pur=C.purity(coo, y, k=K)))
    return f


# 上下文探针 (同 87 号): self / smooth / nbr / context, 只用 logistic
def nbr_mean(X, coo, k, with_self):
    _, idx = NearestNeighbors(n_neighbors=min(k + 1, len(coo))).fit(coo).kneighbors(coo)
    return X[idx].mean(1) if with_self else X[idx[:, 1:]].mean(1)
def probe_feats(X, coo):
    sm = nbr_mean(X, coo, K, True); nb = nbr_mean(X, coo, K, False)
    return {"self": X, "smooth": sm, "nbr": nb, "context": np.hstack([X, nb])}

# ======================= 3. 训练与评估 =======================
import torch
rows, prow = [], []
def rec(b, arch, model, seed, P_):
    d = DATA[b["section"]]
    rows.append(dict(section=b["section"], animal=d["animal"], behavior=d["behavior"], sex=d["sex"], arch=arch, model=model, seed=seed,
                     **C.eval_section(b["y"], P_.argmax(1), b["pur"], bins=True)))

for k in range(NFOLD):
    f = make_fold(k)
    clf = LogisticRegression(max_iter=3000).fit(f["Etr"], f["ytr"])
    for b in f["te"]:
        Pl = np.zeros((len(b["y"]), f["nc"])); Pl[:, clf.classes_] = clf.predict_proba(b["X"]); rec(b, "-", "logistic", -1, Pl)
    if PROBES:
        offs = np.cumsum([0] + [len(c) for c in f["trs_coo"]])
        tr_feats = {}
        for i, coo in enumerate(f["trs_coo"]):
            fe = probe_feats(f["Etr"][offs[i]:offs[i + 1]], coo)
            for nm, v in fe.items(): tr_feats.setdefault(nm, []).append(v)
        for nm in tr_feats:
            Z = np.vstack(tr_feats[nm]); zs = StandardScaler().fit(Z)
            m_ = LogisticRegression(max_iter=3000).fit(zs.transform(Z), f["ytr"])
            for b in f["te"]:
                Zt = zs.transform(probe_feats(b["X"], b["coo"])[nm])
                Pp = np.zeros((len(b["y"]), f["nc"])); Pp[:, m_.classes_] = m_.predict_proba(Zt)
                d = DATA[b["section"]]
                prow.append(dict(section=b["section"], animal=d["animal"], probe=nm, **C.eval_section(b["y"], Pp.argmax(1), b["pur"])))
    for sd in SEEDS:
        m = C.train_sage(f["Etr"], f["trs_coo"], f["ytr"], f["nc"], sd, arch="mlp")
        for b in f["te"]:
            with torch.no_grad():
                rec(b, "-", "MLP", sd, torch.softmax(m(torch.tensor(b["X"]).to(C.device())), 1).cpu().numpy())
        for arch in ARCHS:
            CUR["arch"] = arch
            for g in GRAPHS:
                m = C.train_sage(f["Etr"], f["trs_coo"], f["ytr"], f["nc"], sd, g)
                for b in f["te"]:
                    rec(b, arch, g, sd, C.sage_proba(m, b["X"], b["coo"]))
                    if g == "real":
                        rec(b, arch, "real|test none", sd, C.sage_proba(m, b["X"], b["coo"], test_graph="none"))
                        rec(b, arch, "real|test strict", sd, C.sage_proba(m, b["X"], b["coo"], test_graph="strict", seed=sd))
                    if g == "rand":
                        rec(b, arch, "rand|test real", sd, C.sage_proba(m, b["X"], b["coo"], test_graph="real"))
                del m; torch.cuda.empty_cache() if torch.cuda.is_available() else None
    C.log(f"  折 {k + 1}/{NFOLD} 完成 (测试 {len(f['te'])} 张切片; 已用 {(time.time() - t0) / 60:.1f} 分钟)")

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, f"90_merfish_persection_{TAG}.csv"), index=False)
S = R.groupby(["arch", "model", "animal", "section"], as_index=False)[["bAcc", "acc", "acc_boundary", "acc_core"]].mean()
A = S.groupby(["arch", "model", "animal"], as_index=False)[["bAcc", "acc", "acc_boundary", "acc_core"]].mean()
A = A.merge(an[["animal", "Behavior", "Animal_sex"]], on="animal"); A.to_csv(os.path.join(OUT, f"90_merfish_peranimal_{TAG}.csv"), index=False)
tab = lambda a, m: A[(A.arch == a) & (A.model == m)].set_index("animal").sort_index()

P("\n" + "=" * 110); P(f"MERFISH 下丘脑 ({TAG}; 单位 = 小鼠, n = {A.animal.nunique()})"); P("=" * 110)
for a, m in [("-", "logistic"), ("-", "MLP")] + [(a, m) for a in ARCHS for m in
             ["real", "strict", "rand", "real|test none", "real|test strict", "rand|test real"]]:
    T_ = tab(a, m)
    if len(T_): P(f"  {a:5s} {m:18s} bAcc={T_.bAcc.mean():.3f}±{T_.bAcc.std():.3f}  边界<.5={T_.acc_boundary.mean():.3f}  核心≥.95={T_.acc_core.mean():.3f}")

COMPS = []
if "sage" in ARCHS:
    COMPS += [("① SAGE 真图 − 严格保度", ("sage", "real"), ("sage", "strict"), True),
              ("② SAGE 真图 − 无图 logistic", ("sage", "real"), ("-", "logistic"), True),
              ("③ SAGE 真图 − 同骨架 MLP", ("sage", "real"), ("-", "MLP"), True)]
for a in ARCHS:
    if a != "sage": COMPS.append((f"{a.upper()} 真图 − 严格保度", (a, "real"), (a, "strict"), False))
    COMPS += [(f"{a.upper()} 真图 − 全随机", (a, "real"), (a, "rand"), False),
              (f"{a.upper()} 严格保度 − 全随机", (a, "strict"), (a, "rand"), False),
              (f"{a.upper()} 推理去掉邻居 − 真图", (a, "real|test none"), (a, "real"), False),
              (f"{a.upper()} 推理用严格保度图 − 真图", (a, "real|test strict"), (a, "real"), False)]
    if a != "sage": COMPS += [(f"{a.upper()} 真图 − logistic", (a, "real"), ("-", "logistic"), False),
                              (f"{a.upper()} 真图 − MLP", (a, "real"), ("-", "MLP"), False)]
summ = []
for name, A_, B_, primary in COMPS:
    a_, b_ = tab(*A_), tab(*B_); cm = a_.index.intersection(b_.index)
    if not len(cm): continue
    d = (a_.bAcc.loc[cm] - b_.bAcc.loc[cm]).values; s = C.paired_summary(d); s.update(comparison=name, primary=primary)
    g = a_.loc[cm, "Behavior"].values
    s["by_behavior"] = "; ".join(f"{u}: {d[g == u].mean():+.3f} ({(d[g == u] > 0).sum()}/{(g == u).sum()})" for u in sorted(set(g)))
    summ.append(s)
SM = pd.DataFrame(summ); SM["p_holm_primary"] = np.nan
pm = SM.primary.values.astype(bool)
if pm.any(): SM.loc[pm, "p_holm_primary"] = C.holm(SM.loc[pm, "p_wilcoxon"].values)
P("\n  配对比较 (单位 = 小鼠; 主要比较 ①–③ 做 Holm 校正):")
for _, s in SM.iterrows():
    P(f"    {s['comparison']:30s} Δ={s['mean_diff']:+.3f}  95%CI[{s['ci95_lo']:+.3f},{s['ci95_hi']:+.3f}]  正向 {s['n_positive']}/{s['n']}  "
      f"Wilcoxon p={s['p_wilcoxon']:.2g}" + (f"  Holm p={s['p_holm_primary']:.2g}" if s["primary"] else ""))
    P(f"        按行为组: {s['by_behavior']}")
SM.to_csv(os.path.join(OUT, f"90_merfish_summary_{TAG}.csv"), index=False)

if PROBES and prow:
    PR = pd.DataFrame(prow); PR.to_csv(os.path.join(OUT, f"90_merfish_probes_{TAG}.csv"), index=False)
    PA = PR.groupby(["probe", "animal"]).bAcc.mean().unstack(0)
    P("\n  上下文探针 (logistic; 单位 = 小鼠): " + "  ".join(f"{c} {PA[c].mean():.3f}" for c in ["self", "smooth", "nbr", "context"]))
    for x, y_ in [("smooth", "self"), ("context", "self"), ("context", "smooth")]:
        d = (PA[x] - PA[y_]).values; s = C.paired_summary(d)
        P(f"    {x} − {y_}: Δ={s['mean_diff']:+.3f} [{s['ci95_lo']:+.3f},{s['ci95_hi']:+.3f}]  正向 {s['n_positive']}/{s['n']}  p={s['p_wilcoxon']:.2g}")

if "sage" in ARCHS:
    from scipy.stats import spearmanr
    LA = LS.groupby("animal")[["homophily", "adjusted", "LI"]].mean()
    gain = (tab("sage", "real").bAcc - tab("sage", "strict").bAcc).rename("gain_real_minus_strict")
    gain_r = (tab("sage", "real").bAcc - tab("sage", "rand").bAcc).rename("gain_real_minus_rand")
    LA = LA.join(gain).join(gain_r).join(tab("-", "logistic").bAcc.rename("logistic_bAcc"))
    LA.to_csv(os.path.join(OUT, f"90_merfish_labelstats_{TAG}.csv"))
    P(f"\n  标签统计量 (小鼠均值): 同配性 {LA.homophily.mean():.3f}, 校正 {LA.adjusted.mean():.3f}, LI {LA.LI.mean():.3f}; "
      f"增益 (真图 − 全随机, 与 86 号定义相同) {LA.gain_real_minus_rand.mean():+.3f}")
    for c in ["homophily", "adjusted", "LI", "logistic_bAcc"]:
        r = spearmanr(LA[c], LA.gain_real_minus_strict)
        P(f"    Spearman({c}, 真图 − 严格保度) = {r.correlation:+.2f}, p = {r.pvalue:.2g} (n = {len(LA)} 只小鼠)")

open(os.path.join(OUT, f"90_merfish_inspect_{TAG}.txt"), "w").write("\n".join(log_lines))
P(f"\n[已存] 90_merfish_*_{TAG}.*  (用时 {(time.time() - t0) / 60:.1f} 分钟)")
