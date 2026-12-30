"""
91. 与空间基础模型比较: Novae (Blampey et al. 2025, Nat Methods; 图结构的空间转录组基础模型, 预训练, 零样本)
    数据与划分与 90 号完全相同 (MERFISH 下丘脑, 36 只小鼠, 按小鼠分折, 统计单位 = 小鼠): 读 90 号写出的
    90_merfish_cells_<tag>.csv.gz (每个细胞的小鼠 / 切片 / 标签 / 折), 再读原始表达表。
做法: 1) 用预训练 Novae 对全部细胞零样本计算空间表示 (adata.obsm["novae_latent"]; 不用任何标签, 也不在本数据上微调);
      2) 在同一套折上, 只用训练小鼠的细胞拟合 logistic 回归 (线性探针, 基础模型的标准评估方式), 在测试小鼠上评估;
      3) 可选 (FM_SAGE=1, 默认开): 以 Novae 表示为输入特征, 训练与 90 号相同的 GraphSAGE (真图 / 严格保度图),
         检验在空间基础模型之上, 真实空间图是否仍然带来增益。
      另可用 EMB_FILE 读入其他基础模型 (如 Nicheformer、scGPT) 预先算好的表示 (.npy, 行顺序与 cells 文件一致), 走同样的评估。

=== 预先设定 (在看到任何结果之前写定, 请勿在看到结果后改动) ===
主要比较 (2 个, Holm 校正, 单位 = 小鼠; expr-* 的数值取自 90 号同一套折的逐小鼠结果):
   ① Novae 线性探针 − expr-logistic   (预训练空间表示是否优于表达本身)
   ② expr-SAGE 真图 − Novae 线性探针  (本文的标准 GraphSAGE 与空间基础模型的差距)
次要: Novae-SAGE 真图 − Novae-SAGE 严格保度 (基础模型之上的图对照); Novae-SAGE 真图 − Novae 线性探针; 逐纯度桶准确率。
说明: Novae 的预训练语料是否包含本数据集无法排除; 预训练不使用细胞类型标签, 所以不构成标签泄漏, 但应在文中注明。

环境: novae ≥ 1.1 需要 Python ≥ 3.12, 建议新建环境 (不影响 spatial_diff):
    conda create -n fm_env python=3.12 -y && conda activate fm_env
    pip install novae scikit-learn          # 会一并安装 torch / torch-geometric / scanpy; 如需 GPU 版 torch, 按 pytorch.org 的命令另装
预训练权重从 Hugging Face 自动下载 (NOVAE_MODEL, 默认 MICS-Lab/novae-brain-0, 即小鼠脑模型; 也可用 prism-oncology/novae-mouse-0)。
运行 (先跑完 90 号主分析):
    cd /mnt/e/whole_body/scripts
    conda activate fm_env
    python 91_foundation_model_merfish.py 2>&1 | tee 91_log.txt
可选环境变量: TAG90=class_k10  NOVAE_MODEL=...  FM_SAGE=1  SEEDS=0,1,2  EMB_FILE=xxx.npy EMB_IDS=xxx_cell_ids.csv EMB_NAME=Nicheformer  ACCEL=gpu
输出 (OUT, 不覆盖已有文件): 91_fm_embeddings_<name>.npy  91_fm_persection_<name>.csv  91_fm_peranimal_<name>.csv  91_fm_summary_<name>.csv
"""
import os, sys, time, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler

MDIR = os.environ.get("MERFISH_DIR", "/mnt/e/spatial_diff/dataset/MERFISH")
OUT = os.environ.get("OUT_DIR", C.OUT)
TAG90 = os.environ.get("TAG90", "class_k10")
K = int(TAG90.split("_k")[1].split("_")[0])
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
FM_SAGE = os.environ.get("FM_SAGE", "1") == "1"
EMB_FILE = os.environ.get("EMB_FILE")
NAME = os.environ.get("EMB_NAME", "Novae" if not EMB_FILE else "external")
NOVAE_MODEL = os.environ.get("NOVAE_MODEL", "MICS-Lab/novae-brain-0")
t0 = time.time()
log_lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log_lines.append(s)
for f in [f"91_fm_summary_{NAME}{'' if TAG90 == 'class_k10' else '_' + TAG90}.csv"]:
    if os.path.exists(os.path.join(OUT, f)) and os.environ.get("OVERWRITE") != "1":
        sys.exit(f"{f} 已存在; 为避免覆盖, 请先改名或设 OVERWRITE=1")

# ---------- 图与 90 号相同 (K 取自 90 号的 tag; 严格保度图缓存) ----------
_cache = {}
def edges_for_k(coo, gtype, seed=0):
    if gtype == "none": return np.zeros((2, 0), dtype=np.int64)
    key = (gtype, seed, len(coo), float(coo[:, 0].sum()), float(coo[:, 1].sum()))
    if key in _cache: return _cache[key]
    e = {"real": lambda: C.e_real(coo, k=K), "strict": lambda: C.e_strict_degpres(coo, k=K, seed=seed),
         "rand": lambda: C.e_rand(coo, k=K, seed=seed)}[gtype]()
    _cache[key] = e; return e
C.edges_for = edges_for_k
if os.environ.get("MAX_EPOCHS"):                      # 冒烟测试用
    import builtins
    _range = builtins.range; _cap = int(os.environ["MAX_EPOCHS"]); _orig = C.train_sage
    def _capped(*a, **k):
        builtins.range = lambda *r: _range(min(r[0], _cap)) if r == (200,) else _range(*r)
        try: return _orig(*a, **k)
        finally: builtins.range = _range
    C.train_sage = _capped

# ======================= 1. 细胞与划分 (来自 90 号) =======================
cf = os.path.join(OUT, f"90_merfish_cells_{TAG90}.csv.gz")
if not os.path.exists(cf): sys.exit(f"找不到 {cf}: 请先运行 90 号主分析")
cells = pd.read_csv(cf, dtype={"animal": str, "section": str})
raw = pd.read_csv(os.path.join(MDIR, "Moffitt_and_Bambah-Mukku_et_al_merfish_all_cells.csv"))
raw = raw.set_index("Cell_ID").loc[cells.Cell_ID]
meta_cols = ["Animal_ID", "Animal_sex", "Behavior", "Bregma", "Centroid_X", "Centroid_Y", "Cell_class", "Neuron_cluster_ID"]
genes = [c for c in raw.columns if c not in meta_cols and not c.startswith("Blank") and not raw[c].isna().any()]
P(f"{len(cells)} 个细胞, {cells.animal.nunique()} 只小鼠, {cells.section.nunique()} 张切片, {len(genes)} 个基因; 划分来自 {cf}")

# ======================= 2. 基础模型表示 =======================
emb_path = os.path.join(OUT, f"91_fm_embeddings_{NAME}.npy")
if EMB_FILE:
    E = np.load(EMB_FILE).astype(np.float32)
    EMB_IDS = os.environ.get("EMB_IDS")               # 12-02 新增 (可选): 与 EMB_FILE 逐行对应的 Cell_ID 表 (.csv, 列名 Cell_ID); 给出时按 Cell_ID 对齐并核对
    if EMB_IDS:
        ids = pd.read_csv(EMB_IDS, usecols=["Cell_ID"]).Cell_ID
        assert len(ids) == len(E), "EMB_IDS 的行数必须与 EMB_FILE 一致"
        assert ids.is_unique, "EMB_IDS 中有重复的 Cell_ID"
        pos = pd.Series(np.arange(len(ids)), index=ids.values)
        missing = ~cells.Cell_ID.isin(pos.index)
        if missing.any(): sys.exit(f"{int(missing.sum())} 个细胞不在 EMB_FILE 里")
        E = E[pos.loc[cells.Cell_ID].values]
        P(f"  外部表示 {EMB_FILE} 已按 EMB_IDS 的 Cell_ID 对齐到 {TAG90}")
    else:
        assert len(E) == len(cells), "EMB_FILE 的行数必须与 cells 文件一致"
        P("  [提示] 未给 EMB_IDS: 外部表示只核对了行数, 其行顺序须与 cells 文件一致")
elif os.path.exists(emb_path):
    # 缓存的表示按 "计算时所用的 cells 文件" 的行顺序保存; 换任务 (如 TAG90=neuron_k10) 时按 Cell_ID 重新对齐, 不能按行号直接用
    E_full = np.load(emb_path); mp = emb_path.replace(".npy", "_meta.json")
    src_tag = json.load(open(mp))["tag90"] if os.path.exists(mp) else "class_k10"   # 11-18 首次运行时没有写 meta, 当时用的是 class_k10
    if src_tag == TAG90:
        E = E_full
    else:
        src = pd.read_csv(os.path.join(OUT, f"90_merfish_cells_{src_tag}.csv.gz"), usecols=["Cell_ID"])
        assert len(src) == len(E_full), "缓存的表示与其 cells 文件行数不一致"
        pos = pd.Series(np.arange(len(src)), index=src.Cell_ID.values)
        missing = ~cells.Cell_ID.isin(pos.index)
        if missing.any(): sys.exit(f"{int(missing.sum())} 个细胞不在缓存的表示里, 请删除 {emb_path} 后重算")
        E = E_full[pos.loc[cells.Cell_ID].values]
    P(f"  读入已算好的表示 {emb_path} (计算时的划分 {src_tag}; 已按 Cell_ID 对齐到 {TAG90})")
else:
    if NAME != "Novae": sys.exit(f"找不到 {emb_path}: 非 Novae 的表示需先用对应脚本算好 (Nicheformer → 92 号)")
    import anndata as ad, novae
    adata = ad.AnnData(X=np.log1p(raw[genes].values.astype(np.float32)))
    adata.var_names = genes; adata.obs_names = cells.Cell_ID.astype(str).values
    adata.obs["section"] = cells.section.values
    adata.obsm["spatial"] = cells[["Centroid_X", "Centroid_Y"]].values.astype(float)
    novae.spatial_neighbors(adata, slide_key="section", radius=80)          # Delaunay 图, 去掉长于 80 µm 的边 (Novae 教程的默认做法)
    if NOVAE_MODEL == "untrained":                    # 仅用于冒烟测试 (检查 API), 不是结果
        model = novae.Novae(adata); model.mode.trained = True; model.compute_representations(adata, zero_shot=True)
    else:
        model = None
        for nm in dict.fromkeys([NOVAE_MODEL, NOVAE_MODEL.replace("MICS-Lab/", "prism-oncology/"), "prism-oncology/novae-mouse-0"]):
            try:
                model = novae.Novae.from_pretrained(nm); P(f"  预训练模型: {nm}"); break
            except Exception as e:
                P(f"  无法加载 {nm}: {repr(e)[:160]}")
        if model is None: sys.exit("没有可用的预训练 Novae 模型 (检查网络或 NOVAE_MODEL)")
        model.compute_representations(adata, zero_shot=True, accelerator=os.environ.get("ACCEL", "gpu" if __import__("torch").cuda.is_available() else "cpu"))
    E = np.asarray(adata.obsm["novae_latent"], dtype=np.float32)
    np.save(emb_path, E); json.dump({"tag90": TAG90, "model_requested": NOVAE_MODEL, "model_loaded": "untrained" if NOVAE_MODEL == "untrained" else nm},   # 12-01: 记录实际载入的模型
              open(emb_path.replace(".npy", "_meta.json"), "w"))
P(f"  {NAME} 表示: {E.shape}  ({(time.time() - t0) / 60:.1f} 分钟)")

# ======================= 3. 同一套折上评估 =======================
import torch
DATA = {s: dict(idx=idx, coo=cells[["Centroid_X", "Centroid_Y"]].values[idx].astype(float), y=cells.label.values[idx],
                animal=cells.animal.values[idx[0]], fold=int(cells.fold.values[idx[0]]))
        for s, idx in cells.groupby("section").indices.items()}
NF = cells.fold.nunique(); rows = []
def rec(b, model, seed, P_):
    rows.append(dict(section=b["section"], animal=DATA[b["section"]]["animal"], model=model, seed=seed,
                     **C.eval_section(b["y"], P_.argmax(1), b["pur"], bins=True)))
for k in range(NF):
    trs = [s for s, d in DATA.items() if d["fold"] != k]; tes = [s for s, d in DATA.items() if d["fold"] == k]
    Etr = np.vstack([E[DATA[s]["idx"]] for s in trs]); zs = StandardScaler().fit(Etr); Ztr = zs.transform(Etr).astype(np.float32)
    ytr_raw = np.concatenate([DATA[s]["y"] for s in trs]); le = LabelEncoder().fit(ytr_raw); ytr = le.transform(ytr_raw); nc = len(le.classes_)
    te = []
    for s in tes:
        d = DATA[s]; ke = np.isin(d["y"], le.classes_); y = le.transform(d["y"][ke]); coo = d["coo"][ke]
        te.append(dict(section=s, X=zs.transform(E[d["idx"]][ke]).astype(np.float32), y=y, coo=coo, pur=C.purity(coo, y, k=K)))
    clf = LogisticRegression(max_iter=3000).fit(Ztr, ytr)
    for b in te:
        Pl = np.zeros((len(b["y"]), nc)); Pl[:, clf.classes_] = clf.predict_proba(b["X"]); rec(b, f"{NAME}-probe", -1, Pl)
    if FM_SAGE:
        for sd in SEEDS:
            for g in ["real", "strict"]:
                m = C.train_sage(Ztr, [DATA[s]["coo"] for s in trs], ytr, nc, sd, g)
                for b in te: rec(b, f"{NAME}-SAGE[{g}]", sd, C.sage_proba(m, b["X"], b["coo"]))
                del m
    C.log(f"  折 {k + 1}/{NF} 完成 (已用 {(time.time() - t0) / 60:.1f} 分钟)")

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, f"91_fm_persection_{NAME}{'' if TAG90 == 'class_k10' else '_' + TAG90}.csv"), index=False)
S = R.groupby(["model", "animal", "section"], as_index=False)[["bAcc", "acc_boundary", "acc_core"]].mean()
A = S.groupby(["model", "animal"], as_index=False)[["bAcc", "acc_boundary", "acc_core"]].mean()
A.to_csv(os.path.join(OUT, f"91_fm_peranimal_{NAME}{'' if TAG90 == 'class_k10' else '_' + TAG90}.csv"), index=False)
A90 = pd.read_csv(os.path.join(OUT, f"90_merfish_peranimal_{TAG90}.csv"), dtype={"animal": str})
A90 = A90[A90.arch.isin(["-", "sage"])]
A90["model"] = np.where(A90.arch == "-", "expr-" + A90.model, "expr-SAGE[" + A90.model + "]")
ALL = pd.concat([A[["model", "animal", "bAcc", "acc_boundary", "acc_core"]], A90[["model", "animal", "bAcc", "acc_boundary", "acc_core"]]])
tab = lambda m: ALL[ALL.model == m].set_index("animal").sort_index()

P("\n" + "=" * 100); P(f"基础模型对比 ({NAME}; MERFISH 下丘脑, {TAG90}; 单位 = 小鼠, n = {A.animal.nunique()})"); P("=" * 100)
for m in ["expr-logistic", "expr-MLP", "expr-SAGE[real]", "expr-SAGE[strict]", f"{NAME}-probe", f"{NAME}-SAGE[real]", f"{NAME}-SAGE[strict]"]:
    T_ = tab(m)
    if len(T_): P(f"  {m:24s} bAcc={T_.bAcc.mean():.3f}±{T_.bAcc.std():.3f}  边界<.5={T_.acc_boundary.mean():.3f}  核心≥.95={T_.acc_core.mean():.3f}")
COMPS = [(f"① {NAME} 线性探针 − expr-logistic", f"{NAME}-probe", "expr-logistic", True),
         (f"② expr-SAGE 真图 − {NAME} 线性探针", "expr-SAGE[real]", f"{NAME}-probe", True)]
if FM_SAGE:
    COMPS += [(f"{NAME}-SAGE 真图 − 严格保度", f"{NAME}-SAGE[real]", f"{NAME}-SAGE[strict]", False),
              (f"{NAME}-SAGE 真图 − {NAME} 线性探针", f"{NAME}-SAGE[real]", f"{NAME}-probe", False),
              (f"{NAME}-SAGE 真图 − expr-SAGE 真图", f"{NAME}-SAGE[real]", "expr-SAGE[real]", False)]
summ = []
for name, a, b, primary in COMPS:
    ta, tb = tab(a), tab(b); cm = ta.index.intersection(tb.index)
    if not len(cm): P(f"  (跳过 {name}: 缺少 {a if not len(ta) else b})"); continue
    d = (ta.bAcc.loc[cm] - tb.bAcc.loc[cm]).values; s = C.paired_summary(d); s.update(comparison=name, primary=primary); summ.append(s)
SM = pd.DataFrame(summ); SM["p_holm_primary"] = np.nan
pm = SM.primary.values.astype(bool)
if pm.any(): SM.loc[pm, "p_holm_primary"] = C.holm(SM.loc[pm, "p_wilcoxon"].values)
P("\n  配对比较 (单位 = 小鼠; 主要比较 ①② 做 Holm 校正):")
for _, s in SM.iterrows():
    P(f"    {s['comparison']:36s} Δ={s['mean_diff']:+.3f}  95%CI[{s['ci95_lo']:+.3f},{s['ci95_hi']:+.3f}]  正向 {s['n_positive']}/{s['n']}  "
      f"Wilcoxon p={s['p_wilcoxon']:.2g}" + (f"  Holm p={s['p_holm_primary']:.2g}" if s["primary"] else ""))
SM.to_csv(os.path.join(OUT, f"91_fm_summary_{NAME}{'' if TAG90 == 'class_k10' else '_' + TAG90}.csv"), index=False)
open(os.path.join(OUT, f"91_fm_log_{NAME}{'' if TAG90 == 'class_k10' else '_' + TAG90}.txt"), "w").write("\n".join(log_lines))
P(f"\n[已存] 91_fm_*_{NAME}.*  (用时 {(time.time() - t0) / 60:.1f} 分钟)")
