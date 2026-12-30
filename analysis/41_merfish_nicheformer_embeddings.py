"""
92. 细胞层面的空间基础模型: Nicheformer (Schaar, Tejada-Lapuerta et al. 2025, Nat Methods) —— 只计算表示, 评估交给 91 号
    Novae (91 号) 的表示描述的是细胞所在的邻域 (空间域), 用于细胞分型并不公平; Nicheformer 是逐细胞的 Transformer,
    预训练语料包含 MERFISH 小鼠脑, 表示描述的是细胞本身 (加上技术 / 物种 / 模态上下文)。
做法 (严格按官方仓库 theislab/nicheformer 的 notebooks/tokenization/merfish_mouse_brain.ipynb 与 notebooks/experiments/get_embeddings.ipynb):
    1) 小鼠基因 → 人类直系同源基因的 Ensembl ID (官方要求 "Gene ids must be human stable gene ids");
       本脚本用 Ensembl BioMart 查询 (失败时逐个基因用 Ensembl REST), 映射表存为 92_nf_gene_mapping.csv 供核对;
    2) 按 model.h5ad 的词表 (20,310 个人类基因) 排列基因; 词表之外的基因丢弃;
    3) 技术均值用 merfish_mean_script.npy, 并按官方 MERFISH notebook 处理: NaN → 0, 四舍五入, 0 → 1
       (官方 NicheformerDataset 本身不处理 NaN; 不处理会让未测基因占满 token 序列 —— 见 terra-reproducibility PR #36);
    4) 上下文 token 必须传入: modality = 4 (spatial), specie = 6 (mouse), assay = 7 (MERFISH);
       get_embeddings 会去掉前 3 个位置, 不传上下文会误删每个细胞表达最高的 3 个基因 (同一 PR 指出的第二个错误);
    5) 最后一层、去掉上下文位置后取平均 (官方 get_embeddings 的默认做法), 512 维。
    不使用任何标签, 不微调。输出按 90 号 cells 文件 (class_k10) 的行顺序保存, 并写 meta, 91 号按 Cell_ID 自动对齐。

环境 (Nicheformer 固定了旧版 numpy / pandas, 建议单独建环境):
    conda create -n nf_env python=3.10 -y && conda activate nf_env
    git clone https://github.com/theislab/nicheformer.git /mnt/e/whole_body/third_party/nicheformer
    pip install -e /mnt/e/whole_body/third_party/nicheformer --no-deps
    pip install "torch>=2.5.1" "pytorch-lightning>=2.0" numba pyro-ppl anndata scanpy scikit-learn pandas tqdm requests
权重: 从官方 README 给出的 Mendeley Data 页面下载预训练 checkpoint (.ckpt), 放到
    /mnt/e/whole_body/third_party/nicheformer/checkpoints/ 下 (NF_CKPT 指定具体文件)。
运行 (先跑完 90 号主分析):
    cd /mnt/e/whole_body/scripts && conda activate nf_env
    NF_CKPT=/mnt/e/whole_body/third_party/nicheformer/checkpoints/<文件名>.ckpt python 92_nicheformer_embeddings_merfish.py 2>&1 | tee 92_log.txt
    然后在 fm_env 里评估 (与 Novae 完全相同的折和比较):
    conda activate fm_env && EMB_NAME=Nicheformer FM_SAGE=0 python 91_foundation_model_merfish.py 2>&1 | tee 91_nicheformer_log.txt
可选环境变量: NF_REPO (官方仓库路径)  BATCH=64  OUTER_CHUNK=50000  NF_SMOKE=1 (仅冒烟测试: 随机初始化模型 + 假基因映射)
输出: 91_fm_embeddings_Nicheformer.npy (+ _meta.json)  92_nf_gene_mapping.csv  92_log 内容同时写入 92_nf_log.txt
v4 (2026-11-25) 新增 NF_MAP=v2 (不设时与 v3 完全相同):
    BioMart 一次取回小鼠 Ensembl ID / 基因名 / 人类直系同源 ID / 人类基因名 / 直系同源类型;
    BioMart 按名字匹配不到的基因, 用 Ensembl REST 的 xrefs/symbol (含 MGI 旧名, 如 Cyr61 → Ccn1) 找到小鼠基因,
    再查 homology 取人类直系同源; 仍没有的, 最后按同名人类基因 (大写) 匹配, 并标为 "human-symbol-match"。
    每个基因一行写入 92_nf_gene_mapping_v2.csv (含原因与 Ensembl 版本); 输出改名为 NicheformerV2 / NicheformerV2Tok,
    日志 92_nf_log_v2.txt, 不覆盖 v1 结果。运行: NF_MAP=v2 NF_CKPT=... python 92_nicheformer_embeddings_merfish.py
"""
import os, sys, time, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

OUT = os.environ.get("OUT_DIR", "/mnt/e/whole_body/outputs")
MDIR = os.environ.get("MERFISH_DIR", "/mnt/e/spatial_diff/dataset/MERFISH")
NF_REPO = os.environ.get("NF_REPO", "/mnt/e/whole_body/third_party/nicheformer")
NF_CKPT = os.environ.get("NF_CKPT")
SMOKE = os.environ.get("NF_SMOKE") == "1"
TAG90 = "class_k10"                                   # 表示对全部细胞计算一次, 换任务时 91 号按 Cell_ID 对齐
BATCH = int(os.environ.get("BATCH", "32")); OUTER = int(os.environ.get("OUTER_CHUNK", "50000"))
MODALITY, SPECIE, ASSAY = 4, 6, 7                     # 官方 token: spatial / mouse / MERFISH
t0 = time.time(); log_lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log_lines.append(s)
NF_MAP = os.environ.get("NF_MAP", "v1"); SUF = ("" if NF_MAP == "v1" else "V2") + ("_SMOKE" if SMOKE else "")   # 12-01: 冒烟测试写入单独文件名, 不会覆盖或冒充正式表示
emb_path = os.path.join(OUT, f"91_fm_embeddings_Nicheformer{SUF}.npy")
if os.path.exists(emb_path) and os.environ.get("OVERWRITE") != "1": sys.exit(f"{emb_path} 已存在; 设 OVERWRITE=1 才会重算")
if not SMOKE and not (NF_CKPT and os.path.exists(NF_CKPT)): sys.exit("请用 NF_CKPT 指定已下载的 Nicheformer checkpoint (.ckpt)")

import anndata as ad, scipy.sparse as sp, torch
from torch.utils.data import DataLoader
from nicheformer.models import Nicheformer
from nicheformer.data import NicheformerDataset

# ---------- 1. 细胞 (与 90 号同一顺序) 与表达 ----------
cells = pd.read_csv(os.path.join(OUT, f"90_merfish_cells_{TAG90}.csv.gz"), usecols=["Cell_ID"])
raw = pd.read_csv(os.path.join(MDIR, "Moffitt_and_Bambah-Mukku_et_al_merfish_all_cells.csv")).set_index("Cell_ID").loc[cells.Cell_ID]
meta_cols = ["Animal_ID", "Animal_sex", "Behavior", "Bregma", "Centroid_X", "Centroid_Y", "Cell_class", "Neuron_cluster_ID"]
genes = [c for c in raw.columns if c not in meta_cols and not c.startswith("Blank") and not raw[c].isna().any()]
P(f"{len(cells)} 个细胞, {len(genes)} 个小鼠基因")

def map_v2(genes, requests=None):
    """v2 基因映射: BioMart (完整字段) → Ensembl REST (MGI 旧名 + 直系同源) → 同名人类基因。每个小鼠基因一行。"""
    import io
    if requests is None: import requests
    H = {"Content-Type": "application/json"}; REST = "https://rest.ensembl.org"
    try: rel = requests.get(f"{REST}/info/data", headers=H, timeout=60).json().get("releases")
    except Exception: rel = None
    xml = ('<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query><Query virtualSchemaName="default" formatter="TSV" header="1" '
           'uniqueRows="1"><Dataset name="mmusculus_gene_ensembl" interface="default">'
           '<Attribute name="ensembl_gene_id"/><Attribute name="external_gene_name"/><Attribute name="hsapiens_homolog_ensembl_gene"/>'
           '<Attribute name="hsapiens_homolog_associated_gene_name"/><Attribute name="hsapiens_homolog_orthology_type"/></Dataset></Query>')
    r = requests.get("https://www.ensembl.org/biomart/martservice", params={"query": xml}, timeout=300); r.raise_for_status()
    bm = pd.read_csv(io.StringIO(r.text), sep="\t"); bm.columns = ["mouse_ensembl", "mouse_symbol_ens", "human_ensembl", "human_symbol", "type"]
    rows = []
    for g in genes:
        h = bm[bm.mouse_symbol_ens.str.lower() == g.lower()]
        hh = h.dropna(subset=["human_ensembl"]).copy()
        if len(hh):
            hh["o"] = hh.type.ne("ortholog_one2one"); hh["v"] = ~hh.human_ensembl.isin(vpos.index); hh = hh.sort_values(["v", "o"])
            x = hh.iloc[0]
            rows.append(dict(mouse_symbol=g, mouse_ensembl=x.mouse_ensembl, human_ensembl=x.human_ensembl, human_symbol=x.human_symbol,
                             source="biomart:" + str(x.type), reason="")); continue
        reason = "BioMart 中有该小鼠基因名, 但没有人类直系同源记录" if len(h) else "BioMart 按该基因名匹配不到小鼠基因 (可能是旧名)"
        mid, hid, hsym, src = (h.mouse_ensembl.iloc[0] if len(h) else np.nan), np.nan, np.nan, "none"
        try:                                           # REST: 名字 (含 MGI 同义名) → 小鼠基因
            xr = requests.get(f"{REST}/xrefs/symbol/mus_musculus/{g}", headers=H, timeout=60).json()
            ids = [x["id"] for x in xr if str(x.get("id", "")).startswith("ENSMUSG")]
            if ids:
                mid = ids[0]
                ho = requests.get(f"{REST}/homology/id/mus_musculus/{mid}", params={"target_species": "homo_sapiens",
                                  "type": "orthologues", "format": "condensed"}, headers=H, timeout=60).json()
                hs = [x["id"] for d in ho.get("data", []) for x in d.get("homologies", []) if x.get("species") == "homo_sapiens"]
                if hs:
                    hid, src = (sorted(hs, key=lambda i: i not in vpos.index)[0]), "rest:xref+homology"
                    try: hsym = requests.get(f"{REST}/lookup/id/{hid}", headers=H, timeout=60).json().get("display_name", np.nan)
                    except Exception: pass
            if pd.isna(hid):                           # 最后: 同名人类基因
                hx = requests.get(f"{REST}/xrefs/symbol/homo_sapiens/{g.upper()}", headers=H, timeout=60).json()
                ids = [x["id"] for x in hx if str(x.get("id", "")).startswith("ENSG")]
                if ids: hid, hsym, src = ids[0], g.upper(), "human-symbol-match"
        except Exception as e:
            reason += f"; REST 失败 {repr(e)[:60]}"
        rows.append(dict(mouse_symbol=g, mouse_ensembl=mid, human_ensembl=hid, human_symbol=hsym, source=src, reason=reason))
        time.sleep(0.1)
    M = pd.DataFrame(rows)
    M["in_vocab"] = M.human_ensembl.isin(vpos.index)
    M.loc[M.human_ensembl.notna() & ~M.in_vocab, "reason"] += "; 人类基因不在 Nicheformer 词表中"
    M["ensembl_releases"] = str(rel)
    return M


# ---------- 2. 小鼠基因 → 人类直系同源 Ensembl ID ----------
vocab = ad.read_h5ad(os.path.join(NF_REPO, "data", "model_means", "model.h5ad")).var_names
vpos = pd.Series(np.arange(len(vocab)), index=vocab)
map_path = os.path.join(OUT, "92_nf_gene_mapping.csv" if NF_MAP == "v1" else "92_nf_gene_mapping_v2.csv")
if NF_MAP == "v2" and not SMOKE and not os.path.exists(map_path):
    M = map_v2(genes); M.to_csv(map_path, index=False)
    P(f"  v2 映射已写入 {map_path}: " + "; ".join(f"{k} {v}" for k, v in M.source.value_counts().items()))
if SMOKE:
    rng = np.random.default_rng(0)
    M = pd.DataFrame({"mouse_symbol": genes, "human_ensembl": rng.choice(vocab, len(genes), replace=False), "source": "SMOKE-假映射"})
elif os.path.exists(map_path):
    M = pd.read_csv(map_path); P(f"  读入已有映射 {map_path}")
    if NF_MAP == "v2": P("  " + "; ".join(f"{r.mouse_symbol} → {r.human_symbol} ({r.source})" for r in M[~M.source.str.startswith("biomart")].itertuples()))
else:
    import requests
    rows = []
    try:                                              # BioMart: 一次查询全部小鼠基因
        xml = ('<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query><Query virtualSchemaName="default" formatter="TSV" header="1" '
               'uniqueRows="1"><Dataset name="mmusculus_gene_ensembl" interface="default">'
               '<Attribute name="external_gene_name"/><Attribute name="hsapiens_homolog_ensembl_gene"/>'
               '<Attribute name="hsapiens_homolog_orthology_type"/></Dataset></Query>')
        r = requests.get("https://www.ensembl.org/biomart/martservice", params={"query": xml}, timeout=300); r.raise_for_status()
        bm = pd.read_csv(__import__("io").StringIO(r.text), sep="\t"); bm.columns = ["mouse_symbol", "human_ensembl", "type"]
        bm = bm.dropna(subset=["human_ensembl"])
        bm["one2one"] = bm.type.eq("ortholog_one2one")
        for g in genes:
            h = bm[bm.mouse_symbol.str.lower() == g.lower()].sort_values("one2one", ascending=False)
            h = h[h.human_ensembl.isin(vpos.index)] if h.human_ensembl.isin(vpos.index).any() else h
            rows.append(dict(mouse_symbol=g, human_ensembl=h.human_ensembl.iloc[0] if len(h) else np.nan,
                             source=("biomart:" + h.type.iloc[0]) if len(h) else "biomart:无"))
    except Exception as e:
        P(f"  BioMart 失败 ({repr(e)[:120]}), 改用 Ensembl REST 逐个查询")
        for g in genes:
            hid, src = np.nan, "rest:无"
            try:
                r = requests.get(f"https://rest.ensembl.org/homology/symbol/mus_musculus/{g}",
                                 params={"target_species": "homo_sapiens", "type": "orthologues", "format": "condensed"},
                                 headers={"Content-Type": "application/json"}, timeout=60)
                hs = [x["id"] for d in r.json().get("data", []) for x in d.get("homologies", []) if x.get("species") == "homo_sapiens"]
                if hs: hid, src = hs[0], "rest"
            except Exception: pass
            rows.append(dict(mouse_symbol=g, human_ensembl=hid, source=src)); time.sleep(0.07)
    M = pd.DataFrame(rows); M.to_csv(map_path, index=False)
M["in_vocab"] = M.human_ensembl.isin(vpos.index)
M = M[M.mouse_symbol.isin(genes)]
dup = M[M.in_vocab].human_ensembl.duplicated(keep="first")
use = M[M.in_vocab].loc[~dup]
P(f"  基因映射: {M.human_ensembl.notna().sum()}/{len(genes)} 个找到人类直系同源基因, {M.in_vocab.sum()} 个在 Nicheformer 词表中; "
  f"去重后使用 {len(use)} 个 (未使用: {sorted(set(genes) - set(use.mouse_symbol))})")
if len(use) < 0.5 * len(genes) and not SMOKE: sys.exit("能用的基因不到一半, 请检查 92_nf_gene_mapping.csv")
if os.environ.get("MAP_ONLY") == "1": open(os.path.join(OUT, f"92_nf_log{'' if NF_MAP == 'v1' else '_v2'}_maponly.txt"), "w").write("\n".join(log_lines)); sys.exit("MAP_ONLY=1: 只做基因映射, 到此结束")

# ---------- 3. 按词表排列的稀疏矩阵 (不做稠密的 outer concat, 87 万 × 2 万稠密矩阵放不进内存) ----------
Xg = raw[use.mouse_symbol.tolist()].values.astype(np.float32)
cols = vpos.loc[use.human_ensembl].values
X = sp.csr_matrix((Xg.ravel(), (np.repeat(np.arange(len(Xg)), len(cols)), np.tile(cols, len(Xg)))), shape=(len(Xg), len(vocab)))
X.eliminate_zeros(); del Xg

tm = np.load(os.path.join(NF_REPO, "data", "model_means", "merfish_mean_script.npy")).astype(np.float64)
tm = np.nan_to_num(tm); tm = np.where((tm % 1) >= 0.5, np.ceil(tm), np.floor(tm)); tm = np.where(tm == 0, 1, tm)   # 官方 MERFISH notebook 的处理
P(f"  技术均值: 本数据所用 {len(cols)} 个基因中, 有 MERFISH 预训练均值的 {int((np.nan_to_num(np.load(os.path.join(NF_REPO, 'data', 'model_means', 'merfish_mean_script.npy'))[cols]) > 0).sum())} 个")

# ---------- 4. 模型 ----------
dev = "cuda" if torch.cuda.is_available() else "cpu"
if SMOKE:
    torch.manual_seed(0)
    model = Nicheformer(dim_model=512, nheads=16, dim_feedforward=1024, nlayers=int(os.environ.get("SMOKE_LAYERS", "2")), dropout=0.0,
                        batch_first=True, masking_p=0.15, n_tokens=20340, context_length=1500, lr=1e-4, warmup=1, batch_size=8,
                        max_epochs=1, learnable_pe=True, specie=True, assay=True, modality=True)
else:
    # PyTorch ≥ 2.6 默认 weights_only=True, 官方 checkpoint 里有 numpy 标量 (Lightning 保存的训练状态), 会被拒绝。
    # 这里先列出 checkpoint pickle 中引用的全部类/函数, 只在都属于正常 checkpoint 内容时才用 weights_only=False 载入。
    import zipfile, pickletools, io
    _zf = zipfile.ZipFile(NF_CKPT); _pk = [n for n in _zf.namelist() if n.endswith("data.pkl")][0]
    _ops = list(pickletools.genops(io.BytesIO(_zf.read(_pk)))); _memo, _strs, _globs = {}, [], set()
    for _op, _a, _ in _ops:
        if isinstance(_a, str) and _op.name != "MEMOIZE": _strs.append(_a)
        if _op.name == "MEMOIZE" and _strs: _memo[len(_memo)] = _strs[-1]
        if _op.name in ("BINGET", "LONG_BINGET") and _a in _memo: _strs.append(_memo[_a])
        if _op.name == "GLOBAL": _globs.add(_a.replace(" ", "."))
        if _op.name == "STACK_GLOBAL": _globs.add(".".join(_strs[-2:]))
    _ok = {"collections.OrderedDict", "torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_parameter", "torch.FloatStorage",
           "numpy.core.multiarray.scalar", "numpy._core.multiarray.scalar", "numpy.dtype", "_codecs.encode", "builtins.set"}
    P(f"  checkpoint 引用的类/函数: {sorted(_globs)}")
    if not _globs <= _ok: sys.exit(f"checkpoint 引用了预期之外的对象 {sorted(_globs - _ok)}, 为安全起见停止")
    model = Nicheformer.load_from_checkpoint(checkpoint_path=NF_CKPT, strict=False, map_location=dev, weights_only=False)
    # strict=False 会静默跳过对不上的参数; 这里逐个核对编码器用到的参数确实从 checkpoint 载入 (官方 checkpoint 另含分类头等无关参数)
    sd = torch.load(NF_CKPT, map_location="cpu", weights_only=False)["state_dict"]
    need = [k for k in model.state_dict() if k.startswith(("embeddings.", "positional_embedding.", "encoder.layers."))]
    miss = [k for k in need if k not in sd or sd[k].shape != model.state_dict()[k].shape]
    P(f"  checkpoint 参数核对: 编码器参数 {len(need)} 个, 缺失或形状不符 {len(miss)} 个 {miss[:5]}; "
      f"checkpoint 中未用到的参数 {len([k for k in sd if k not in model.state_dict()])} 个")
    if miss: sys.exit("编码器参数没有完整载入, 停止")
    assert all(torch.equal(sd[k].to(model.state_dict()[k].device), model.state_dict()[k]) for k in need[:3] + need[-3:]), "参数值与 checkpoint 不一致"
    del sd
hp = model.hparams
P(f"  模型: dim {hp.dim_model}, {hp.nlayers} 层, context {hp.context_length}, n_tokens {hp.n_tokens}; 上下文 token: "
  f"specie={hp.specie} assay={hp.assay} modality={hp.modality}")
if not (hp.specie and hp.assay and hp.modality):
    sys.exit("checkpoint 的 hparams 没有启用全部上下文 token; get_embeddings 会去掉前 3 个位置, 结果会错位 —— 请确认下载的是预训练主模型")
model.eval().to(dev)

# ---------- 5. 分块计算表示 ----------
from nicheformer.models._utils import complete_masking


def embed_both(batch):
    """与官方 model.get_embeddings(batch, layer=-1) 逐行相同的前向计算 (masking 概率 0, 无随机性),
    一次前向同时返回两种池化: 官方做法 (去掉 3 个上下文位置后对全部 1497 个位置取平均, 包括填充位置)
    和只对真实基因 token 取平均 (排除填充)。本数据每个细胞最多 155 个非零基因, 填充位置占绝大多数,
    所以两种池化都保存; 主分析用官方做法, 另一种作为敏感性分析。"""
    batch = model.on_after_batch_transfer(batch, 0)
    batch = complete_masking(batch, 0.0, hp.n_tokens + 5)
    idx, pad = batch["masked_indices"], batch["attention_mask"]
    h = model.embeddings(idx)
    h = model.dropout(h + model.positional_embedding(model.pos.to(h.device))) if hp.learnable_pe else model.positional_embedding(h)
    for layer in model.encoder.layers:
        h = layer(h, src_key_padding_mask=pad, is_causal=False)
    h, keep = h[:, 3:, :], (~pad[:, 3:]).unsqueeze(-1).to(h.dtype)
    return h.mean(1), (h * keep).sum(1) / keep.sum(1).clamp(min=1)


def run_loader(loader):
    o1, o2 = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(dev) for k, v in batch.items()}
            a1, a2 = embed_both(batch); o1.append(a1.float().cpu().numpy()); o2.append(a2.float().cpu().numpy())
    return np.concatenate(o1), np.concatenate(o2)


E = np.zeros((X.shape[0], hp.dim_model), dtype=np.float32); E2 = np.zeros_like(E); checked = False
N_RUN = int(os.environ.get("SMOKE_N", "3000")) if SMOKE else X.shape[0]   # 冒烟测试只过前 SMOKE_N 个细胞, 其余填随机数 (只为测 91 号的读入)
if SMOKE: E[N_RUN:] = np.random.default_rng(1).normal(size=(X.shape[0] - N_RUN, hp.dim_model)); E2[N_RUN:] = E[N_RUN:]
for s in range(0, N_RUN, OUTER):
    e = min(s + OUTER, N_RUN)
    a = ad.AnnData(X=X[s:e]); a.obs["modality"] = MODALITY; a.obs["specie"] = SPECIE; a.obs["assay"] = ASSAY
    a.obs["nicheformer_split"] = "train"
    ds = NicheformerDataset(adata=a, technology_mean=tm.copy(), split="train", max_seq_len=1500, aux_tokens=30, chunk_size=1000,
                            metadata_fields={"obs": ["modality", "specie", "assay"]})
    if not checked:                                   # 第一批: 与官方 get_embeddings 逐元素对照, 并打印 token 情况
        b0 = next(iter(DataLoader(ds, batch_size=8, shuffle=False)))
        x0 = b0["X"]; P(f"  token 检查: 每个细胞非填充基因 token 数 {[(int((r > 0).sum())) for r in x0]} (应 ≤ {len(use)}); "
                        f"上下文 modality/specie/assay = {int(b0['modality'][0])}/{int(b0['specie'][0])}/{int(b0['assay'][0])}")
        with torch.no_grad():
            ref = model.get_embeddings(batch={k: v.to(dev) for k, v in b0.items()}, layer=-1).float().cpu().numpy()
            mine = embed_both({k: v.to(dev) for k, v in b0.items()})[0].float().cpu().numpy()
        P(f"  与官方 get_embeddings 的最大绝对差 {np.abs(ref - mine).max():.2e}")
        assert np.allclose(ref, mine, atol=1e-4), "自写前向与官方 get_embeddings 不一致"
        checked = True
    bs = BATCH
    while True:                                       # 显存不足时自动减半批大小
        try:
            E[s:e], E2[s:e] = run_loader(DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)); break
        except torch.OutOfMemoryError:
            if bs == 1: raise
            torch.cuda.empty_cache(); bs //= 2; P(f"  显存不足, 批大小减为 {bs}")
    P(f"  {e}/{X.shape[0]} 个细胞  ({(time.time() - t0) / 60:.1f} 分钟)")

for arr, name in [(E, f"Nicheformer{SUF}"), (E2, f"Nicheformer{SUF}Tok")]:
    assert np.isfinite(arr).all(), f"{name} 表示中有非有限值"
    pth = os.path.join(OUT, f"91_fm_embeddings_{name}.npy"); np.save(pth, arr)
    json.dump({"tag90": TAG90, "model": "Nicheformer", "gene_map": NF_MAP, "pooling": "官方: 全部位置平均" if not name.endswith("Tok") else "仅非填充基因 token 平均",
               "ckpt": NF_CKPT, "n_genes_used": int(len(use)), "smoke": SMOKE},
              open(pth.replace(".npy", "_meta.json"), "w"), ensure_ascii=False)
    P(f"  {name}: {arr.shape}; 各维标准差 中位数 {np.median(arr[::50].std(0)):.4f}")
open(os.path.join(OUT, f"92_nf_log{'' if NF_MAP == 'v1' else '_v2'}.txt"), "w").write("\n".join(log_lines))
P(f"[已存] 91_fm_embeddings_Nicheformer{SUF}.npy 与 91_fm_embeddings_Nicheformer{SUF}Tok.npy  (用时 {(time.time() - t0) / 60:.1f} 分钟)")
