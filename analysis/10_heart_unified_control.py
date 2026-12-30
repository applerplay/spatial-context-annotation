# -*- coding: utf-8 -*-
"""
96. 心脏 (Kuppe 2022): 与其他组织统一的图对照 (2026-11-30 添加; 67 号不改)

67 号的随机图对照同时随机化了训练图和测试图 (且每个节点固定发出 k 条边, 只随机目标端)。
Fig 5 / S14 统一定义空间增益 = [真实训练图, 真实测试图] − [完全随机训练图, 真实测试图]。
本脚本固定 67 号的一切 (患者留一划分、共同基因、训练折内 Seurat HVG 2000 + StandardScaler + PCA(100, random_state=种子)、
两层 SAGEConv 模型、类别权重、15% 验证点早停、种子 0/1/2), 只把对照换成:
  real : 训练图与测试图均为真实 kNN 图 (k = 15, 补反向边; 与 67 号的 real 完全相同)
  rand : 训练图为 dlpfc_common.e_rand (与 DLPFC / 乳腺癌 / 脊髓 / 全鼠 95 号相同的完全随机图规则), 测试图为真实图
两个条件在同一次运行中配对。

输出 (OUT_DIR, 默认 /mnt/e/whole_body/outputs; 已存在则加时间戳):
  96_heart_runs.csv     逐切片 × 条件 × 种子 bAcc
  96_heart_paired.csv   逐切片 (种子平均): real, rand, delta   (列名同 67_kuppe_paired.csv 的结构, rand 代替 shuffled)
  96_heart_summary.csv  配对汇总 (dlpfc_common.paired_summary: 均值差、bootstrap CI、Wilcoxon、sign-flip、正向数)
运行 (spatial_diff, GPU, 约 10 分钟):  python 96_heart_unified_graph_control.py
"""
import os, sys, glob, re, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dlpfc_common as C
if os.environ.get("CONDA_DEFAULT_ENV") not in ("spatial_diff", "spatial_diff_reconstruct") and os.environ.get("ALLOW_ENV") != "1":   # 12-02: 也接受重建环境
    sys.exit(f"请在 spatial_diff 环境中运行 (当前: {os.environ.get('CONDA_DEFAULT_ENV')}); 结果依赖 numpy / pandas / scanpy / sklearn 的版本, "
             "须与原分析相同。测试时可设 ALLOW_ENV=1")
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

KD = os.environ.get("KD_DIR", "/mnt/e/spatial_diff/dataset/kuppe_heart")
OUT = os.environ.get("OUT_DIR", "/mnt/e/whole_body/outputs"); os.makedirs(OUT, exist_ok=True)
SEED = 42; K = 15; HVG = 2000; NPC = 100; HID = 128
EPOCHS = int(os.environ.get("MAXEP", "200")); PATIENCE = 30; SEEDS = [0, 1, 2]

import scanpy as sc
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score as BA
from torch_geometric.nn import SAGEConv
import anndata as adlib
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED); np.random.seed(SEED)


def out_path(name):
    p = os.path.join(OUT, name)
    if os.path.exists(p): p = p.replace(".csv", f"_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    return p


# ---------------- 以下数据载入、HVG、模型、训练与 67 号相同 ----------------
def patient_of(fname):
    base = os.path.basename(fname).replace(".h5ad", "")
    m = re.findall(r"P(\d+)", base)
    return f"P{m[-1]}" if m else base

files = sorted(glob.glob(f"{KD}/*.h5ad")); log(f"找到 {len(files)} 个切片")
SLICES = []
for f in files:
    ad = sc.read_h5ad(f); pid = patient_of(f)
    coo = np.asarray(ad.obsm["X_spatial"] if "X_spatial" in ad.obsm else ad.obsm["spatial"], dtype=float)
    y = ad.obs["cell_type_original"].astype(str).values
    SLICES.append(dict(name=os.path.basename(f).replace(".h5ad", ""), pid=pid, ad=ad, coo=coo, y=y))
patients = sorted(set(s["pid"] for s in SLICES)); log(f"共 {len(patients)} 个患者: {patients}")
common = set(SLICES[0]["ad"].var_names)
for s in SLICES[1:]: common &= set(s["ad"].var_names)
common = sorted(common)
all_y = np.concatenate([s["y"] for s in SLICES]); le = LabelEncoder().fit(all_y); NCLASS = len(le.classes_)
import scipy.sparse as sp
for s in SLICES:
    X = s["ad"][:, common].X; s["X"] = X.toarray() if sp.issparse(X) else np.asarray(X); s["yc"] = le.transform(s["y"])


def select_hvg(Xconcat):
    a = adlib.AnnData(X=Xconcat.copy())
    sc.pp.highly_variable_genes(a, n_top_genes=HVG, flavor="seurat")
    return np.where(a.var["highly_variable"].values)[0]


def real_edges(coo, k=K):                      # 67 号 build_edges(shuffle=False), 原样
    n = len(coo)
    nn_ = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(coo); _, idx = nn_.kneighbors(coo)
    src = np.repeat(np.arange(n), idx.shape[1] - 1); dst = idx[:, 1:].reshape(-1)
    return np.vstack([np.concatenate([src, dst]), np.concatenate([dst, src])])


class SAGE(nn.Module):
    def __init__(self, din, h, nc):
        super().__init__(); self.c1 = SAGEConv(din, h); self.c2 = SAGEConv(h, nc); self.dp = nn.Dropout(0.3)
    def forward(self, x, ei):
        x = F.relu(self.c1(x, ei)); x = self.dp(x); return self.c2(x, ei)


def class_weights(yc, nc):
    cnt = np.bincount(yc, minlength=nc).astype(float); cnt[cnt == 0] = 1
    w = cnt.sum() / (nc * cnt); return torch.tensor(w, dtype=torch.float32, device=device)


def run_one(train_slices, test_slice, gtype, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr_raw = np.vstack([s["X"] for s in train_slices])
    hv = select_hvg(Xtr_raw)
    scaler = StandardScaler().fit(Xtr_raw[:, hv])
    pca = PCA(NPC, random_state=seed).fit(scaler.transform(Xtr_raw[:, hv]))
    def feat(s): return pca.transform(scaler.transform(s["X"][:, hv])).astype(np.float32)
    # 训练图: real = 各切片真实 kNN 图; rand = dlpfc_common.e_rand (统一规则, 种子 = 模型种子, 同 block_edges)
    feats = [feat(s) for s in train_slices]
    if gtype == "real":
        eis = []; off = 0
        for s, f in zip(train_slices, feats): eis.append(real_edges(s["coo"]) + off); off += len(f)
        Etr = np.concatenate(eis, 1)
    else:
        Etr = C.block_edges([s["coo"] for s in train_slices], "rand", seed)
    Xtr = torch.tensor(np.vstack(feats), device=device)
    Ytr = torch.tensor(np.concatenate([s["yc"] for s in train_slices]), dtype=torch.long, device=device)
    Etr = torch.tensor(Etr, dtype=torch.long, device=device)
    Xte = torch.tensor(feat(test_slice), device=device)
    Yte = test_slice["yc"]
    Ete = torch.tensor(real_edges(test_slice["coo"]), dtype=torch.long, device=device)      # 测试图始终为真实图
    n = len(Ytr); idx = np.random.permutation(n); nval = int(0.15 * n)
    vmask = torch.zeros(n, dtype=torch.bool); vmask[idx[:nval]] = True; tmask = ~vmask
    model = SAGE(NPC, HID, NCLASS).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    w = class_weights(Ytr[tmask].cpu().numpy(), NCLASS)
    best = 0; best_state = None; bad = 0
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad()
        out = model(Xtr, Etr); loss = F.cross_entropy(out[tmask], Ytr[tmask], weight=w)
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vp = model(Xtr, Etr)[vmask].argmax(1).cpu().numpy(); va = BA(Ytr[vmask].cpu().numpy(), vp)
        if va > best: best = va; best_state = {k: v.clone() for k, v in model.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= PATIENCE: break
    if best_state is not None: model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(): pred = model(Xte, Ete).argmax(1).cpu().numpy()
    return BA(Yte, pred)


rows = []
for test_pid in patients:
    test_sl = [s for s in SLICES if s["pid"] == test_pid]; train_sl = [s for s in SLICES if s["pid"] != test_pid]
    for test_slice in test_sl:
        for g in ["real", "rand"]:
            for sd in SEEDS:
                a = run_one(train_sl, test_slice, g, sd)
                rows.append(dict(test_patient=test_pid, test_slice=test_slice["name"], graph=g, seed=sd, bAcc=a))
            m = np.mean([r["bAcc"] for r in rows if r["test_slice"] == test_slice["name"] and r["graph"] == g])
            log(f"  test={test_slice['name']:22s} {g:5s} bAcc={m:.3f}")
R = pd.DataFrame(rows); R.to_csv(out_path("96_heart_runs.csv"), index=False)
piv = R.groupby(["test_slice", "graph"]).bAcc.mean().unstack()[["real", "rand"]]
piv["delta"] = piv["real"] - piv["rand"]; piv.to_csv(out_path("96_heart_paired.csv"))
s = C.paired_summary(piv["delta"].values)
s.update(dataset="Heart", comparison="real − fully random training graph (real test graph)", unit=f"section (n={len(piv)}, 1 per patient)",
         real_mean=piv["real"].mean(), rand_mean=piv["rand"].mean())
pd.DataFrame([s]).to_csv(out_path("96_heart_summary.csv"), index=False)

old = os.path.join(OUT, "67_kuppe_paired.csv")
print("\n" + "=" * 90); print("96 号: 心脏, 真实训练图 vs 完全随机训练图 (测试图均为真实图)"); print("=" * 90)
if os.path.exists(old):
    O = pd.read_csv(old).set_index("test_slice"); piv = piv.join(O.rename(columns=lambda c: f"{c}_67"))
print(piv.round(4).to_string())
print(f"\n真实图 {s['real_mean']:.3f}, 随机训练图 {s['rand_mean']:.3f}; Δ = {s['mean_diff']:+.4f} "
      f"[{s['ci95_lo']:+.4f}, {s['ci95_hi']:+.4f}], 正向 {s['n_positive']}/{s['n']}, Wilcoxon p = {s['p_wilcoxon']:.3f}, "
      f"sign-flip p = {s['p_signflip']:.3f}")
print("(real 列应与 67 号的 real 接近: 两者的训练图、测试图和随机种子相同, 仅 GPU 运算有微小差异)")
