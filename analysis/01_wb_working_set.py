import os, gc, json, time, warnings
import numpy as np
import scipy.sparse as sp
warnings.filterwarnings("ignore")

# ----------------------------- 配置 -----------------------------
H5AD   = "/mnt/e/whole_body/data/GSE248904_All_Samples.h5ad"
OUTDIR = "/mnt/e/whole_body/outputs"
os.makedirs(OUTDIR, exist_ok=True)

WORK_N      = 400000     # 工作集大小(按 Sample 分层抽样),内存/时间够可调大
TRAIN_CAP   = 60000      # 每折训练规模(随机协议与 LOOCV 一致)
EVAL_CAP    = 30000      # 每折评测规模(两协议一致)
HVG_N       = 2000       # 高变基因数
EXPR_PCA    = 50         # 表达特征降到的维度(替代 UNI 1536 维)
KNN_K       = 5
SEED        = 42
CHUNK       = 200000     # 流式读取块大小
SAMPLES     = ["CTRL_1","CTRL_2","LPS_1","LPS_2"]
TASKS       = ["Organ","Subregion"]
FEATSETS    = ["coord+expr","coord_only","expr_only"]
rng = np.random.default_rng(SEED)

def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)
def hr(n):
    for u in ["B","KB","MB","GB","TB"]:
        if n<1024: return f"{n:.1f}{u}"
        n/=1024
    return f"{n:.1f}PB"

# GPU / sklearn KNN
import torch
DEV = "cuda" if torch.cuda.is_available() else "cpu"
log("device:", DEV, torch.cuda.get_device_name(0) if DEV=="cuda" else "")

def knn_predict(Xtr, ytr, Xev, k=5, batch=4096):
    """多数投票 KNN。GPU(cdist+topk)优先,否则退回 sklearn。"""
    k = max(1, min(k, len(Xtr)))
    if DEV=="cuda":
        Xtr_t = torch.from_numpy(Xtr).float().to(DEV)
        Xev_t = torch.from_numpy(Xev).float().to(DEV)
        ytr_t = torch.from_numpy(ytr.astype(np.int64)).to(DEV)
        preds = []
        for i in range(0, len(Xev_t), batch):
            d = torch.cdist(Xev_t[i:i+batch], Xtr_t)          # [b, Ntr]
            idx = d.topk(k, largest=False).indices            # [b, k]
            lbl = ytr_t[idx]                                  # [b, k]
            preds.append(torch.mode(lbl, dim=1).values)
        out = torch.cat(preds).cpu().numpy()
        del Xtr_t, Xev_t, ytr_t; torch.cuda.empty_cache()
        return out
    from sklearn.neighbors import KNeighborsClassifier
    m = KNeighborsClassifier(n_neighbors=k, n_jobs=-1).fit(Xtr, ytr)
    return m.predict(Xev)

# ----------------------------- 1) 读 obs -----------------------------
import anndata as ad
log("打开 h5ad (backed) ...")
A = ad.read_h5ad(H5AD, backed="r")
N = A.n_obs
log("obs×var:", A.shape)
obs = A.obs
sample = obs["Sample"].astype(str).values
organ  = obs["Organ"].astype(str).values
subreg = obs["Subregion"].astype(str).values
coords = np.column_stack([obs["x_scaled_image"].values,
                          obs["y_scaled_image"].values]).astype(np.float32)

# 任务有效性掩码
def valid_mask(task):
    if task=="Organ":
        return ~np.isin(organ, ["Other","nan","None",""])
    else:
        return ~np.isin(subreg, ["Other","nan","None","",
                                 "Skin_other"])  # 与他们的 skin 处理大致对齐
labels = {"Organ":organ, "Subregion":subreg}

# ----------------------------- 2) 分层工作集 -----------------------------
log("构建分层工作集 ...")
per = WORK_N // len(SAMPLES)
work_idx = []
for s in SAMPLES:
    cand = np.where(sample==s)[0]
    take = min(per, len(cand))
    work_idx.append(rng.choice(cand, size=take, replace=False))
work_idx = np.sort(np.concatenate(work_idx))
log("工作集大小:", len(work_idx), "| 各 Sample:",
    {s:int((sample[work_idx]==s).sum()) for s in SAMPLES})

# ----------------------------- 3) 流式读取工作集表达 -----------------------------
def norm_log(Xc, target=1e4):
    Xc = Xc.tocsr().astype(np.float32)
    c = np.asarray(Xc.sum(1)).ravel(); c[c==0]=1
    Xc = Xc.multiply((target/c)[:,None]).tocsr()
    Xc.data = np.log1p(Xc.data)
    return Xc

keep = np.zeros(N, bool); keep[work_idx]=True
log("流式读取并归一化(按块)...")
blocks=[]; gids=[]
t0=time.time()
for s in range(0, N, CHUNK):
    e=min(s+CHUNK, N)
    m = keep[s:e]
    if not m.any(): continue
    Xc = A.X[s:e]                       # backed -> scipy sparse
    Xc = norm_log(Xc)
    blocks.append(Xc[m])
    gids.append(np.arange(s,e)[m])
    log(f"  {e}/{N}  ({100*e/N:4.1f}%)  保留 {sum(b.shape[0] for b in blocks)} 行")
Xwork = sp.vstack(blocks).tocsr(); del blocks; gc.collect()
gids = np.concatenate(gids)            # 升序;Xwork 行与之一一对应
log("Xwork:", Xwork.shape, hr(Xwork.data.nbytes+Xwork.indices.nbytes), f"({time.time()-t0:.0f}s)")

# ----------------------------- 4) HVG -----------------------------
log("选高变基因 ...")
n = Xwork.shape[0]
mean = np.asarray(Xwork.mean(0)).ravel()
sqmean = np.asarray(Xwork.multiply(Xwork).mean(0)).ravel()
var = np.maximum(sqmean - mean**2, 0)
cand = np.where(mean>0)[0]
hvg = cand[np.argsort(var[cand])[::-1][:HVG_N]]
hvg = np.sort(hvg)
var_names = np.array(A.var_names)
np.savetxt(os.path.join(OUTDIR,"hvg_genes.txt"), var_names[hvg], fmt="%s")
Xhvg = Xwork[:, hvg].tocsr(); del Xwork; gc.collect()
log("Xhvg:", Xhvg.shape)

# ----------------------------- 5) 构建两套划分 -----------------------------
from sklearn.model_selection import train_test_split
def cap(idx, c):
    idx = np.asarray(idx)
    if len(idx) <= c: return idx
    return rng.choice(idx, size=c, replace=False)

splits = {}  # (task, protocol, fold) -> (train_global, eval_global)
for task in TASKS:
    vm = valid_mask(task)
    base = work_idx[vm[work_idx]]
    # 随机协议(复刻 LABEL: test_size=0.2, rs=42)
    tr_pool, ev_pool = train_test_split(base, test_size=0.2, random_state=SEED)
    splits[(task,"random","all")] = (cap(tr_pool,TRAIN_CAP), cap(ev_pool,EVAL_CAP))
    # 留一切片协议
    for s in SAMPLES:
        ev_pool = base[sample[base]==s]
        tr_pool = base[sample[base]!=s]
        if len(ev_pool)<50 or len(tr_pool)<50: continue
        splits[(task,"loocv",s)] = (cap(tr_pool,TRAIN_CAP), cap(ev_pool,EVAL_CAP))
    log(f"{task}: 有效 spot {len(base)}  | 划分就绪")

# ----------------------------- 6) 跑对照 -----------------------------
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score

def rows_of(global_idx):
    return np.searchsorted(gids, global_idx)

def build_feats(tr_g, ev_g, featset):
    """所有 fit 只在训练集上做,再 transform 评测集(防泄漏)。"""
    parts_tr, parts_ev = [], []
    if "expr" in featset:
        Etr = Xhvg[rows_of(tr_g)].toarray()
        Eev = Xhvg[rows_of(ev_g)].toarray()
        sc = StandardScaler().fit(Etr)
        Etr, Eev = sc.transform(Etr), sc.transform(Eev)
        pca = PCA(n_components=min(EXPR_PCA, Etr.shape[1]), random_state=SEED).fit(Etr)
        parts_tr.append(pca.transform(Etr)); parts_ev.append(pca.transform(Eev))
        del Etr, Eev
    if "coord" in featset:
        parts_tr.append(coords[tr_g]); parts_ev.append(coords[ev_g])
    Ftr = np.hstack(parts_tr).astype(np.float32)
    Fev = np.hstack(parts_ev).astype(np.float32)
    fsc = StandardScaler().fit(Ftr)      # 最终标准化:仅 fit 训练集
    return fsc.transform(Ftr).astype(np.float32), fsc.transform(Fev).astype(np.float32)

rows_out=[]
for task in TASKS:
    y_all = labels[task]
    for (t,proto,fold),(tr_g,ev_g) in splits.items():
        if t!=task: continue
        # 标签编码:只保留训练集出现过的类
        le = LabelEncoder().fit(y_all[tr_g])
        keepev = np.isin(y_all[ev_g], le.classes_)
        ev_g2 = ev_g[keepev]
        if len(ev_g2)<20: continue
        ytr = le.transform(y_all[tr_g])
        yev = le.transform(y_all[ev_g2])
        for fs in FEATSETS:
            Ftr, Fev = build_feats(tr_g, ev_g2, fs)
            t1=time.time()
            pred = knn_predict(Ftr, ytr, Fev, k=KNN_K)
            ba = balanced_accuracy_score(yev, pred)
            ac = accuracy_score(yev, pred)
            f1 = f1_score(yev, pred, average="weighted")
            rows_out.append(dict(task=task, protocol=proto, fold=fold, featset=fs,
                                 n_train=len(tr_g), n_eval=len(ev_g2),
                                 n_classes=len(le.classes_),
                                 balanced_acc=round(ba,4), accuracy=round(ac,4),
                                 weighted_f1=round(f1,4)))
            log(f"{task:9s} {proto:6s} {fold:6s} {fs:11s} "
                f"bAcc={ba:.3f} acc={ac:.3f} f1={f1:.3f} ({time.time()-t1:.1f}s)")
            del Ftr, Fev; gc.collect()

# ----------------------------- 7) 保存 + 汇总对照 -----------------------------
import csv
res_csv = os.path.join(OUTDIR,"06_leakage_results.csv")
with open(res_csv,"w",newline="") as f:
    w=csv.DictWriter(f, fieldnames=list(rows_out[0].keys())); w.writeheader()
    for r in rows_out: w.writerow(r)
log("结果已存:", res_csv)

# 保存划分与核心表,供后续 DL 脚本复用
np.savez_compressed(os.path.join(OUTDIR,"06_splits.npz"),
    work_idx=work_idx, gids=gids, hvg=hvg,
    **{f"{t}|{p}|{fo}|{'tr' if i==0 else 'ev'}":arr
       for (t,p,fo),pair in splits.items() for i,arr in enumerate(pair)})

print("\n"+"="*78)
print("泄漏对照:同方法/同规模,只改划分方式 → balanced accuracy")
print("="*78)
def mean_of(task,proto,fs):
    vs=[r["balanced_acc"] for r in rows_out
        if r["task"]==task and r["protocol"]==proto and r["featset"]==fs]
    return (np.mean(vs), np.std(vs), len(vs)) if vs else (np.nan,np.nan,0)
print(f"{'task':10s}{'featset':12s}{'random':>9s}{'loocv(mean±sd)':>20s}{'掉幅':>9s}")
for task in TASKS:
    for fs in FEATSETS:
        r = mean_of(task,"random",fs)[0]
        lm,ls,_ = mean_of(task,"loocv",fs)
        drop = r-lm
        print(f"{task:10s}{fs:12s}{r:9.3f}{f'{lm:.3f}±{ls:.3f}':>20s}{drop:9.3f}")
print("\n[完成] 对比随机划分与跨切片留出的性能差异。差异本身不足以证明泄漏。")
