import os, time, csv, glob, warnings
import numpy as np, scipy.sparse as sp
warnings.filterwarnings("ignore")
OUT="/mnt/e/whole_body/outputs"; PRED=os.path.join(OUT,"preds"); os.makedirs(PRED,exist_ok=True)
H5AD="/mnt/e/whole_body/data/GSE248904_All_Samples.h5ad"
RES_CSV=os.path.join(OUT,"12_results.csv")

# ===================== 配置 =====================
SAMPLES=["CTRL_1","CTRL_2","LPS_1","LPS_2"]
SEEDS=[0,1,2]
PER_SEC=60000; HID=128; HEADS=4; PCA_DIM=50; K=15
MAXEP=200; PATIENCE=30; LR=0.01; WD=5e-4
RUN_GAT=True                       # 设 False 可省 ~70% 时间,先拿其余结果
SUBREG_MODELS=["knn_expr","knn_coordexpr","mlp","coordmlp","gcn",
               "sage","sage_shuf","gat","gate_feat"]
ORGAN_MODELS =["knn_expr","mlp","sage"]   # Organ 仅作近饱和参照
if not RUN_GAT: SUBREG_MODELS=[m for m in SUBREG_MODELS if m!="gat"]
TASKS={"Subregion":SUBREG_MODELS,"Organ":ORGAN_MODELS}
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)

import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GCNConv,SAGEConv,GATConv
DEV="cuda" if torch.cuda.is_available() else "cpu"
log("device",DEV, torch.cuda.get_device_name(0) if DEV=="cuda" else "")

# ===================== 数据载入(一次) =====================
Z=np.load(os.path.join(OUT,"06_splits.npz"),allow_pickle=True)
work_idx=Z["work_idx"]; gids=Z["gids"]
Xhvg=sp.load_npz(os.path.join(OUT,"cache_work_hvg.npz")).tocsr()
import anndata as ad
obs=ad.read_h5ad(H5AD,backed="r").obs
sample=obs["Sample"].astype(str).values
organ =obs["Organ"].astype(str).values
subreg=obs["Subregion"].astype(str).values
coords=np.column_stack([obs["x_scaled_image"].values,obs["y_scaled_image"].values]).astype(np.float64)
LABELS={"Organ":organ,"Subregion":subreg}
def frows(g): return np.searchsorted(gids,g)
def valid_idx(task,idx):
    if task=="Organ":   return idx[~np.isin(organ[idx], ["Other","nan","None",""])]
    else:               return idx[~np.isin(subreg[idx],["Other","nan","None","","Skin_other"])]

from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import balanced_accuracy_score as BA, accuracy_score as AC, f1_score as F1

# ===================== 续跑: 已完成集合 =====================
done=set()
if os.path.exists(RES_CSV):
    for r in csv.DictReader(open(RES_CSV)):
        done.add((r["task"],r["fold"],r["model"],r["seed"]))
    log(f"已完成 {len(done)} 条,将跳过。")
def csv_append(row):
    new=not os.path.exists(RES_CSV)
    with open(RES_CSV,"a",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["task","fold","model","seed","n_train","n_eval",
                                       "n_class","balanced_acc","accuracy","weighted_f1","epochs","sec"])
        if new: w.writeheader()
        w.writerow(row)

# ===================== 图 / KNN 工具 =====================
def knn_edges(xy,k=K):
    nnk=NearestNeighbors(n_neighbors=k+1,algorithm="kd_tree").fit(xy); _,idx=nnk.kneighbors(xy)
    src=np.repeat(np.arange(len(xy)),k); dst=idx[:,1:].reshape(-1)
    return np.vstack([np.concatenate([src,dst]),np.concatenate([dst,src])])
def build_graph(sections_nodes, mode="real", rng=None):
    eis=[]; off=0
    for nodes in sections_nodes:
        n=len(nodes)
        if mode=="real": e=knn_edges(coords[nodes])
        else:
            src=rng.integers(0,n,size=n*K); dst=rng.integers(0,n,size=n*K)
            e=np.vstack([np.concatenate([src,dst]),np.concatenate([dst,src])])
        eis.append(e+off); off+=n
    return np.concatenate(eis,axis=1)
def gpu_knn(Xtr,ytr,Xev,k=5,bs=4096):
    Xtr_t=torch.from_numpy(Xtr).float().to(DEV); Xev_t=torch.from_numpy(Xev).float().to(DEV)
    ytr_t=torch.from_numpy(ytr.astype(np.int64)).to(DEV); out=[]
    for i in range(0,len(Xev_t),bs):
        d=torch.cdist(Xev_t[i:i+bs],Xtr_t); idx=d.topk(k,largest=False).indices
        out.append(torch.mode(ytr_t[idx],dim=1).values)
    r=torch.cat(out).cpu().numpy(); del Xtr_t,Xev_t,ytr_t; torch.cuda.empty_cache(); return r

# ===================== 模型 =====================
class Net(nn.Module):
    def __init__(self,kind,ind,ncls):
        super().__init__(); self.kind=kind; self.dp=nn.Dropout(0.3)
        if kind in("mlp","coordmlp"): self.a=nn.Linear(ind,HID); self.b=nn.Linear(HID,HID)
        elif kind=="gcn": self.a=GCNConv(ind,HID); self.b=GCNConv(HID,HID)
        elif kind in("sage","sage_shuf"): self.a=SAGEConv(ind,HID); self.b=SAGEConv(HID,HID)
        elif kind=="gat": self.a=GATConv(ind,HID//HEADS,heads=HEADS); self.b=GATConv(HID,HID//HEADS,heads=HEADS)
        self.o=nn.Linear(HID,ncls)
    def forward(self,x,ei):
        if self.kind in("mlp","coordmlp"): h=F.relu(self.a(x)); h=self.dp(h); h=F.relu(self.b(h))
        else: h=F.relu(self.a(x,ei)); h=self.dp(h); h=F.relu(self.b(h,ei))
        return self.o(h)
class GateFeat(nn.Module):
    def __init__(self,ind,ncls):
        super().__init__(); self.dp=nn.Dropout(0.3)
        self.f1=nn.Linear(ind,HID); self.f2=nn.Linear(HID,HID)
        self.g1=SAGEConv(ind,HID); self.g2=SAGEConv(HID,HID)
        self.gate=nn.Sequential(nn.Linear(ind,64),nn.ReLU(),nn.Linear(64,1))
        self.o=nn.Linear(HID,ncls)
    def forward(self,x,ei):
        s=F.relu(self.f1(x)); s=self.dp(s); s=F.relu(self.f2(s))
        n=F.relu(self.g1(x,ei)); n=self.dp(n); n=F.relu(self.g2(n,ei))
        g=torch.sigmoid(self.gate(x)); return self.o(g*n+(1-g)*s)

# ===================== 单次训练 =====================
def train_one(model_kind, feats, graphs, ytr, NCLS, cw, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr,Xev,Ctr,Cev=feats; EItr_real,EIev_real,EItr_shuf,EIev_shuf=graphs
    use_coord = model_kind=="coordmlp"
    xt=np.hstack([Xtr,Ctr]) if use_coord else Xtr
    xe=np.hstack([Xev,Cev]) if use_coord else Xev
    ind=xt.shape[1]
    if model_kind=="sage_shuf": eit,eie=EItr_shuf,EIev_shuf
    elif model_kind in("gcn","sage","gat","gate_feat"): eit,eie=EItr_real,EIev_real
    else: eit=eie=None
    xt=torch.tensor(xt,dtype=torch.float32).to(DEV); xe=torch.tensor(xe,dtype=torch.float32).to(DEV)
    eit_t=torch.tensor(eit,dtype=torch.long).to(DEV) if eit is not None else None
    eie_t=torch.tensor(eie,dtype=torch.long).to(DEV) if eie is not None else None
    ytr_t=torch.tensor(ytr,dtype=torch.long).to(DEV)
    rng=np.random.default_rng(seed); perm=rng.permutation(len(ytr))
    vm=np.zeros(len(ytr),bool); vm[perm[:int(0.15*len(ytr))]]=True
    vm_t=torch.tensor(vm).to(DEV); tm_t=torch.tensor(~vm).to(DEV)
    m=(GateFeat(ind,NCLS) if model_kind=="gate_feat" else Net(model_kind,ind,NCLS)).to(DEV)
    opt=torch.optim.Adam(m.parameters(),lr=LR,weight_decay=WD)
    best=-1; bs=None; bad=0; ep=0
    for ep in range(1,MAXEP+1):
        m.train(); opt.zero_grad()
        out=m(xt,eit_t); F.cross_entropy(out[tm_t],ytr_t[tm_t],weight=cw).backward(); opt.step()
        m.eval()
        with torch.no_grad(): vp=m(xt,eit_t).argmax(1).cpu().numpy()[vm]
        v=BA(ytr[vm],vp)
        if v>best: best=v; bs={k:vv.cpu().clone() for k,vv in m.state_dict().items()}; bad=0
        else: bad+=1
        if bad>=PATIENCE: break
    m.load_state_dict(bs); m.eval()
    with torch.no_grad(): pred=m(xe,eie_t).argmax(1).cpu().numpy()
    del xt,xe,eit_t,eie_t,ytr_t; torch.cuda.empty_cache()
    return pred, ep

# ===================== 主循环 =====================
for task,model_list in TASKS.items():
    for fi,evsec in enumerate(SAMPLES):
        trsecs=[s for s in SAMPLES if s!=evsec]
        # 该折待办?
        pending=[(mm,sd) for mm in model_list for sd in (["-"] if mm.startswith("knn") else SEEDS)
                 if (task,evsec,mm,str(sd)) not in done]
        if not pending: continue
        log(f"\n===== task={task} fold(eval={evsec}) 待办 {len(pending)} 项 =====")
        # ---- 采样(种子无关,固定) ----
        srng=np.random.default_rng(1000+fi)
        def samp(sec):
            c=valid_idx(task,work_idx[sample[work_idx]==sec])
            return np.sort(srng.choice(c,min(PER_SEC,len(c)),replace=False))
        tr_nodes={s:samp(s) for s in trsecs}; ev_nodes=samp(evsec)
        # ---- 标签编码(仅训练类) ----
        le=LabelEncoder().fit(np.concatenate([LABELS[task][tr_nodes[s]] for s in trsecs]))
        NCLS=len(le.classes_)
        ev_nodes=ev_nodes[np.isin(LABELS[task][ev_nodes],le.classes_)]
        ytr=le.transform(np.concatenate([LABELS[task][tr_nodes[s]] for s in trsecs]))
        yev=le.transform(LABELS[task][ev_nodes])
        # ---- 特征(仅训练 fit) ----
        def dense(idx): return Xhvg[frows(idx)].toarray()
        Xtr_raw=np.vstack([dense(tr_nodes[s]) for s in trsecs])
        sc=StandardScaler().fit(Xtr_raw); pca=PCA(n_components=PCA_DIM,random_state=0).fit(sc.transform(Xtr_raw))
        Xtr=pca.transform(sc.transform(Xtr_raw)).astype(np.float32); del Xtr_raw
        Xev=pca.transform(sc.transform(dense(ev_nodes))).astype(np.float32)
        ctr_raw=np.vstack([coords[tr_nodes[s]] for s in trsecs])
        csc=StandardScaler().fit(ctr_raw)
        Ctr=csc.transform(ctr_raw).astype(np.float32); Cev=csc.transform(coords[ev_nodes]).astype(np.float32)
        feats=(Xtr,Xev,Ctr,Cev)
        # ---- 图 ----
        grng=np.random.default_rng(777+fi)
        EItr=build_graph([tr_nodes[s] for s in trsecs],"real")
        EIev=build_graph([ev_nodes],"real")
        EItr_s=build_graph([tr_nodes[s] for s in trsecs],"shuf",grng)
        EIev_s=build_graph([ev_nodes],"shuf",grng)
        graphs=(EItr,EIev,EItr_s,EIev_s)
        # ---- 纯度(评测点空间邻域真标签纯度) + 元数据落盘 ----
        meta=os.path.join(PRED,f"meta_{task}_{evsec}.npz")
        if not os.path.exists(meta):
            nn_=NearestNeighbors(n_neighbors=K+1,algorithm="kd_tree").fit(coords[ev_nodes])
            _,nidx=nn_.kneighbors(coords[ev_nodes]); nidx=nidx[:,1:]
            purity=(yev[nidx]==yev[:,None]).mean(1)
            np.savez_compressed(meta,ev_nodes=ev_nodes,yev=yev,purity=purity,classes=le.classes_)
        # ---- 类权重 ----
        cnt=np.bincount(ytr,minlength=NCLS).astype(np.float32); cnt[cnt==0]=1
        cw=torch.tensor(cnt.sum()/(NCLS*cnt),dtype=torch.float32).to(DEV)
        # ---- 跑待办 ----
        for mm,sd in pending:
            t0=time.time()
            if mm.startswith("knn"):
                if mm=="knn_expr": Xt,Xe=Xtr,Xev
                else: Xt,Xe=np.hstack([Ctr,Xtr]),np.hstack([Cev,Xev])
                pred=gpu_knn(Xt,ytr,Xe,k=5); ep=0; seedstr="-"
            else:
                pred,ep=train_one(mm,feats,graphs,ytr,NCLS,cw,sd); seedstr=str(sd)
            ba=BA(yev,pred); ac=AC(yev,pred); wf=F1(yev,pred,average="weighted")
            np.save(os.path.join(PRED,f"pred_{task}_{evsec}_{mm}_{seedstr}.npy"),pred.astype(np.int16))
            csv_append(dict(task=task,fold=evsec,model=mm,seed=seedstr,
                n_train=len(ytr),n_eval=len(yev),n_class=NCLS,
                balanced_acc=round(ba,4),accuracy=round(ac,4),weighted_f1=round(wf,4),
                epochs=ep,sec=round(time.time()-t0,1)))
            done.add((task,evsec,mm,seedstr))
            log(f"  {mm:12s} seed={seedstr:>2s} bAcc={ba:.3f} acc={ac:.3f} wF1={wf:.3f} ({time.time()-t0:.0f}s)")

# ===================== 聚合分析 =====================
log("\n所有运行完成,开始聚合 ...")
rows=list(csv.DictReader(open(RES_CSV)))
def fnum(r,k): return float(r[k])
import collections
print("\n"+"="*84); print("表1: 各模型总体表现 (4折×3种子, mean±std)"); print("="*84)
for task in TASKS:
    print(f"\n--- {task} ---")
    print(f"{'model':14s}{'balanced_acc':>18s}{'accuracy':>16s}{'weighted_f1':>16s}{'n':>5s}")
    agg=collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["task"]!=task: continue
        for k in ["balanced_acc","accuracy","weighted_f1"]: agg[r["model"]][k].append(fnum(r,k))
    order=TASKS[task]
    for mm in order:
        if mm not in agg: continue
        def ms(k): a=np.array(agg[mm][k]); return f"{a.mean():.3f}±{a.std():.3f}"
        print(f"{mm:14s}{ms('balanced_acc'):>18s}{ms('accuracy'):>16s}{ms('weighted_f1'):>16s}{len(agg[mm]['accuracy']):>5d}")

# ---- 纯度分桶(Subregion, 跨折pooled, 跨种子mean±std) ----
print("\n"+"="*84); print("表2: Subregion 各纯度桶 accuracy (跨折pooled, 跨种子 mean±std)"); print("="*84)
edges=[0,0.5,0.7,0.85,0.95,1.0001]; blab=["0-.5","-.7","-.85","-.95","-1.0"]
metas={s:np.load(os.path.join(PRED,f"meta_Subregion_{s}.npz")) for s in SAMPLES}
def per_bin_acc(model):
    seeds=SEEDS if not model.startswith("knn") else ["-"]
    out={b:[] for b in blab}
    for sd in seeds:
        pur=[]; corr=[]
        for s in SAMPLES:
            fp=os.path.join(PRED,f"pred_Subregion_{s}_{model}_{sd}.npy")
            if not os.path.exists(fp): return None
            p=np.load(fp); m=metas[s]; pur.append(m["purity"]); corr.append((p==m["yev"]).astype(float))
        pur=np.concatenate(pur); corr=np.concatenate(corr)
        for i in range(len(edges)-1):
            mb=(pur>=edges[i])&(pur<edges[i+1])
            out[blab[i]].append(corr[mb].mean() if mb.any() else np.nan)
    return out
print(f"{'model':14s}"+"".join(f"{b:>14s}" for b in blab))
for mm in SUBREG_MODELS:
    pb=per_bin_acc(mm)
    if pb is None: continue
    cells=[]
    for b in blab:
        a=np.array(pb[b]); cells.append(f"{np.nanmean(a):.3f}±{np.nanstd(a):.3f}")
    print(f"{mm:14s}"+"".join(f"{c:>14s}" for c in cells))

# ---- 真假图 & 边界vs核心 ----
print("\n"+"="*84); print("表3: 关键对照"); print("="*84)
def overall(model,task="Subregion"):
    v=[fnum(r,"balanced_acc") for r in rows if r["task"]==task and r["model"]==model]
    return (np.mean(v),np.std(v)) if v else (np.nan,np.nan)
sr=overall("sage"); ss=overall("sage_shuf"); ml=overall("mlp")
print(f"  真图SAGE bAcc = {sr[0]:.3f}±{sr[1]:.3f}")
print(f"  假图SAGE bAcc = {ss[0]:.3f}±{ss[1]:.3f}   Δ(真-假)={sr[0]-ss[0]:+.3f}  [图对照差值]")
print(f"  纯MLP   bAcc = {ml[0]:.3f}±{ml[1]:.3f}   最佳空间-MLP={max(sr[0],overall('gat')[0] if RUN_GAT else -1)-ml[0]:+.3f}")
# 边界vs核心(pooled)
def core_bnd(model,TH=0.85):
    cc=[];bb=[]; seeds=SEEDS if not model.startswith("knn") else ["-"]
    for sd in seeds:
        pc=[];pb=[];yc=[];yb=[]
        for s in SAMPLES:
            fp=os.path.join(PRED,f"pred_Subregion_{s}_{model}_{sd}.npy")
            if not os.path.exists(fp): return None
            p=np.load(fp); m=metas[s]; core=m["purity"]>=TH
            pc.append(p[core]==m["yev"][core]); pb.append(p[~core]==m["yev"][~core])
        cc.append(np.concatenate(pc).mean()); bb.append(np.concatenate(pb).mean())
    return np.mean(cc),np.mean(bb)
print(f"\n  {'model':14s}{'core_acc':>10s}{'bnd_acc':>10s}")
for mm in SUBREG_MODELS:
    cb=core_bnd(mm)
    if cb: print(f"  {mm:14s}{cb[0]:10.3f}{cb[1]:10.3f}")
bnd_frac=np.mean([ (metas[s]["purity"]<0.85).mean() for s in SAMPLES])
print(f"\n  边界区(纯度<0.85)占比 ≈ {bnd_frac:.3f}")
print("\n[完成] 明细 CSV: 12_results.csv | 预测: outputs/preds/ | 可重跑续算")
