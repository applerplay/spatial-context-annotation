"""
Kuppe 2022 心脏数据 - 在留出患者上比较真实图与随机图。
expr-SAGE leave-one-patient-out, 真实空间图 vs shuffle图
验证 "真图 > 假图" 是否在心脏(第二器官)上复现
"""
import os, glob, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)

KD="/mnt/e/spatial_diff/dataset/kuppe_heart"
OUT="/mnt/e/whole_body/outputs"; os.makedirs(OUT,exist_ok=True)
SEED=42; K=15; HVG=2000; NPC=100; HID=128; EPOCHS=200; PATIENCE=30; SEEDS=[0,1,2]

import scanpy as sc, anndata as adlib
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score as BA
from torch_geometric.nn import SAGEConv
device="cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED); np.random.seed(SEED)

# ---- 患者ID从文件名解析(P后面的数字) ----
def patient_of(fname):
    base=os.path.basename(fname).replace(".h5ad","")
    # 取最后一个 P<number>
    import re
    m=re.findall(r"P(\d+)", base)
    return f"P{m[-1]}" if m else base

files=sorted(glob.glob(f"{KD}/*.h5ad"))
log(f"找到{len(files)}个切片")

# ---- 载入所有切片 ----
SLICES=[]
for f in files:
    ad=sc.read_h5ad(f)
    pid=patient_of(f)
    # 坐标
    coo=ad.obsm["X_spatial"] if "X_spatial" in ad.obsm else ad.obsm["spatial"]
    coo=np.asarray(coo,dtype=float)
    y=ad.obs["cell_type_original"].astype(str).values
    SLICES.append(dict(name=os.path.basename(f).replace(".h5ad",""),pid=pid,ad=ad,coo=coo,y=y))
    log(f"  {os.path.basename(f).replace('.h5ad','')}: patient={pid}, {ad.shape[0]}spots, {len(set(y))}类")

patients=sorted(set(s["pid"] for s in SLICES))
log(f"共{len(patients)}个患者: {patients}")

# ---- 统一基因集(取交集) + 统一标签编码 ----
common=set(SLICES[0]["ad"].var_names)
for s in SLICES[1:]: common&=set(s["ad"].var_names)
common=sorted(common); log(f"共同基因: {len(common)}")
all_y=np.concatenate([s["y"] for s in SLICES])
le=LabelEncoder().fit(all_y); NCLASS=len(le.classes_)
log(f"全局类别({NCLASS}): {list(le.classes_)}")
for s in SLICES:
    s["X"]=s["ad"][:,common].X
    import scipy.sparse as sp
    s["X"]=s["X"].toarray() if sp.issparse(s["X"]) else np.asarray(s["X"])
    s["yc"]=le.transform(s["y"])

# ---- HVG(在训练集上选) ----
def select_hvg(Xconcat):
    a=adlib.AnnData(X=Xconcat.copy())
    sc.pp.highly_variable_genes(a,n_top_genes=HVG,flavor="seurat")
    return np.where(a.var["highly_variable"].values)[0]

# ---- 建图 ----
def build_edges(coo,k=K,shuffle=False,seed=0):
    n=len(coo)
    nn=NearestNeighbors(n_neighbors=min(k+1,n)).fit(coo); _,idx=nn.kneighbors(coo)
    src=np.repeat(np.arange(n),idx.shape[1]-1)
    dst=idx[:,1:].reshape(-1)
    if shuffle:
        # 保持边数与度分布近似, 仅打乱目标端: 破坏空间对应关系
        rng=np.random.default_rng(seed)
        dst=rng.integers(0,n,size=len(src))
    ei=np.vstack([np.concatenate([src,dst]),np.concatenate([dst,src])])
    return torch.tensor(ei,dtype=torch.long)

# ---- expr-SAGE模型 ----
class SAGE(nn.Module):
    def __init__(self,din,h,nc):
        super().__init__()
        self.c1=SAGEConv(din,h); self.c2=SAGEConv(h,nc); self.dp=nn.Dropout(0.3)
    def forward(self,x,ei):
        x=F.relu(self.c1(x,ei)); x=self.dp(x); return self.c2(x,ei)

def class_weights(yc,nc):
    cnt=np.bincount(yc,minlength=nc).astype(float); cnt[cnt==0]=1
    w=cnt.sum()/(nc*cnt); return torch.tensor(w,dtype=torch.float32,device=device)

def run_one(train_slices, test_slice, shuffle, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr_raw=np.vstack([s["X"] for s in train_slices])
    hv=select_hvg(Xtr_raw)
    scaler=StandardScaler().fit(Xtr_raw[:,hv])
    pca=PCA(NPC,random_state=seed).fit(scaler.transform(Xtr_raw[:,hv]))
    def feat(s): return pca.transform(scaler.transform(s["X"][:,hv])).astype(np.float32)
    # 训练图: 各训练切片分别建图, 拼成大图(块对角)
    def make_graph(slices):
        feats=[]; labels=[]; edges=[]; offset=0
        for s in slices:
            f=feat(s); feats.append(f); labels.append(s["yc"])
            ei=build_edges(s["coo"],K,shuffle,seed)+offset
            edges.append(ei); offset+=len(f)
        X=torch.tensor(np.vstack(feats),device=device)
        Y=torch.tensor(np.concatenate(labels),dtype=torch.long,device=device)
        E=torch.cat(edges,dim=1).to(device)
        return X,Y,E
    Xtr,Ytr,Etr=make_graph(train_slices)
    Xte,Yte,Ete=make_graph([test_slice])
    # val split
    n=len(Ytr); idx=np.random.permutation(n); nval=int(0.15*n)
    vmask=torch.zeros(n,dtype=torch.bool); vmask[idx[:nval]]=True; tmask=~vmask
    model=SAGE(NPC,HID,NCLASS).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=0.01,weight_decay=5e-4)
    w=class_weights(Ytr[tmask].cpu().numpy(),NCLASS)
    best=0; best_state=None; bad=0
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad()
        out=model(Xtr,Etr); loss=F.cross_entropy(out[tmask],Ytr[tmask],weight=w)
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vp=model(Xtr,Etr)[vmask].argmax(1).cpu().numpy()
            va=BA(Ytr[vmask].cpu().numpy(),vp)
        if va>best: best=va; best_state={k:v.clone() for k,v in model.state_dict().items()}; bad=0
        else:
            bad+=1
            if bad>=PATIENCE: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pred=model(Xte,Ete).argmax(1).cpu().numpy()
    return BA(Yte.cpu().numpy(),pred)

# ---- Leave-one-patient-out × 真假图 × 多seed ----
rows=[]
for test_pid in patients:
    test_sl=[s for s in SLICES if s["pid"]==test_pid]
    train_sl=[s for s in SLICES if s["pid"]!=test_pid]
    if len(train_sl)==0: continue
    for test_slice in test_sl:  # 该患者可能多切片
        for shuf in [False,True]:
            accs=[]
            for sd in SEEDS:
                a=run_one(train_sl,test_slice,shuf,sd); accs.append(a)
            tag="shuffled" if shuf else "real"
            m,s=np.mean(accs),np.std(accs)
            rows.append(dict(test_patient=test_pid,test_slice=test_slice["name"],graph=tag,bAcc_mean=m,bAcc_std=s))
            log(f"  test={test_slice['name']:22s} {tag:9s} bAcc={m:.3f}±{s:.3f}")

df=pd.DataFrame(rows)
df.to_csv(os.path.join(OUT,"67_kuppe_causal.csv"),index=False)

# ---- 汇总: 真 vs 假 ----
print("\n"+"="*60); print("Kuppe心脏 - 空间图对照(跨患者LOOCV)"); print("="*60)
real=df[df["graph"]=="real"]["bAcc_mean"]
shuf=df[df["graph"]=="shuffled"]["bAcc_mean"]
print(f"  真实空间图: {real.mean():.3f} ± {real.std():.3f}  (n={len(real)} test slices)")
print(f"  shuffle图:  {shuf.mean():.3f} ± {shuf.std():.3f}")
print(f"  Δ(真-假) = {real.mean()-shuf.mean():+.3f}")
# 配对(同切片真vs假)
piv=df.pivot_table(index="test_slice",columns="graph",values="bAcc_mean")
piv["delta"]=piv["real"]-piv["shuffled"]
print("\n  逐切片配对 Δ:")
for sl,r in piv.iterrows(): print(f"    {sl:22s} real={r['real']:.3f} shuf={r['shuffled']:.3f} Δ={r['delta']:+.3f}")
print(f"\n  配对Δ均值={piv['delta'].mean():+.3f}, 正Δ切片数={int((piv['delta']>0).sum())}/{len(piv)}")
piv.to_csv(os.path.join(OUT,"67_kuppe_paired.csv"))
print("\n[已存] 67_kuppe_causal.csv + 67_kuppe_paired.csv")
