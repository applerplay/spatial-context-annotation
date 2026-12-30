import os, time, warnings
import numpy as np, scipy.sparse as sp
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT="/mnt/e/whole_body/outputs"
H5AD="/mnt/e/whole_body/data/GSE248904_All_Samples.h5ad"
SAMPLES=["CTRL_1","CTRL_2","LPS_1","LPS_2"]; EVAL_SEC="CTRL_1"
TRAIN_SECS=[s for s in SAMPLES if s!=EVAL_SEC]
SEED=42; rng=np.random.default_rng(SEED)
PER_SEC=60000; HID=128; PCA_DIM=50; K=15
MAXEP=200; PATIENCE=30; LR=0.01; WD=5e-4
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)

import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import SAGEConv
DEV="cuda" if torch.cuda.is_available() else "cpu"

# ---------- 载入 ----------
Z=np.load(os.path.join(OUT,"06_splits.npz"),allow_pickle=True)
work_idx=Z["work_idx"]; gids=Z["gids"]
Xhvg=sp.load_npz(os.path.join(OUT,"cache_work_hvg.npz")).tocsr()
gene_names=np.array([l.strip() for l in open(os.path.join(OUT,"hvg_genes.txt"))])
import anndata as ad
obs=ad.read_h5ad(H5AD,backed="r").obs
sample=obs["Sample"].astype(str).values
subreg=obs["Subregion"].astype(str).values
organ =obs["Organ"].astype(str).values
coords=np.column_stack([obs["x_scaled_image"].values,obs["y_scaled_image"].values]).astype(np.float64)
def frows(g): return np.searchsorted(gids,g)
def valid_sub(idx): return idx[~np.isin(subreg[idx],["Other","nan","None","","Skin_other"])]

# ---------- 采样(与09同序,复现同一批节点) ----------
def samp(sec):
    c=valid_sub(work_idx[sample[work_idx]==sec])
    return np.sort(rng.choice(c,min(PER_SEC,len(c)),replace=False))
tr_nodes={s:samp(s) for s in TRAIN_SECS}; ev_nodes=samp(EVAL_SEC)

from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import balanced_accuracy_score as BA, accuracy_score as AC, f1_score as F1

le=LabelEncoder().fit(np.concatenate([subreg[tr_nodes[s]] for s in TRAIN_SECS])); NCLS=len(le.classes_)
ev_nodes=ev_nodes[np.isin(subreg[ev_nodes],le.classes_)]
log("评测节点",len(ev_nodes),"类别",NCLS)

def dense(idx): return Xhvg[frows(idx)].toarray()
Xtr_raw=np.vstack([dense(tr_nodes[s]) for s in TRAIN_SECS])
sc=StandardScaler().fit(Xtr_raw)
pca=PCA(n_components=PCA_DIM,random_state=SEED).fit(sc.transform(Xtr_raw))
def emb(idx): return pca.transform(sc.transform(dense(idx))).astype(np.float32)
Xtr=np.vstack([emb(tr_nodes[s]) for s in TRAIN_SECS]); Xev=emb(ev_nodes)
ytr=le.transform(np.concatenate([subreg[tr_nodes[s]] for s in TRAIN_SECS]))
yev=le.transform(subreg[ev_nodes])
allcoo_tr=np.vstack([coords[tr_nodes[s]] for s in TRAIN_SECS])
csc=StandardScaler().fit(allcoo_tr)
Ctr=csc.transform(allcoo_tr).astype(np.float32); Cev=csc.transform(coords[ev_nodes]).astype(np.float32)

# ---------- 边界度: 评测点空间近邻(真标签)纯度 ----------
log("计算评测点邻居纯度(边界度)...")
nn_ev=NearestNeighbors(n_neighbors=K+1,algorithm="kd_tree").fit(coords[ev_nodes])
_,nidx=nn_ev.kneighbors(coords[ev_nodes]); nidx=nidx[:,1:]
purity=(yev[nidx]==yev[:,None]).mean(1)   # 每个评测点: 同亚区邻居比例

# ---------- 建图(真图 k=15) ----------
def knn_edges(xy,k=K):
    nnk=NearestNeighbors(n_neighbors=k+1,algorithm="kd_tree").fit(xy); _,idx=nnk.kneighbors(xy)
    src=np.repeat(np.arange(len(xy)),k); dst=idx[:,1:].reshape(-1)
    return np.vstack([np.concatenate([src,dst]),np.concatenate([dst,src])])
def build(sections):
    eis=[]; off=0
    for nodes in sections:
        e=knn_edges(coords[nodes])+off; eis.append(e); off+=len(nodes)
    return np.concatenate(eis,axis=1)
EItr=build([tr_nodes[s] for s in TRAIN_SECS]); EIev=build([ev_nodes])

# ---------- 模型 ----------
class Net(nn.Module):
    def __init__(self,kind,ind):
        super().__init__(); self.kind=kind; self.dp=nn.Dropout(0.3)
        if kind in("mlp","coordmlp"): self.a=nn.Linear(ind,HID); self.b=nn.Linear(HID,HID)
        else: self.a=SAGEConv(ind,HID); self.b=SAGEConv(HID,HID)
        self.o=nn.Linear(HID,NCLS)
    def forward(self,x,ei):
        if self.kind in("mlp","coordmlp"): h=F.relu(self.a(x)); h=self.dp(h); h=F.relu(self.b(h))
        else: h=F.relu(self.a(x,ei)); h=self.dp(h); h=F.relu(self.b(h,ei))
        return self.o(h)
cnt=np.bincount(ytr,minlength=NCLS).astype(np.float32); cnt[cnt==0]=1
cw=torch.tensor(cnt.sum()/(NCLS*cnt),dtype=torch.float32).to(DEV)
ntr=len(ytr); perm=rng.permutation(ntr); vm=np.zeros(ntr,bool); vm[perm[:int(0.15*ntr)]]=True
vm_t=torch.tensor(vm).to(DEV); tm_t=torch.tensor(~vm).to(DEV)
def TT(a,l=False): return torch.tensor(a,dtype=torch.long if l else torch.float32).to(DEV)
ytr_t=TT(ytr,True)
def fit_predict(kind):
    torch.manual_seed(SEED)
    if kind=="coordmlp": xt=TT(np.hstack([Xtr,Ctr])); xe=TT(np.hstack([Xev,Cev])); ind=PCA_DIM+2
    else: xt=TT(Xtr); xe=TT(Xev); ind=PCA_DIM
    eit=TT(EItr,True) if kind=="sage" else None; eie=TT(EIev,True) if kind=="sage" else None
    m=Net(kind,ind).to(DEV); opt=torch.optim.Adam(m.parameters(),lr=LR,weight_decay=WD)
    best=-1; bs=None; bad=0
    for ep in range(1,MAXEP+1):
        m.train(); opt.zero_grad()
        out=m(xt,eit); F.cross_entropy(out[tm_t],ytr_t[tm_t],weight=cw).backward(); opt.step()
        m.eval()
        with torch.no_grad(): vp=m(xt,eit).argmax(1).cpu().numpy()[vm]
        v=BA(ytr[vm],vp)
        if v>best: best=v; bs={k:vv.cpu().clone() for k,vv in m.state_dict().items()}; bad=0
        else: bad+=1
        if bad>=PATIENCE: break
    m.load_state_dict(bs); m.eval()
    with torch.no_grad(): p=m(xe,eie).argmax(1).cpu().numpy()
    return p
log("训练 mlp / coordmlp / sage ...")
P={k:fit_predict(k) for k in ["mlp","coordmlp","sage"]}
for k,p in P.items(): log(f"  {k:9s} 全集 bAcc={BA(yev,p):.3f} acc={AC(yev,p):.3f}")

# ================= STEP1: 纯度分桶 × 精度 =================
print("\n"+"="*72); print("[1] 精度随'边界度'变化 (纯度越低=越靠边界)"); print("="*72)
edges=[0,0.5,0.7,0.85,0.95,1.0001]; labelsb=["0-.5","-.7","-.85","-.95","-1.0"]
print(f"{'purity_bin':12s}{'n':>8s}{'mlp':>8s}{'coordmlp':>10s}{'sage':>8s}{'sage-mlp':>10s}")
bin_rows=[]
for i in range(len(edges)-1):
    m=(purity>=edges[i])&(purity<edges[i+1]); n=int(m.sum())
    if n==0: continue
    a={k:AC(yev[m],P[k][m]) for k in P}
    print(f"{labelsb[i]:12s}{n:8d}{a['mlp']:8.3f}{a['coordmlp']:10.3f}{a['sage']:8.3f}{a['sage']-a['mlp']:10.3f}")
    bin_rows.append(dict(bin=labelsb[i],n=n,**{k:round(a[k],4) for k in P},
                         sage_minus_mlp=round(a['sage']-a['mlp'],4)))

# ================= STEP2: 核心 vs 边界 二分 =================
TH=0.85
core=purity>=TH; bnd=~core
print("\n"+"="*72); print(f"[2] 核心区(纯度>={TH}) vs 边界区  | 边界占比={bnd.mean():.3f}"); print("="*72)
print(f"{'model':10s}{'core_acc':>10s}{'bnd_acc':>10s}{'err在边界%':>12s}")
s2=[]
for k in P:
    err=(P[k]!=yev); fe=err[bnd].sum()/max(err.sum(),1)
    ca,ba_=AC(yev[core],P[k][core]),AC(yev[bnd],P[k][bnd])
    print(f"{k:10s}{ca:10.3f}{ba_:10.3f}{fe:12.3f}")
    s2.append(dict(model=k,core_acc=round(ca,4),bnd_acc=round(ba_,4),err_frac_bnd=round(float(fe),4)))
gap_core=AC(yev[core],P['sage'][core])-AC(yev[core],P['mlp'][core])
gap_bnd =AC(yev[bnd], P['sage'][bnd]) -AC(yev[bnd], P['mlp'][bnd])
print(f"\n  SAGE−MLP 优势: 核心区={gap_core:+.3f}  边界区={gap_bnd:+.3f}  (差距应集中在边界)")

# ================= STEP3: 肝脏 zonation 专项 =================
print("\n"+"="*72); print("[3] 肝脏 Pericentral/Periportal 是否为连续梯度"); print("="*72)
liv=(organ[ev_nodes]=="LI")
liv_subs=np.unique(subreg[ev_nodes][liv])
log("肝脏评测亚区:",list(liv_subs))
PC=["Glul","Cyp2e1","Cyp1a2","Oat","Slc1a2","Gulo","Cyp2c29","Lect2","Cyp27a1","Axin2"]
PP=["Cyp2f2","Ass1","Asl","Sds","Hal","Arg1","Pck1","Aldob","Uroc1","Hpx","Cth","Gls2"]
def cols(names): return [i for i,g in enumerate(gene_names) if g in names]
ipc,ipp=cols(PC),cols(PP)
log(f"命中分带 marker: 中央{[gene_names[i] for i in ipc]} | 门管{[gene_names[i] for i in ipp]}")
have_pc=("Pericentral" in liv_subs); have_pp=("Periportal" in liv_subs)
zon=None
if liv.sum()>50 and ipc and ipp:
    Xliv=Xhvg[frows(ev_nodes[liv])].toarray()
    z=(Xliv-Xliv.mean(0))/(Xliv.std(0)+1e-8)
    zon=z[:,ipc].mean(1)-z[:,ipp].mean(1)    # 高=偏中央, 低=偏门管
    sl=subreg[ev_nodes][liv]
    if have_pc and have_pp:
        a=zon[sl=="Pericentral"]; b=zon[sl=="Periportal"]
        # 重叠度: 两分布交叠比例(用阈值=中点)
        thr=(a.mean()+b.mean())/2
        overlap=((a<thr).mean()+ (b>thr).mean())/2
        log(f"  中央分带评分: Pericentral 均值={a.mean():+.2f} Periportal 均值={b.mean():+.2f}")
        log(f"  两类错置比例(重叠度)={overlap:.3f}  (越高=越像连续梯度而非两簇)")
    # zonation 评分的空间自相关(Moran-like: 邻居评分相关)
    nnl=NearestNeighbors(n_neighbors=11,algorithm="kd_tree").fit(coords[ev_nodes[liv]])
    _,li=nnl.kneighbors(coords[ev_nodes[liv]]); li=li[:,1:]
    nb_mean=zon[li].mean(1)
    moran=np.corrcoef(zon,nb_mean)[0,1]
    log(f"  zonation评分空间自相关={moran:.3f}  (高=空间上平滑渐变=梯度特征)")

# 肝脏 Peri 节点 vs 其他肝脏节点的纯度
if have_pc or have_pp:
    peri=np.isin(subreg[ev_nodes],["Pericentral","Periportal"])&liv
    other_liv=liv&~peri
    log(f"  纯度: 肝脏Peri区={purity[peri].mean():.3f}  肝脏其他={purity[other_liv].mean() if other_liv.sum() else float('nan'):.3f}  全体={purity.mean():.3f}")
    log("  比较 Peri 区与其他肝脏区域的邻域纯度。")

# ================= 图 =================
try:
    fig,ax=plt.subplots(1,3,figsize=(16,5))
    if liv.sum()>20:
        xy=coords[ev_nodes[liv]]
        # (a) 真实亚区
        for i,s in enumerate(liv_subs):
            mm=subreg[ev_nodes][liv]==s
            ax[0].scatter(xy[mm,0],xy[mm,1],s=3,label=s)
        ax[0].set_title("肝脏 真实亚区"); ax[0].legend(markerscale=3,fontsize=7); ax[0].invert_yaxis(); ax[0].set_aspect("equal")
        # (b) zonation 评分
        if zon is not None:
            sc2=ax[1].scatter(xy[:,0],xy[:,1],s=3,c=zon,cmap="coolwarm")
            plt.colorbar(sc2,ax=ax[1]); ax[1].set_title("分带评分(红=中央/蓝=门管)")
            ax[1].invert_yaxis(); ax[1].set_aspect("equal")
        # (c) 评分分布重叠
        if zon is not None and have_pc and have_pp:
            ax[2].hist(zon[subreg[ev_nodes][liv]=="Pericentral"],bins=40,alpha=.6,label="Pericentral")
            ax[2].hist(zon[subreg[ev_nodes][liv]=="Periportal"],bins=40,alpha=.6,label="Periportal")
            ax[2].set_title("分带评分分布(重叠=连续梯度)"); ax[2].legend(fontsize=8)
    plt.tight_layout(); fp=os.path.join(OUT,"10_liver_zonation.png"); plt.savefig(fp,dpi=110); plt.close()
    import pandas as _pd
    _df=_pd.DataFrame({"x":xy[:,0],"y":xy[:,1],"zonation":zon,"subregion":subreg[ev_nodes][liv]})
    _df.to_csv(os.path.join(OUT,"10_liver_zonation.csv"),index=False)
    print(f"[已存] 10_liver_zonation.csv ({len(_df)} 肝脏spot, zonation评分+坐标+分区)")
    log("已存图:",fp)
except Exception as e: log("画图跳过:",repr(e)[:120])

# ---------- 保存 ----------
import csv,json
with open(os.path.join(OUT,"10_purity_bins.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(bin_rows[0].keys())); w.writeheader(); [w.writerow(r) for r in bin_rows]
np.savez_compressed(os.path.join(OUT,"10_pernode.npz"),
    ev_nodes=ev_nodes,yev=yev,purity=purity,**{f"pred_{k}":v for k,v in P.items()})

print("\n"+"="*72); print("描述性比较")
print("="*72)
print(f"""  边界占比 = {bnd.mean():.3f}
  比较核心区与边界区的模型表现，见 [2]。
  SAGE−MLP: 核心 {gap_core:+.3f} vs 边界 {gap_bnd:+.3f}
    分别报告两个区域的差值。
  肝脏分带评分及其空间分布见 [3]。
  该分析限于所选切片和抽样点。""")
