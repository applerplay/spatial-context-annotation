"""
74. 多尺度 SAGE 网格搜索 (leave-one-individual-out, train-only 预处理)

网格:
  SCALE_SETS : 邻域尺度组合
  HIDDENS    : 每分支隐藏维
  FUSIONS    : concat / attention / residual  三种融合

探索性判据（仅用于终端提示，输出所有配置）
  - 两个边界组中的最大增量是否达到 +0.03。
  - 末尾汇总比较最高 bAcc 与 0.56。逐配置标记额外要求均值减两倍标准差超过 SpaGCN。
  在同一组评估结果上筛选的最高值仅供描述。

基线(单尺度k=15) 每次一起跑, sanity check 应 ~0.53
输出: 74_multiscale_grid.csv
"""
import os, time, warnings, itertools
import numpy as np, pandas as pd, scipy.sparse as sp
warnings.filterwarnings("ignore")
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)

DLPFC="/mnt/e/spatial_diff/dataset/DLPFC"; OUT="/mnt/e/whole_body/outputs"
FEAT=os.path.join(OUT,"dlpfc_uni")
SUBJECTS={"subj1":["151507","151508","151509","151510"],
          "subj2":["151669","151670","151671","151672"],
          "subj3":["151673","151674","151675","151676"]}
ALL=[s for v in SUBJECTS.values() for s in v]; SEED=42; SEEDS=[0,1,2]; K=15
EDGES=[0,0.5,0.7,0.85,0.95,1.0001]; BLAB=["<.5",".5-.7",".7-.85",".85-.95",">.95"]
SPAGCN=0.531

# ---------------- 网格 ----------------
SCALE_SETS=[
    [5,15,30],
    [3,5,10,20,40],
    [5,10,20],
    [10,20,40],
]
HIDDENS=[48,64,96]
FUSIONS=["concat","attention","residual"]

import torch, torch.nn as nn, torch.nn.functional as F, scanpy as sc, anndata as adlib
from torch_geometric.nn import SAGEConv
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score as BA, accuracy_score as AC
DEV="cuda" if torch.cuda.is_available() else "cpu"; log("device",DEV)

DATA={}
for s in ALL:
    mc=os.path.join(FEAT,f"{s}_meta.csv")
    if not os.path.exists(mc): continue
    df=pd.read_csv(mc)
    ad=sc.read_10x_h5(os.path.join(DLPFC,s,"filtered_feature_bc_matrix.h5")); ad.var_names_make_unique()
    ad.obs_names=[b.split("-")[0] for b in ad.obs_names]
    sc.pp.normalize_total(ad,target_sum=1e4); sc.pp.log1p(ad)
    bc=[b.split("-")[0] for b in df["barcode"]]; sset=set(ad.obs_names)
    mask=np.array([b in sset for b in bc]); ad=ad[[b for b in bc if b in sset]]
    DATA[s]=dict(ad=ad,y=df["layer_guess_reordered"].values[mask],
                 coo=df[["pxl_row","pxl_col"]].values.astype(float)[mask])
have=[s for s in ALL if s in DATA]
common=set(DATA[have[0]]["ad"].var_names)
for s in have[1:]: common&=set(DATA[s]["ad"].var_names)
common=sorted(common)
for s in have: DATA[s]["expr"]=DATA[s]["ad"][:,common].X.tocsr().astype(np.float32)
log(f"载入 {len(have)} 切片")

def hvg_idx(Xsp,n=2000):
    a=adlib.AnnData(X=Xsp.copy()); sc.pp.highly_variable_genes(a,n_top_genes=n,flavor="seurat")
    return np.where(a.var["highly_variable"].values)[0]
def edges_k(xy,k):
    nn=NearestNeighbors(n_neighbors=min(k+1,len(xy))).fit(xy); _,idx=nn.kneighbors(xy); idx=idx[:,1:]
    n=len(xy); src=np.repeat(np.arange(n),idx.shape[1]); dst=idx.reshape(-1)
    return np.vstack([np.concatenate([src,dst]),np.concatenate([dst,src])])
def purity(coo,Y,k=K):
    nn=NearestNeighbors(n_neighbors=min(k+1,len(coo))).fit(coo); _,ni=nn.kneighbors(coo)
    return (Y[ni[:,1:]]==Y[:,None]).mean(1)

class MultiScale(nn.Module):
    def __init__(self,ind,nc,ns,hid,fusion):
        super().__init__(); self.dp=nn.Dropout(0.3); self.ns=ns; self.fusion=fusion; self.hid=hid
        self.b1=nn.ModuleList([SAGEConv(ind,hid) for _ in range(ns)])
        self.b2=nn.ModuleList([SAGEConv(hid,hid) for _ in range(ns)])
        if fusion=="concat":
            self.o=nn.Linear(hid*ns,nc)
        elif fusion=="attention":
            self.att=nn.Linear(hid,1); self.o=nn.Linear(hid,nc)
        elif fusion=="residual":
            self.proj=nn.Linear(ind,hid); self.o=nn.Linear(hid,nc)
    def forward(self,x,eis):
        hs=[]
        for i in range(self.ns):
            h=F.relu(self.b1[i](x,eis[i])); h=self.dp(h); h=F.relu(self.b2[i](h,eis[i])); hs.append(h)
        H=torch.stack(hs,1)   # [N, ns, hid]
        if self.fusion=="concat":
            z=H.reshape(H.shape[0],-1)
        elif self.fusion=="attention":
            w=torch.softmax(self.att(H).squeeze(-1),1).unsqueeze(-1)  # [N,ns,1]
            z=(H*w).sum(1)
        elif self.fusion=="residual":
            z=self.proj(x)+H.mean(1)   # 各尺度均值 + 输入残差
        return self.o(z)

def build_fold(held):
    tes=[s for s in SUBJECTS[held] if s in DATA]; trs=[s for s in have if s not in tes]
    Xtr_sp=sp.vstack([DATA[s]["expr"] for s in trs]).tocsr(); hv=hvg_idx(Xtr_sp)
    Etr=Xtr_sp[:,hv].toarray()
    ytr_raw=np.concatenate([DATA[s]["y"] for s in trs])
    le=LabelEncoder().fit(ytr_raw); ytr=le.transform(ytr_raw); nc=len(le.classes_)
    scaler=StandardScaler().fit(Etr); pca=PCA(100,random_state=SEED).fit(scaler.transform(Etr))
    P=lambda X: pca.transform(scaler.transform(X)).astype(np.float32)
    te=[]
    for s in tes:
        ke=np.isin(DATA[s]["y"],le.classes_)
        te.append(dict(X=P(DATA[s]["expr"][:,hv].toarray()[ke]),coo=DATA[s]["coo"][ke],
                       y=le.transform(DATA[s]["y"][ke]),pur=purity(DATA[s]["coo"][ke],le.transform(DATA[s]["y"][ke]))))
    return dict(Etr=P(Etr),ytr=ytr,nc=nc,trs_coo=[DATA[s]["coo"] for s in trs],te=te)

def cls_w(ytr,nc):
    c=np.bincount(ytr,minlength=nc).astype(np.float32); c[c==0]=1
    return torch.tensor(c.sum()/(nc*c),dtype=torch.float32).to(DEV)
def make_edges(trs_coo,ks):
    outs=[]
    for k in ks:
        eis=[];off=0
        for coo in trs_coo: eis.append(edges_k(coo,k)+off); off+=len(coo)
        outs.append(torch.tensor(np.concatenate(eis,1),dtype=torch.long).to(DEV))
    return outs

def run(scales,hid,fusion,fold,seed,base=False):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr,ytr,nc=fold["Etr"],fold["ytr"],fold["nc"]
    ks=[K] if base else scales
    Xt=torch.tensor(Xtr).to(DEV); yt=torch.tensor(ytr).to(DEV); cw=cls_w(ytr,nc)
    eit=make_edges(fold["trs_coo"],ks)
    rng=np.random.default_rng(seed); vm=np.zeros(len(ytr),bool)
    vm[rng.permutation(len(ytr))[:int(0.15*len(ytr))]]=True; tm=torch.tensor(~vm).to(DEV)
    if base:
        m=MultiScale(Xtr.shape[1],nc,1,128,"concat").to(DEV)
    else:
        m=MultiScale(Xtr.shape[1],nc,len(ks),hid,fusion).to(DEV)
    opt=torch.optim.Adam(m.parameters(),lr=0.01,weight_decay=5e-4)
    best=-1;bs=None;bad=0
    for ep in range(200):
        m.train(); opt.zero_grad()
        out=m(Xt,eit); F.cross_entropy(out[tm],yt[tm],weight=cw).backward(); opt.step()
        m.eval()
        with torch.no_grad(): vp=m(Xt,eit).argmax(1).cpu().numpy()[vm]
        v=BA(ytr[vm],vp)
        if v>best: best=v; bs={k:vv.cpu().clone() for k,vv in m.state_dict().items()};bad=0
        else:
            bad+=1
            if bad>=30: break
    m.load_state_dict(bs); m.eval()
    ys=[];ps=[];purs=[]
    for b in fold["te"]:
        Ee=make_edges([b["coo"]],ks)
        with torch.no_grad(): p=m(torch.tensor(b["X"]).to(DEV),Ee).argmax(1).cpu().numpy()
        ys.append(b["y"]);ps.append(p);purs.append(b["pur"])
    return np.concatenate(ys),np.concatenate(ps),np.concatenate(purs)

folds={h:build_fold(h) for h in SUBJECTS}

def eval_cfg(scales,hid,fusion,base=False):
    accs=[];bins={b:[] for b in BLAB}
    for held in SUBJECTS:
        f=folds[held]
        for sd in SEEDS:
            y,p,pur=run(scales,hid,fusion,f,sd,base=base); accs.append(BA(y,p))
            for i in range(len(EDGES)-1):
                mb=(pur>=EDGES[i])&(pur<EDGES[i+1])
                if mb.sum()>=10: bins[BLAB[i]].append(AC(y[mb],p[mb]))
    a=np.array(accs)
    return a.mean(),a.std(),{b:(np.mean(v) if v else np.nan) for b,v in bins.items()}

# 基线
log("="*70); log("多尺度网格搜索"); log("="*70)
bm,bs_,bbin=eval_cfg(None,None,None,base=True)
log(f"基线 单尺度k=15: bAcc={bm:.3f}±{bs_:.3f}  边界桶<.5={bbin['<.5']:.3f} .5-.7={bbin['.5-.7']:.3f}")

rows=[dict(cfg="baseline_k15",scales="15",hidden=128,fusion="-",bAcc=bm,std=bs_,
           **{f"bin_{b}":bbin[b] for b in BLAB})]
best=(bm,"baseline")
grid=list(itertools.product(SCALE_SETS,HIDDENS,FUSIONS))
log(f"共 {len(grid)} 个配置")
for gi,(scales,hid,fusion) in enumerate(grid,1):
    m_,s_,bins=eval_cfg(scales,hid,fusion)
    tag=f"{'/'.join(map(str,scales))}|h{hid}|{fusion}"
    d=m_-bm; db=bins['<.5']-bbin['<.5']; db2=bins['.5-.7']-bbin['.5-.7']
    flag=""
    if m_>=0.56 and m_-2*s_>SPAGCN: flag+=" ★整体达标"
    if db>=0.03 or db2>=0.03: flag+=" ◆至少一个边界组增量 ≥ 0.03"
    log(f"[{gi:2d}/{len(grid)}] {tag:28s} bAcc={m_:.3f}±{s_:.3f} Δ={d:+.3f} 边界<.5 Δ={db:+.3f}{flag}")
    rows.append(dict(cfg=tag,scales='/'.join(map(str,scales)),hidden=hid,fusion=fusion,
                     bAcc=m_,std=s_,**{f"bin_{b}":bins[b] for b in BLAB}))
    if m_>best[0]: best=(m_,tag)

df=pd.DataFrame(rows); df.to_csv(os.path.join(OUT,"74_multiscale_grid.csv"),index=False)
print("\n"+"="*78); print("TOP 8 (按 bAcc)"); print("="*78)
top=df[df.cfg!="baseline_k15"].sort_values("bAcc",ascending=False).head(8)
for _,r in top.iterrows():
    print(f"  {r.cfg:30s} bAcc={r.bAcc:.3f}±{r['std']:.3f}  <.5={r['bin_<.5']:.3f} .5-.7={r['bin_.5-.7']:.3f}")

bestbA=df[df.cfg!="baseline_k15"].bAcc.max()
bestrow=df.loc[df[df.cfg!="baseline_k15"].bAcc.idxmax()]
bbound=max(bestrow['bin_<.5']-bbin['<.5'], bestrow['bin_.5-.7']-bbin['.5-.7'])
print("\n"+"="*78); print("探索性阈值比较"); print("="*78)
print(f"基线: bAcc={bm:.3f}, 边界桶 <.5={bbin['<.5']:.3f} / .5-.7={bbin['.5-.7']:.3f}")
print(f"最佳: bAcc={bestbA:.3f} (Δ={bestbA-bm:+.3f}), 边界桶最大提升={bbound:+.3f}")
print(f"SpaGCN 参照={SPAGCN}")
cond_overall = bestbA>=0.56
cond_boundary= bbound>=0.03
if cond_overall and cond_boundary:
    print(">>> Exploratory thresholds met for both overall bAcc and boundary gain.")
elif cond_overall and not cond_boundary:
    print(">>> Overall bAcc reached 0.56. Boundary gain was below 0.03.")
else:
    print(">>> Overall bAcc was below 0.56. See the boundary gain above.")
print(f"\n[已存] 74_multiscale_grid.csv  ({len(grid)}配置)")
