import os, time, warnings, csv
import numpy as np, pandas as pd, scipy.sparse as sp
warnings.filterwarnings("ignore")
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)
DLPFC="/mnt/e/spatial_diff/dataset/DLPFC"; OUT="/mnt/e/whole_body/outputs"; FEAT=os.path.join(OUT,"dlpfc_uni")
SUBJECTS={"subj1":["151507","151508","151509","151510"],
          "subj2":["151669","151670","151671","151672"],
          "subj3":["151673","151674","151675","151676"]}
ALL=[s for v in SUBJECTS.values() for s in v]; SEED=42; SEEDS=[0,1,2]
import torch, torch.nn as nn, torch.nn.functional as F, scanpy as sc, anndata as adlib
from torch_geometric.nn import SAGEConv
DEV="cuda" if torch.cuda.is_available() else "cpu"; log("device",DEV)

# ---------- 载入 ----------
DATA={}
for s in ALL:
    fc=os.path.join(FEAT,f"{s}_uni.npy"); mc=os.path.join(FEAT,f"{s}_meta.csv")
    if not (os.path.exists(fc) and os.path.exists(mc)): continue
    df=pd.read_csv(mc); U=np.load(fc)
    ad=sc.read_10x_h5(os.path.join(DLPFC,s,"filtered_feature_bc_matrix.h5")); ad.var_names_make_unique()
    ad.obs_names=[b.split("-")[0] for b in ad.obs_names]
    sc.pp.normalize_total(ad,target_sum=1e4); sc.pp.log1p(ad)
    bc=[b.split("-")[0] for b in df["barcode"]]; sset=set(ad.obs_names)
    mask=np.array([b in sset for b in bc]); ad=ad[[b for b in bc if b in sset]]
    coo=df[["pxl_row","pxl_col"]].values.astype(float)[mask]
    ad.obsm["spatial"]=coo  # GraphST 需要
    DATA[s]=dict(uni=U[mask],ad=ad,y=df["layer_guess_reordered"].values[mask],coo=coo)
have=[s for s in ALL if s in DATA]
common=set(DATA[have[0]]["ad"].var_names)
for s in have[1:]: common&=set(DATA[s]["ad"].var_names)
common=sorted(common)
for s in have: DATA[s]["expr"]=DATA[s]["ad"][:,common].X.tocsr().astype(np.float32)
log("载入",len(have),"样本")

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import balanced_accuracy_score as BA, accuracy_score as AC
from scipy.optimize import linear_sum_assignment
EDGES=[0,0.5,0.7,0.85,0.95,1.0001]; BLAB=["<.5",".5-.7",".7-.85",".85-.95",">.95"]
def hvg_idx(Xsp,n=2000):
    a=adlib.AnnData(X=Xsp.copy()); sc.pp.highly_variable_genes(a,n_top_genes=n,flavor="seurat")
    return np.where(a.var["highly_variable"].values)[0]
def fitp(X,d=100):
    s_=StandardScaler().fit(X); a=s_.transform(X)
    pc=PCA(min(d,a.shape[1]),random_state=SEED).fit(a) if a.shape[1]>d else None
    return s_,pc
def appp(p,X):
    s_,pc=p; a=s_.transform(X); return (pc.transform(a) if pc is not None else a).astype(np.float32)
def purity(coo,Y,k=15):
    nn=NearestNeighbors(n_neighbors=min(k+1,len(coo))).fit(coo); _,ni=nn.kneighbors(coo); return (Y[ni[:,1:]]==Y[:,None]).mean(1)
def knn_edges(xy,k=15):
    nnk=NearestNeighbors(n_neighbors=min(k+1,len(xy))).fit(xy); _,idx=nnk.kneighbors(xy)
    src=np.repeat(np.arange(len(xy)),idx.shape[1]-1); dst=idx[:,1:].reshape(-1)
    return np.vstack([np.concatenate([src,dst]),np.concatenate([dst,src])])

class SAGE(nn.Module):
    def __init__(self,ind,nc,hid=128):
        super().__init__(); self.dp=nn.Dropout(0.3)
        self.a=SAGEConv(ind,hid); self.b=SAGEConv(hid,hid); self.o=nn.Linear(hid,nc)
    def forward(self,x,ei):
        h=F.relu(self.a(x,ei)); h=self.dp(h); h=F.relu(self.b(h,ei)); return self.o(h)

def build_fold(held):
    tes=[s for s in SUBJECTS[held] if s in DATA]
    trs=[s for s in have if s not in tes]
    Xtr_sp=sp.vstack([DATA[s]["expr"] for s in trs]).tocsr(); hv=hvg_idx(Xtr_sp)
    Etr=Xtr_sp[:,hv].toarray(); Utr=np.vstack([DATA[s]["uni"] for s in trs])
    ytr_raw=np.concatenate([DATA[s]["y"] for s in trs]); le=LabelEncoder().fit(ytr_raw); ytr=le.transform(ytr_raw)
    pe=fitp(Etr); pu=fitp(Utr); Etr_p=appp(pe,Etr); Utr_p=appp(pu,Utr)
    te=[]
    for s in tes:
        ke=np.isin(DATA[s]["y"],le.classes_)
        Ete=appp(pe,DATA[s]["expr"][:,hv].toarray()[ke]); Ute=appp(pu,DATA[s]["uni"][ke])
        yte=le.transform(DATA[s]["y"][ke]); coo=DATA[s]["coo"][ke]
        te.append(dict(Ete=Ete,Ute=Ute,yte=yte,coo=coo,pur=purity(coo,yte)))
    return dict(Etr=Etr_p,Utr=Utr_p,ytr=ytr,te=te,
                trs_coo=[DATA[s]["coo"] for s in trs],nc=len(le.classes_))

def train_sage(Xtr,trs_coo,ytr,nc,Xte,coo_te,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    eis=[];off=0
    for coo in trs_coo: eis.append(knn_edges(coo)+off); off+=len(coo)
    eit=torch.tensor(np.concatenate(eis,1),dtype=torch.long).to(DEV)
    Xt=torch.tensor(Xtr.astype(np.float32)).to(DEV); yt=torch.tensor(ytr).to(DEV)
    rng=np.random.default_rng(seed); vm=np.zeros(len(ytr),bool); vm[rng.permutation(len(ytr))[:int(0.15*len(ytr))]]=True
    tm_t=torch.tensor(~vm).to(DEV)
    cnt=np.bincount(ytr,minlength=nc).astype(np.float32); cnt[cnt==0]=1
    cw=torch.tensor(cnt.sum()/(nc*cnt),dtype=torch.float32).to(DEV)
    m=SAGE(Xtr.shape[1],nc).to(DEV); opt=torch.optim.Adam(m.parameters(),lr=0.01,weight_decay=5e-4)
    best=-1;bs=None;bad=0
    for ep in range(200):
        m.train(); opt.zero_grad(); F.cross_entropy(m(Xt,eit)[tm_t],yt[tm_t],weight=cw).backward(); opt.step()
        m.eval()
        with torch.no_grad(): vp=m(Xt,eit).argmax(1).cpu().numpy()[vm]
        v=BA(ytr[vm],vp)
        if v>best: best=v;bs={k:vv.cpu().clone() for k,vv in m.state_dict().items()};bad=0
        else: bad+=1
        if bad>=30: break
    m.load_state_dict(bs); m.eval()
    eie=torch.tensor(knn_edges(coo_te),dtype=torch.long).to(DEV)
    with torch.no_grad(): p=m(torch.tensor(Xte.astype(np.float32)).to(DEV),eie).argmax(1).cpu().numpy()
    return p

# ============ 配对逐桶对比: expr-SAGE vs mm-SAGE ============
log("="*64); log("expr-SAGE vs mm-SAGE 逐纯度桶配对 (leave-one-INDIVIDUAL-out)"); log("="*64)
bin_expr={b:[] for b in BLAB}; bin_mm={b:[] for b in BLAB}; bin_diff={b:[] for b in BLAB}
overall_e=[]; overall_m=[]
for held in SUBJECTS:
    fold=build_fold(held)
    Xe_tr=fold["Etr"]; Xm_tr=np.hstack([fold["Etr"],fold["Utr"]])
    for sd in SEEDS:
        pes=[];pms=[];ys=[];purs=[]
        for b in fold["te"]:                       # 测试个体的每个切片各自用自身空间图
            Xe_te=b["Ete"]; Xm_te=np.hstack([b["Ete"],b["Ute"]])
            pes.append(train_sage(Xe_tr,fold["trs_coo"],fold["ytr"],fold["nc"],Xe_te,b["coo"],sd))
            pms.append(train_sage(Xm_tr,fold["trs_coo"],fold["ytr"],fold["nc"],Xm_te,b["coo"],sd))
            ys.append(b["yte"]); purs.append(b["pur"])
        pe=np.concatenate(pes); pm=np.concatenate(pms); y=np.concatenate(ys); pur=np.concatenate(purs)
        overall_e.append(BA(y,pe)); overall_m.append(BA(y,pm))
        for i in range(len(EDGES)-1):
            mb=(pur>=EDGES[i])&(pur<EDGES[i+1])
            if mb.sum()>=10:
                ae=AC(y[mb],pe[mb]); am=AC(y[mb],pm[mb])
                bin_expr[BLAB[i]].append(ae); bin_mm[BLAB[i]].append(am); bin_diff[BLAB[i]].append(am-ae)
    log(f"  留{held} 完成")

print("\n"+"="*76); print("逐纯度桶: expr-SAGE vs mm-SAGE 绝对准确率 (配对, 3seed×3fold)"); print("="*76)
print(f"{'纯度桶':12s}{'expr-SAGE':>14s}{'mm-SAGE':>14s}{'差值(mm-expr)':>18s}{'n配对':>8s}")
for b in BLAB:
    if not bin_diff[b]: continue
    e=np.array(bin_expr[b]); m=np.array(bin_mm[b]); d=np.array(bin_diff[b])
    star="  ★形态学有益" if d.mean()>0.005 else ("  ✗形态学有害" if d.mean()<-0.005 else "  ≈持平")
    print(f"{b:12s}{f'{e.mean():.3f}':>14s}{f'{m.mean():.3f}':>14s}{f'{d.mean():+.3f}±{d.std():.3f}':>18s}{len(d):>8d}{star}")
oe=np.array(overall_e); om=np.array(overall_m)
print("-"*76)
print(f"{'整体bAcc':12s}{f'{oe.mean():.3f}':>14s}{f'{om.mean():.3f}':>14s}{f'{(om-oe).mean():+.3f}':>18s}")
print("\n>>> 关键判读: 看最难桶(<.5, .5-.7)的差值——")
print("    若为正 → 形态学在最难边界仍有价值, 论点改为'形态学在最难边界处提供增量'")
print("    若≈0或负 → 形态学价值被空间图吸收, 后半篇需诚实重新定位")

# ============ GraphST 修复版 ============
log("\n"+"="*64); log("GraphST 无监督对照(已补obsm spatial)"); log("="*64)
gba=[]; gbnd=[]
try:
    from GraphST import GraphST
    for s in have:
        try:
            ad=DATA[s]["ad"].copy()  # 已含 obsm['spatial']
            model=GraphST.GraphST(ad,device=DEV); ado=model.train()
            emb=ado.obsm["emb"]; y=LabelEncoder().fit_transform(DATA[s]["y"]); ncl=len(np.unique(y))
            km=KMeans(n_clusters=ncl,random_state=0,n_init=10).fit_predict(emb)
            K=max(y.max(),km.max())+1; M=np.zeros((K,K))
            for a_,b_ in zip(km,y): M[a_,b_]+=1
            ri,ci=linear_sum_assignment(-M); mp={ri[i]:ci[i] for i in range(len(ri))}
            yp=np.array([mp.get(v,v) for v in km]); pur=purity(DATA[s]["coo"],y); hard=pur<0.7
            gba.append(BA(y,yp)); gbnd.append(AC(y[hard],yp[hard]))
            log(f"  {s}: GraphST bAcc={BA(y,yp):.3f} 边界acc={AC(y[hard],yp[hard]):.3f}")
        except Exception as e:
            log(f"  {s} 失败:",repr(e)[:80])
    if gba: log(f"  GraphST 汇总: bAcc={np.mean(gba):.3f}±{np.std(gba):.3f} 边界acc={np.mean(gbnd):.3f}")
except Exception as e:
    log("  GraphST不可用:",repr(e)[:100])

with open(os.path.join(OUT,"44_morph_diagnosis.csv"),"w",newline="") as f:
    w=csv.writer(f); w.writerow(["bin","expr_sage","mm_sage","diff"])
    for b in BLAB:
        if bin_diff[b]: w.writerow([b,f"{np.mean(bin_expr[b]):.4f}",f"{np.mean(bin_mm[b]):.4f}",f"{np.mean(bin_diff[b]):.4f}"])
print("\n[完成] 44_morph_diagnosis.csv")
