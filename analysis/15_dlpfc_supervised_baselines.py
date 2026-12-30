import os, time, warnings, csv
import numpy as np, pandas as pd, scipy.sparse as sp
warnings.filterwarnings("ignore")
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)
DLPFC="/mnt/e/spatial_diff/dataset/DLPFC"; OUT="/mnt/e/whole_body/outputs"; FEAT=os.path.join(OUT,"dlpfc_uni")
SUBJECTS={"subj1":["151507","151508","151509","151510"],
          "subj2":["151669","151670","151671","151672"],
          "subj3":["151673","151674","151675","151676"]}
ALL=[s for v in SUBJECTS.values() for s in v]; SEED=42; SEEDS=[0,1,2]; PATCH=128
import torch, torch.nn as nn, torch.nn.functional as F, scanpy as sc, anndata as adlib
from torch_geometric.nn import SAGEConv, GCNConv
DEV="cuda" if torch.cuda.is_available() else "cpu"; half=PATCH//2; log("device",DEV)

# ---------- RGB 直方图特征 (经典形态学baseline, 对比UNI) ----------
def load_rgb(sample):
    rc=os.path.join(FEAT,f"{sample}_rgbhist.npy")
    if os.path.exists(rc): return np.load(rc)
    import tifffile, cv2
    meta=pd.read_csv(os.path.join(FEAT,f"{sample}_meta.csv"))
    img=tifffile.imread(os.path.join(DLPFC,sample,"spatial","full_image.tif")); H,W=img.shape[:2]
    coo=meta[["pxl_row","pxl_col"]].values.astype(int); feats=[]
    for r,c in coo:
        r,c=int(r),int(c)
        r0,r1=max(0,r-half),min(H,r+half); c0,c1=max(0,c-half),min(W,c+half)
        p=img[r0:r1,c0:c1,:3]
        h=np.concatenate([np.histogram(p[:,:,k],bins=8,range=(0,256),density=False)[0] for k in range(3)]).astype(np.float32)
        h=h/(h.sum()+1e-8); feats.append(h)
    R=np.stack(feats).astype(np.float32); np.save(rc,R); del img
    log(f"  [{sample}] RGB直方图 {R.shape} 已缓存"); return R

# ---------- 载入(复用缓存UNI/expr + 新增RGB) ----------
log("="*64); log("阶段1: 载入 UNI/expr/RGB"); log("="*64)
DATA={}
for s in ALL:
    fc=os.path.join(FEAT,f"{s}_uni.npy"); mc=os.path.join(FEAT,f"{s}_meta.csv")
    if not (os.path.exists(fc) and os.path.exists(mc)): log("缺",s); continue
    df=pd.read_csv(mc); U=np.load(fc); R=load_rgb(s)
    ad=sc.read_10x_h5(os.path.join(DLPFC,s,"filtered_feature_bc_matrix.h5")); ad.var_names_make_unique()
    ad.obs_names=[b.split("-")[0] for b in ad.obs_names]
    sc.pp.normalize_total(ad,target_sum=1e4); sc.pp.log1p(ad)
    bc=[b.split("-")[0] for b in df["barcode"]]; sset=set(ad.obs_names)
    mask=np.array([b in sset for b in bc]); ad=ad[[b for b in bc if b in sset]]
    DATA[s]=dict(uni=U[mask],rgb=R[mask],ad=ad,y=df["layer_guess_reordered"].values[mask],
                 coo=df[["pxl_row","pxl_col"]].values.astype(float)[mask])
    log(f"  {s}: n={int(mask.sum())} uni={U[mask].shape} rgb={R[mask].shape}")
have=[s for s in ALL if s in DATA]
common=set(DATA[have[0]]["ad"].var_names)
for s in have[1:]: common&=set(DATA[s]["ad"].var_names)
common=sorted(common)
for s in have: DATA[s]["expr"]=DATA[s]["ad"][:,common].X.tocsr().astype(np.float32)
log("共同基因",len(common),"样本",len(have))

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import balanced_accuracy_score as BA, accuracy_score as AC
from scipy.optimize import linear_sum_assignment
EDGES=[0,0.5,0.7,0.85,0.95,1.0001]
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

# ---------- 监督模型: SAGE / GCN / MLP ----------
class Net(nn.Module):
    def __init__(self,kind,ind,nc,hid=128):
        super().__init__(); self.kind=kind; self.dp=nn.Dropout(0.3)
        if kind=="mlp": self.a=nn.Linear(ind,hid); self.b=nn.Linear(hid,hid)
        elif kind=="gcn": self.a=GCNConv(ind,hid); self.b=GCNConv(hid,hid)
        else: self.a=SAGEConv(ind,hid); self.b=SAGEConv(hid,hid)
        self.o=nn.Linear(hid,nc)
    def forward(self,x,ei):
        if self.kind=="mlp": h=F.relu(self.a(x)); h=self.dp(h); h=F.relu(self.b(h))
        else: h=F.relu(self.a(x,ei)); h=self.dp(h); h=F.relu(self.b(h,ei))
        return self.o(h)

# 每个方法定义: (特征构造函数, 模型类型)
def feat_expr(fold,which):  return fold["E"][which]
def build_fold(held):
    tes=[s for s in SUBJECTS[held] if s in DATA]
    trs=[s for s in have if s not in tes]
    Xtr_sp=sp.vstack([DATA[s]["expr"] for s in trs]).tocsr(); hv=hvg_idx(Xtr_sp)
    Etr=Xtr_sp[:,hv].toarray(); Utr=np.vstack([DATA[s]["uni"] for s in trs]); Rtr=np.vstack([DATA[s]["rgb"] for s in trs])
    ytr_raw=np.concatenate([DATA[s]["y"] for s in trs]); le=LabelEncoder().fit(ytr_raw); ytr=le.transform(ytr_raw)
    pe=fitp(Etr); pu=fitp(Utr); pr=fitp(Rtr,d=24)
    Etr_p=appp(pe,Etr); Utr_p=appp(pu,Utr); Rtr_p=appp(pr,Rtr)
    te=[]
    for s in tes:
        ke=np.isin(DATA[s]["y"],le.classes_)
        E=appp(pe,DATA[s]["expr"][:,hv].toarray()[ke]); U=appp(pu,DATA[s]["uni"][ke]); R=appp(pr,DATA[s]["rgb"][ke])
        y=le.transform(DATA[s]["y"][ke]); coo=DATA[s]["coo"][ke]
        te.append(dict(E=E,U=U,R=R,y=y,coo=coo,pur=purity(coo,y)))
    return dict(Etr=Etr_p,Utr=Utr_p,Rtr=Rtr_p,ytr=ytr,trs_coo=[DATA[s]["coo"] for s in trs],te=te,nc=len(le.classes_))

def train_eval(method,fold,seed):
    # 选特征 + 模型类型
    if method=="expr-SAGE": Xtr=fold["Etr"]; kind="sage"; getX=lambda b:b["E"]
    elif method=="rgb-SAGE": Xtr=fold["Rtr"]; kind="sage"; getX=lambda b:b["R"]
    elif method=="concat-GCN": Xtr=np.hstack([fold["Etr"],fold["Utr"]]); kind="gcn"; getX=lambda b:np.hstack([b["E"],b["U"]])
    elif method=="mm-mlp": Xtr=np.hstack([fold["Etr"],fold["Utr"]]); kind="mlp"; getX=lambda b:np.hstack([b["E"],b["U"]])
    elif method=="mm-SAGE": Xtr=np.hstack([fold["Etr"],fold["Utr"]]); kind="sage"; getX=lambda b:np.hstack([b["E"],b["U"]])
    Xtr=Xtr.astype(np.float32); ytr=fold["ytr"]; nc=fold["nc"]
    torch.manual_seed(seed); np.random.seed(seed)
    eit=None
    if kind in("sage","gcn"):
        eis=[];off=0
        for coo in fold["trs_coo"]:
            e=knn_edges(coo)+off; eis.append(e); off+=len(coo)
        eit=torch.tensor(np.concatenate(eis,1),dtype=torch.long).to(DEV)
    Xt=torch.tensor(Xtr).to(DEV); yt=torch.tensor(ytr).to(DEV)
    rng=np.random.default_rng(seed); vm=np.zeros(len(ytr),bool); vm[rng.permutation(len(ytr))[:int(0.15*len(ytr))]]=True
    tm_t=torch.tensor(~vm).to(DEV)
    cnt=np.bincount(ytr,minlength=nc).astype(np.float32); cnt[cnt==0]=1
    cw=torch.tensor(cnt.sum()/(nc*cnt),dtype=torch.float32).to(DEV)
    m=Net(kind,Xtr.shape[1],nc).to(DEV); opt=torch.optim.Adam(m.parameters(),lr=0.01,weight_decay=5e-4)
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
    ys=[];ps=[];purs=[]
    for b in fold["te"]:                         # 测试个体的每个切片各自用自己的空间图
        Xe=getX(b).astype(np.float32)
        eie=torch.tensor(knn_edges(b["coo"]),dtype=torch.long).to(DEV) if kind in("sage","gcn") else None
        with torch.no_grad(): p=m(torch.tensor(Xe).to(DEV),eie).argmax(1).cpu().numpy()
        ys.append(b["y"]); ps.append(p); purs.append(b["pur"])
    return np.concatenate(ys),np.concatenate(ps),np.concatenate(purs)

# ============ 阶段2: 监督方法跨个体留一 ============
log("\n"+"="*64); log("阶段2: 监督方法 leave-one-INDIVIDUAL-out (3 seeds)"); log("="*64)
METHODS=["expr-SAGE","rgb-SAGE","concat-GCN","mm-mlp","mm-SAGE"]
res={m:{"ba":[],"binc":[]} for m in METHODS}
folds={h:build_fold(h) for h in SUBJECTS}
# expr-only logistic 基线(每个体fold, 算边界增量参照)
base={}
for h in SUBJECTS:
    fold=folds[h]; clf=LogisticRegression(max_iter=3000).fit(fold["Etr"],fold["ytr"])
    yb=np.concatenate([b["y"] for b in fold["te"]])
    pb=np.concatenate([clf.predict(b["E"]) for b in fold["te"]])
    purb=np.concatenate([b["pur"] for b in fold["te"]])
    base[h]=(pb,yb,purb)
for method in METHODS:
    for h in SUBJECTS:
        fold=folds[h]; pb,yb,purb=base[h]; hard=purb<0.7
        bas=[];incs=[]
        for sd in SEEDS:
            y,p,pur=train_eval(method,fold,sd); bas.append(BA(y,p))
            incs.append(AC(y[hard],p[hard])-AC(yb[hard],pb[hard]))
        res[method]["ba"].append(np.mean(bas)); res[method]["binc"].append(np.mean(incs))
    bm=np.array(res[method]["ba"]); im=np.array(res[method]["binc"])
    log(f"  {method:12s} bAcc={bm.mean():.3f}±{bm.std():.3f} 边界增量={im.mean():+.3f}±{im.std():.3f}")

# ============ 阶段3: GraphST 无监督对照 (per-sample + 匈牙利) ============
log("\n"+"="*64); log("阶段3: GraphST 无监督 (per-sample聚类+匈牙利对齐)"); log("="*64)
graphst_ba=[]; graphst_bnd=[]
try:
    from GraphST import GraphST
    for s in have:
        ad=DATA[s]["ad"].copy()
        try:
            model=GraphST.GraphST(ad,device=DEV); ado=model.train()
            emb=ado.obsm["emb"]
            y=LabelEncoder().fit_transform(DATA[s]["y"]); ncl=len(np.unique(y))
            km=KMeans(n_clusters=ncl,random_state=0,n_init=10).fit_predict(emb)
            K=max(y.max(),km.max())+1; M=np.zeros((K,K))
            for a_,b_ in zip(km,y): M[a_,b_]+=1
            ri,ci=linear_sum_assignment(-M); mp={ri[i]:ci[i] for i in range(len(ri))}
            yp=np.array([mp.get(v,v) for v in km])
            pur=purity(DATA[s]["coo"],y); hard=pur<0.7
            graphst_ba.append(BA(y,yp)); graphst_bnd.append(AC(y[hard],yp[hard]))
            log(f"  {s}: GraphST bAcc={BA(y,yp):.3f} 边界acc={AC(y[hard],yp[hard]):.3f}")
        except Exception as e:
            log(f"  {s} GraphST失败:",repr(e)[:80])
except Exception as e:
    log("  GraphST 不可用:",repr(e)[:100])

# ============ 汇总 ============
print("\n"+"="*74); print("基线对比 (DLPFC 跨个体留一): 监督类 + 无监督类"); print("="*74)
print("【监督类: 跨个体训练-测试, balanced_acc + 边界增量(vs expr)】")
print(f"{'method':14s}{'balanced_acc':>16s}{'边界增量':>16s}   说明")
notes={"expr-SAGE":"★本文方法(表达+空间图)","rgb-SAGE":"RGB直方图形态(vs UNI)",
       "concat-GCN":"表达+UNI喂GCN(vs SAGE)","mm-mlp":"表达+UNI无图","mm-SAGE":"表达+UNI+空间图","expr-SAGE":"★本文方法(表达+空间图)"}
for m in METHODS:
    ba=np.array(res[m]["ba"]); im=np.array(res[m]["binc"])
    print(f"{m:14s}{f'{ba.mean():.3f}±{ba.std():.3f}':>16s}{f'{im.mean():+.3f}±{im.std():.3f}':>16s}   {notes[m]}")
print("\n【无监督类: per-sample聚类+匈牙利对齐(给最有利评估)】")
if graphst_ba:
    print(f"{'GraphST':14s}{f'{np.mean(graphst_ba):.3f}±{np.std(graphst_ba):.3f}':>16s}{'  (边界acc='+f'{np.mean(graphst_bnd):.3f})':>16s}   无监督SOTA")
print("  (SpaGCN无H&E/带H&E 见脚本43, 在 spagcn_env 跑后合并)")

with open(os.path.join(OUT,"42_baseline_supervised.csv"),"w",newline="") as f:
    w=csv.writer(f); w.writerow(["method","class","bAcc_mean","bAcc_std","bnd_inc_mean","bnd_inc_std"])
    for m in METHODS:
        ba=np.array(res[m]["ba"]); im=np.array(res[m]["binc"])
        w.writerow([m,"supervised",f"{ba.mean():.4f}",f"{ba.std():.4f}",f"{im.mean():.4f}",f"{im.std():.4f}"])
    if graphst_ba:
        w.writerow(["GraphST","unsupervised",f"{np.mean(graphst_ba):.4f}",f"{np.std(graphst_ba):.4f}","",""])
print("\n[完成] 42_baseline_supervised.csv;  接着在 spagcn_env 跑脚本43(SpaGCN)")
