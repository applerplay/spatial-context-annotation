"""
73. 方法2 & 方法3, 对照基线 expr-SAGE (leave-one-individual-out, train-only 预处理)

方法2 多尺度聚合 (multi-scale SAGE):
    动机: 最优邻域大小随局部一致性变化 -> 不固定 k=15, 而是并联 k in {5,15,30}
          三个尺度的 SAGE 分支, 拼接后分类. 让模型自行选择每处该用多大邻域.

方法3 预测同配性门控 (predicted-homophily gating):
    动机: 机制=在同配标签场上平滑. 训练一个辅助头从特征预测每个spot的局部同配性
          h_i (=邻居同类比例, 训练集可算), 再用 sigmoid(h_i) 调节邻域分支 vs 自身分支:
              out = g_i * neighbor_branch + (1-g_i) * self_branch,  g_i = 预测的同配性
          高同配->多用邻域聚合; 低同配(边界)->多用自身特征.
    ★ 防泄漏: 同配性标签只在训练spot上用训练标签构造; 测试端由辅助头预测, 不用测试标签.

基线 = 单尺度 k=15 标准 SAGE, 应复现 ~0.53.
输出: 73_methods23.csv
"""
import os, time, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
warnings.filterwarnings("ignore")
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)

DLPFC="/mnt/e/spatial_diff/dataset/DLPFC"; OUT="/mnt/e/whole_body/outputs"
FEAT=os.path.join(OUT,"dlpfc_uni")
SUBJECTS={"subj1":["151507","151508","151509","151510"],
          "subj2":["151669","151670","151671","151672"],
          "subj3":["151673","151674","151675","151676"]}
ALL=[s for v in SUBJECTS.values() for s in v]; SEED=42; SEEDS=[0,1,2]
K=15; KSCALES=[5,15,30]
EDGES=[0,0.5,0.7,0.85,0.95,1.0001]; BLAB=["<.5",".5-.7",".7-.85",".85-.95",">.95"]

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
def homophily_local(coo,Y,k=K):
    nn=NearestNeighbors(n_neighbors=min(k+1,len(coo))).fit(coo); _,ni=nn.kneighbors(coo)
    return (Y[ni[:,1:]]==Y[:,None]).mean(1).astype(np.float32)

# ---------- 模型 ----------
class BaseSAGE(nn.Module):
    def __init__(self,ind,nc,hid=128):
        super().__init__(); self.dp=nn.Dropout(0.3)
        self.a=SAGEConv(ind,hid); self.b=SAGEConv(hid,hid); self.o=nn.Linear(hid,nc)
    def forward(self,x,ei,*_):
        h=F.relu(self.a(x,ei)); h=self.dp(h); h=F.relu(self.b(h,ei)); return self.o(h)

class MultiScaleSAGE(nn.Module):
    """方法2: 三尺度 SAGE 分支 (共享输入), 拼接 -> 分类"""
    def __init__(self,ind,nc,ns=3,hid=64):
        super().__init__(); self.dp=nn.Dropout(0.3); self.ns=ns
        self.b1=nn.ModuleList([SAGEConv(ind,hid) for _ in range(ns)])
        self.b2=nn.ModuleList([SAGEConv(hid,hid) for _ in range(ns)])
        self.o=nn.Linear(hid*ns,nc)
    def forward(self,x,eis,*_):
        hs=[]
        for i in range(self.ns):
            h=F.relu(self.b1[i](x,eis[i])); h=self.dp(h); h=F.relu(self.b2[i](h,eis[i])); hs.append(h)
        return self.o(torch.cat(hs,1))

class HomoGate(nn.Module):
    """方法3: 邻域分支 + 自身分支, 用预测的局部同配性门控"""
    def __init__(self,ind,nc,hid=128):
        super().__init__(); self.dp=nn.Dropout(0.3)
        self.nb1=SAGEConv(ind,hid); self.nb2=SAGEConv(hid,hid)          # neighbor branch
        self.sb=nn.Sequential(nn.Linear(ind,hid),nn.ReLU(),nn.Dropout(0.3),nn.Linear(hid,hid))  # self branch
        self.gate=nn.Sequential(nn.Linear(ind,hid),nn.ReLU(),nn.Linear(hid,1))  # 预测同配性
        self.o=nn.Linear(hid,nc)
    def forward(self,x,ei,*_):
        nb=F.relu(self.nb1(x,ei)); nb=self.dp(nb); nb=F.relu(self.nb2(nb,ei))
        sb=self.sb(x)
        g=torch.sigmoid(self.gate(x))              # g in [0,1], 预测的局部同配性
        h=g*nb+(1-g)*sb
        return self.o(h), g.squeeze(-1)

# ---------- 折 ----------
def build_fold(held):
    tes=[s for s in SUBJECTS[held] if s in DATA]
    trs=[s for s in have if s not in tes]
    Xtr_sp=sp.vstack([DATA[s]["expr"] for s in trs]).tocsr(); hv=hvg_idx(Xtr_sp)
    Etr=Xtr_sp[:,hv].toarray()
    ytr_raw=np.concatenate([DATA[s]["y"] for s in trs])
    le=LabelEncoder().fit(ytr_raw); ytr=le.transform(ytr_raw); nc=len(le.classes_)
    scaler=StandardScaler().fit(Etr); pca=PCA(100,random_state=SEED).fit(scaler.transform(Etr))
    P=lambda X: pca.transform(scaler.transform(X)).astype(np.float32)
    # 训练同配性(按切片, 训练标签)
    homo_tr=[]
    for s in trs:
        y_s=le.transform(DATA[s]["y"]); homo_tr.append(homophily_local(DATA[s]["coo"],y_s))
    homo_tr=np.concatenate(homo_tr)
    te=[]
    for s in tes:
        ke=np.isin(DATA[s]["y"],le.classes_)
        te.append(dict(X=P(DATA[s]["expr"][:,hv].toarray()[ke]),coo=DATA[s]["coo"][ke],
                       y=le.transform(DATA[s]["y"][ke]),
                       pur=homophily_local(DATA[s]["coo"][ke],le.transform(DATA[s]["y"][ke]))))
    return dict(Etr=P(Etr),ytr=ytr,nc=nc,homo_tr=homo_tr,
                trs_coo=[DATA[s]["coo"] for s in trs],te=te)

def cls_weight(ytr,nc):
    cnt=np.bincount(ytr,minlength=nc).astype(np.float32); cnt[cnt==0]=1
    return torch.tensor(cnt.sum()/(nc*cnt),dtype=torch.float32).to(DEV)

def make_edges(trs_coo, ks):
    """返回每个尺度的拼接边(块对角)"""
    outs=[]
    for k in ks:
        eis=[]; off=0
        for coo in trs_coo: eis.append(edges_k(coo,k)+off); off+=len(coo)
        outs.append(torch.tensor(np.concatenate(eis,1),dtype=torch.long).to(DEV))
    return outs

def train_eval(method, fold, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr,ytr,nc=fold["Etr"],fold["ytr"],fold["nc"]
    Xt=torch.tensor(Xtr).to(DEV); yt=torch.tensor(ytr).to(DEV)
    cw=cls_weight(ytr,nc)
    rng=np.random.default_rng(seed); vm=np.zeros(len(ytr),bool)
    vm[rng.permutation(len(ytr))[:int(0.15*len(ytr))]]=True; tm=torch.tensor(~vm).to(DEV)

    if method=="base":
        eit=make_edges(fold["trs_coo"],[K]); m=BaseSAGE(Xtr.shape[1],nc).to(DEV)
        fwd=lambda X,E: m(X,E[0])
    elif method=="multiscale":
        eit=make_edges(fold["trs_coo"],KSCALES); m=MultiScaleSAGE(Xtr.shape[1],nc,ns=len(KSCALES)).to(DEV)
        fwd=lambda X,E: m(X,E)
    elif method=="homogate":
        eit=make_edges(fold["trs_coo"],[K]); m=HomoGate(Xtr.shape[1],nc).to(DEV)
        homo_t=torch.tensor(fold["homo_tr"]).to(DEV)
        fwd=None

    opt=torch.optim.Adam(m.parameters(),lr=0.01,weight_decay=5e-4)
    best=-1;bs=None;bad=0
    for ep in range(200):
        m.train(); opt.zero_grad()
        if method=="homogate":
            out,g=m(Xt,eit[0])
            loss=F.cross_entropy(out[tm],yt[tm],weight=cw)
            loss=loss + 0.3*F.mse_loss(g[tm],homo_t[tm])   # 辅助: 门控拟合训练同配性
        else:
            out=fwd(Xt,eit); loss=F.cross_entropy(out[tm],yt[tm],weight=cw)
        loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            if method=="homogate": vp=m(Xt,eit[0])[0].argmax(1).cpu().numpy()[vm]
            else: vp=fwd(Xt,eit).argmax(1).cpu().numpy()[vm]
        v=BA(ytr[vm],vp)
        if v>best: best=v; bs={k:vv.cpu().clone() for k,vv in m.state_dict().items()}; bad=0
        else:
            bad+=1
            if bad>=30: break
    m.load_state_dict(bs); m.eval()
    ys=[];ps=[];purs=[]
    for b in fold["te"]:
        Ee=make_edges([b["coo"]], KSCALES if method=="multiscale" else [K])
        Xte=torch.tensor(b["X"]).to(DEV)
        with torch.no_grad():
            if method=="homogate": p=m(Xte,Ee[0])[0].argmax(1).cpu().numpy()
            elif method=="multiscale": p=m(Xte,Ee).argmax(1).cpu().numpy()
            else: p=m(Xte,Ee[0]).argmax(1).cpu().numpy()
        ys.append(b["y"]); ps.append(p); purs.append(b["pur"])
    return np.concatenate(ys),np.concatenate(ps),np.concatenate(purs)

# ---------- 主循环 ----------
folds={h:build_fold(h) for h in SUBJECTS}
METHODS=[("base","基线 单尺度k=15"),("multiscale","方法2 多尺度k=5/15/30"),("homogate","方法3 同配性门控")]
log("="*70); log("方法2/3 对照基线 — leave-one-individual-out"); log("="*70)
res={}
for mkey,mname in METHODS:
    accs=[]; bin_acc={b:[] for b in BLAB}
    for held in SUBJECTS:
        f=folds[held]
        for sd in SEEDS:
            y,p,pur=train_eval(mkey,f,sd); accs.append(BA(y,p))
            for i in range(len(EDGES)-1):
                mb=(pur>=EDGES[i])&(pur<EDGES[i+1])
                if mb.sum()>=10: bin_acc[BLAB[i]].append(AC(y[mb],p[mb]))
    a=np.array(accs); res[mkey]=(a.mean(),a.std(),{b:(np.mean(v) if v else np.nan) for b,v in bin_acc.items()})
    log(f"  {mname:22s} bAcc={a.mean():.3f} ± {a.std():.3f}")

base=res["base"][0]
print("\n"+"="*78); print("汇总 (基线应 ≈ 0.53)"); print("="*78)
print(f"{'method':22s}{'bAcc':>16}{'Δ base':>10}   "+"".join(f"{b:>9}" for b in BLAB))
for mkey,mname in METHODS:
    m_,s_,bins=res[mkey]
    print(f"{mname:22s}{f'{m_:.3f}±{s_:.3f}':>16}{m_-base:>+10.3f}   "+"".join(f"{bins[b]:>9.3f}" for b in BLAB))
print(f"\n>>> 参照: SpaGCN=0.531, expr-MLP无图=0.374, 方法1(边界加权)最佳=0.532(+0.006)")
for mkey,mname in METHODS:
    if mkey=="base": continue
    d=res[mkey][0]-base
    verdict = "gain at least 0.03" if d>=0.03 else ("positive gain below 0.03" if d>0 else "no positive gain")
    print(f">>> {mname}: Δ={d:+.3f} -> {verdict}")

pd.DataFrame([dict(method=k,bAcc=res[k][0],std=res[k][1],
                   **{f"bin_{b}":res[k][2][b] for b in BLAB}) for k,_ in METHODS]
             ).to_csv(os.path.join(OUT,"73_methods23.csv"),index=False)
print("\n[已存] 73_methods23.csv")
