"""
72. 方法1: 边界加权损失 (boundary-weighted loss)
动机: 发现1 —— 误差高度集中在低纯度(边界)spot. 训练集标签已知, 故可算训练spot的
      neighborhood purity, 在损失里对低纯度spot加权, 迫使模型多关注边界.

      w_i = w_class[y_i] * (1 + ALPHA * (1 - purity_i))

  ALPHA=0 时完全退化为基线 expr-SAGE (sanity check, 应复现 ~0.530)

★ 防泄漏: purity 只在【训练切片】上用【训练标签】计算; 测试端一律不用 purity,
          也不用测试标签做任何加权. 协议与 55b 一致(leave-one-individual-out
          + 每折 train-only 的 HVG/scaler/PCA).

输出: 72_boundary_weighted.csv  (各 ALPHA 的 bAcc, 以及逐纯度桶准确率)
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
ALL=[s for v in SUBJECTS.values() for s in v]; SEED=42; SEEDS=[0,1,2]; K=15
ALPHAS=[0.0, 0.5, 1.0, 2.0, 4.0]          # 0 = 基线; 扫描强度
EDGES=[0,0.5,0.7,0.85,0.95,1.0001]; BLAB=["<.5",".5-.7",".7-.85",".85-.95",">.95"]

import torch, torch.nn as nn, torch.nn.functional as F, scanpy as sc, anndata as adlib
from torch_geometric.nn import SAGEConv
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score as BA, accuracy_score as AC
DEV="cuda" if torch.cuda.is_available() else "cpu"; log("device",DEV)

# ---------------- 载入 ----------------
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
def purity(coo,Y,k=K):
    """邻域标签纯度(不含中心点), 与 Methods 2.4 一致"""
    nn=NearestNeighbors(n_neighbors=min(k+1,len(coo))).fit(coo); _,ni=nn.kneighbors(coo)
    return (Y[ni[:,1:]]==Y[:,None]).mean(1)
def e_real(xy,k=K):
    nn=NearestNeighbors(n_neighbors=min(k+1,len(xy))).fit(xy); _,idx=nn.kneighbors(xy); idx=idx[:,1:]
    n=len(xy); src=np.repeat(np.arange(n),idx.shape[1]); dst=idx.reshape(-1)
    return np.vstack([np.concatenate([src,dst]),np.concatenate([dst,src])])

class SAGE(nn.Module):
    def __init__(self,ind,nc,hid=128):
        super().__init__(); self.dp=nn.Dropout(0.3)
        self.a=SAGEConv(ind,hid); self.b=SAGEConv(hid,hid); self.o=nn.Linear(hid,nc)
    def forward(self,x,ei):
        h=F.relu(self.a(x,ei)); h=self.dp(h); h=F.relu(self.b(h,ei)); return self.o(h)

# ---------------- 按个体构建一折 ----------------
def build_fold(held):
    tes=[s for s in SUBJECTS[held] if s in DATA]
    trs=[s for s in have if s not in tes]
    Xtr_sp=sp.vstack([DATA[s]["expr"] for s in trs]).tocsr(); hv=hvg_idx(Xtr_sp)
    Etr=Xtr_sp[:,hv].toarray()
    ytr_raw=np.concatenate([DATA[s]["y"] for s in trs])
    le=LabelEncoder().fit(ytr_raw); ytr=le.transform(ytr_raw); nc=len(le.classes_)
    scaler=StandardScaler().fit(Etr); pca=PCA(100,random_state=SEED).fit(scaler.transform(Etr))
    P=lambda X: pca.transform(scaler.transform(X)).astype(np.float32)
    Etr_p=P(Etr)

    # ★ 训练集 purity: 按切片、用训练标签计算 (无泄漏)
    pur_tr=[]; off=0
    for s in trs:
        n=DATA[s]["expr"].shape[0]
        y_s=le.transform(DATA[s]["y"])
        pur_tr.append(purity(DATA[s]["coo"], y_s))
        off+=n
    pur_tr=np.concatenate(pur_tr)
    assert len(pur_tr)==len(ytr), "训练purity长度与标签不符"

    # 测试端: 只保留评测所需, 不计算任何加权用的 purity
    te=[]
    for s in tes:
        ke=np.isin(DATA[s]["y"], le.classes_)
        y_te=le.transform(DATA[s]["y"][ke]); coo_te=DATA[s]["coo"][ke]
        te.append(dict(X=P(DATA[s]["expr"][:,hv].toarray()[ke]), coo=coo_te, y=y_te,
                       pur=purity(coo_te,y_te)))   # 仅用于事后分桶报告, 不进入训练
    return dict(Etr=Etr_p, ytr=ytr, pur_tr=pur_tr, nc=nc,
                trs_coo=[DATA[s]["coo"] for s in trs], te=te)

def train_eval(fold, alpha, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr, ytr, nc = fold["Etr"], fold["ytr"], fold["nc"]
    eis=[]; off=0
    for coo in fold["trs_coo"]:
        eis.append(e_real(coo)+off); off+=len(coo)
    eit=torch.tensor(np.concatenate(eis,1),dtype=torch.long).to(DEV)
    Xt=torch.tensor(Xtr).to(DEV); yt=torch.tensor(ytr).to(DEV)
    rng=np.random.default_rng(seed); vm=np.zeros(len(ytr),bool)
    vm[rng.permutation(len(ytr))[:int(0.15*len(ytr))]]=True
    tm_t=torch.tensor(~vm).to(DEV)

    # 类平衡权重(同基线) × 边界权重(新增)
    cnt=np.bincount(ytr,minlength=nc).astype(np.float32); cnt[cnt==0]=1
    cls_w=cnt.sum()/(nc*cnt)
    w_per_spot = cls_w[ytr] * (1.0 + alpha*(1.0 - fold["pur_tr"]))
    w_t=torch.tensor(w_per_spot,dtype=torch.float32).to(DEV)

    m=SAGE(Xtr.shape[1],nc).to(DEV); opt=torch.optim.Adam(m.parameters(),lr=0.01,weight_decay=5e-4)
    best=-1;bs=None;bad=0
    for ep in range(200):
        m.train(); opt.zero_grad()
        out=m(Xt,eit)
        # 逐样本加权交叉熵
        ls=F.cross_entropy(out[tm_t], yt[tm_t], reduction="none")
        (ls*w_t[tm_t]).mean().backward(); opt.step()
        m.eval()
        with torch.no_grad(): vp=m(Xt,eit).argmax(1).cpu().numpy()[vm]
        v=BA(ytr[vm],vp)
        if v>best: best=v; bs={k:vv.cpu().clone() for k,vv in m.state_dict().items()}; bad=0
        else:
            bad+=1
            if bad>=30: break
    m.load_state_dict(bs); m.eval()
    ys=[];ps=[];purs=[]
    for b in fold["te"]:
        eie=torch.tensor(e_real(b["coo"]),dtype=torch.long).to(DEV)
        with torch.no_grad():
            p=m(torch.tensor(b["X"]).to(DEV),eie).argmax(1).cpu().numpy()
        ys.append(b["y"]); ps.append(p); purs.append(b["pur"])
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(purs)

# ---------------- 主循环 ----------------
log("="*70); log("方法1: 边界加权损失 — leave-one-individual-out"); log("="*70)
folds={h:build_fold(h) for h in SUBJECTS}
rows=[]; summary={}
for alpha in ALPHAS:
    accs=[]; bin_acc={b:[] for b in BLAB}
    for held in SUBJECTS:
        f=folds[held]
        for sd in SEEDS:
            y,p,pur=train_eval(f,alpha,sd)
            accs.append(BA(y,p))
            for i in range(len(EDGES)-1):
                mb=(pur>=EDGES[i])&(pur<EDGES[i+1])
                if mb.sum()>=10: bin_acc[BLAB[i]].append(AC(y[mb],p[mb]))
            rows.append(dict(alpha=alpha,held_out=held,seed=sd,bAcc=BA(y,p)))
    a=np.array(accs); summary[alpha]=(a.mean(),a.std(),
                                      {b:(np.mean(v) if v else np.nan) for b,v in bin_acc.items()})
    log(f"  ALPHA={alpha:<4} bAcc={a.mean():.3f} ± {a.std():.3f}")

# ---------------- 汇总 ----------------
base=summary[0.0][0]
print("\n"+"="*70); print("汇总 (基线 ALPHA=0 应 ≈ 0.530)"); print("="*70)
print(f"{'ALPHA':>6}{'bAcc':>16}{'Δ vs base':>12}   " + "".join(f"{b:>9}" for b in BLAB))
for alpha in ALPHAS:
    m_,s_,bins=summary[alpha]
    print(f"{alpha:>6}{f'{m_:.3f}±{s_:.3f}':>16}{m_-base:>+12.3f}   " +
          "".join(f"{bins[b]:>9.3f}" for b in BLAB))
best_a=max(ALPHAS,key=lambda a: summary[a][0])
print(f"\n>>> 最佳 ALPHA={best_a}, bAcc={summary[best_a][0]:.3f} (基线 {base:.3f}, Δ={summary[best_a][0]-base:+.3f})")
print(f">>> 参照: SpaGCN=0.531, expr-MLP无图=0.374")
if summary[best_a][0]-base >= 0.03:
    print(">>> Exploratory comparison: gain at least 0.03.")
elif summary[best_a][0]-base > 0:
    print(">>> Exploratory comparison: positive gain below 0.03.")
else:
    print(">>> Exploratory comparison: no positive gain.")

pd.DataFrame(rows).to_csv(os.path.join(OUT,"72_boundary_weighted_perfold.csv"),index=False)
pd.DataFrame([dict(alpha=a,bAcc_mean=summary[a][0],bAcc_std=summary[a][1],
                   **{f"bin_{b}":summary[a][2][b] for b in BLAB}) for a in ALPHAS]
             ).to_csv(os.path.join(OUT,"72_boundary_weighted.csv"),index=False)
print("\n[已存] 72_boundary_weighted.csv + 72_boundary_weighted_perfold.csv")
