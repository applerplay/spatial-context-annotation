import os, time, warnings, csv
import numpy as np, pandas as pd, scipy.sparse as sp
warnings.filterwarnings("ignore")
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)
DLPFC="/mnt/e/spatial_diff/dataset/DLPFC"; OUT="/mnt/e/whole_body/outputs"; FEAT=os.path.join(OUT,"dlpfc_uni")
os.makedirs(FEAT,exist_ok=True)
SUBJECTS={"subj1":["151507","151508","151509","151510"],
          "subj2":["151669","151670","151671","151672"],
          "subj3":["151673","151674","151675","151676"]}
ALL=[s for v in SUBJECTS.values() for s in v]
PATCH=128; SEED=42
import torch, timm, tifffile, cv2, scanpy as sc, anndata as adlib
import torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from huggingface_hub import hf_hub_download
DEV="cuda" if torch.cuda.is_available() else "cpu"; half=PATCH//2

# ---------------- UNI ----------------
_M=[None]
def uni():
    if _M[0] is None:
        cfg=dict(img_size=224,patch_size=14,depth=24,num_heads=24,init_values=1e-5,
                 embed_dim=1536,mlp_ratio=2.66667*2,num_classes=0,no_embed_class=True,
                 mlp_layer=timm.layers.SwiGLUPacked,act_layer=torch.nn.SiLU,reg_tokens=8,dynamic_img_size=True)
        m=timm.create_model("vit_giant_patch14_224",pretrained=False,**cfg)
        fp=hf_hub_download("MahmoodLab/UNI2-h",filename="pytorch_model.bin",
                           local_dir="/mnt/e/whole_body/data/uni_weights/UNI2-h")
        m.load_state_dict(torch.load(fp,map_location="cpu"),strict=True); m.eval().to(DEV); _M[0]=m
    return _M[0]
mean=(0.485,0.456,0.406); std=(0.229,0.224,0.225)
def to_t(p):
    x=torch.from_numpy(p).float().permute(2,0,1)/255.0
    for c in range(3): x[c]=(x[c]-mean[c])/std[c]
    return x

# ---------------- 抽特征(缓存/可续跑) ----------------
def extract(sample):
    fc=os.path.join(FEAT,f"{sample}_uni.npy"); mc=os.path.join(FEAT,f"{sample}_meta.csv")
    if os.path.exists(fc) and os.path.exists(mc): return pd.read_csv(mc), np.load(fc)
    sdir=os.path.join(DLPFC,sample)
    need=["metadata.tsv",os.path.join("spatial","tissue_positions_list.csv"),
          os.path.join("spatial","full_image.tif")]
    if not all(os.path.exists(os.path.join(sdir,n)) for n in need):
        log(f"  [{sample}] 缺文件,跳过"); return None,None
    md=pd.read_csv(os.path.join(sdir,"metadata.tsv"),sep="\t")
    if "layer_guess_reordered" not in md.columns:
        log(f"  [{sample}] 无分层标注列,跳过"); return None,None
    mk=md["barcode"] if "barcode" in md.columns else md.iloc[:,0]
    md=md.assign(barcode=mk.astype(str))
    pos=pd.read_csv(os.path.join(sdir,"spatial","tissue_positions_list.csv"),header=None)
    pos.columns=["barcode","in_tissue","array_row","array_col","pxl_row","pxl_col"]; pos["barcode"]=pos["barcode"].astype(str)
    df=pos.merge(md[["barcode","layer_guess_reordered"]],on="barcode",how="inner")
    df=df[(df["in_tissue"]==1)&df["layer_guess_reordered"].notna()].reset_index(drop=True)
    img=tifffile.imread(os.path.join(sdir,"spatial","full_image.tif")); H,W=img.shape[:2]
    model=uni(); rows=df[["pxl_row","pxl_col"]].values.astype(int); keep=np.zeros(len(rows),bool); tens=[]
    for i,(r,c) in enumerate(rows):
        if r-half<0 or c-half<0 or r+half>=H or c+half>=W: continue
        p=cv2.resize(img[r-half:r+half,c-half:c+half,:3],(224,224),interpolation=cv2.INTER_AREA)
        tens.append(to_t(p)); keep[i]=True
    feats=[]; bs=64
    for s in range(0,len(tens),bs):
        with torch.no_grad(): feats.append(model(torch.stack(tens[s:s+bs]).to(DEV)).cpu().numpy())
    U=np.concatenate(feats,0).astype(np.float32); df=df[keep].reset_index(drop=True)
    np.save(fc,U); df.to_csv(mc,index=False); del img
    log(f"  [{sample}] UNI {U.shape} 已缓存"); return df,U

log("="*64); log("阶段1: 抽取全部 12 张切片 UNI 特征"); log("="*64)
DATA={}
for s in ALL:
    df,U=extract(s)
    if df is None: continue
    ad=sc.read_10x_h5(os.path.join(DLPFC,s,"filtered_feature_bc_matrix.h5")); ad.var_names_make_unique()
    ad.obs_names=[b.split("-")[0] for b in ad.obs_names]
    sc.pp.normalize_total(ad,target_sum=1e4); sc.pp.log1p(ad)
    bc=[b.split("-")[0] for b in df["barcode"]]; sset=set(ad.obs_names)
    mask=np.array([b in sset for b in bc]); ad=ad[[b for b in bc if b in sset]]
    DATA[s]=dict(df=df[mask].reset_index(drop=True),uni=U[mask],ad=ad,
                 y=df["layer_guess_reordered"].values[mask],
                 coo=df[["pxl_row","pxl_col"]].values.astype(float)[mask])
    log(f"  {s}: spots={int(mask.sum())}")
have=[s for s in ALL if s in DATA]
log("成功载入切片:",have)
common=set(DATA[have[0]]["ad"].var_names)
for s in have[1:]: common&=set(DATA[s]["ad"].var_names)
common=sorted(common)
for s in have: DATA[s]["expr"]=DATA[s]["ad"][:,common].X.tocsr().astype(np.float32)
log("共同基因:",len(common))

# ---------------- 工具 ----------------
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as BA, accuracy_score as AC
def hvg_idx(Xsp,n=2000):
    a=adlib.AnnData(X=Xsp.copy()); sc.pp.highly_variable_genes(a,n_top_genes=n,flavor="seurat")
    return np.where(a.var["highly_variable"].values)[0]
def fit_proc(Xtr,d=100):
    s_=StandardScaler().fit(Xtr); a=s_.transform(Xtr)
    pc=PCA(min(d,a.shape[1]),random_state=SEED).fit(a) if a.shape[1]>d else None
    return s_,pc
def apply_proc(proc,X):
    s_,pc=proc; a=s_.transform(X); return (pc.transform(a) if pc is not None else a).astype(np.float32)
def purity(coo,Y,k=15):
    nn=NearestNeighbors(n_neighbors=min(k+1,len(coo))).fit(coo); _,ni=nn.kneighbors(coo)
    return (Y[ni[:,1:]]==Y[:,None]).mean(1)
EDGES=[0,0.5,0.7,0.85,0.95,1.0001]; BLAB=["<.5",".5-.7",".7-.85",".85-.95",">.95"]

# ================== 阶段2: 跨 subject 留一 (线性探针, 主结果) ==================
log("\n"+"="*64); log("阶段2: 跨 subject 留一 LOOCV (线性探针)"); log("="*64)
def build_fold(test_subj):
    trs=[s for sj,ss in SUBJECTS.items() if sj!=test_subj for s in ss if s in DATA]
    tes=[s for s in SUBJECTS[test_subj] if s in DATA]
    Xtr_sp=sp.vstack([DATA[s]["expr"] for s in trs]).tocsr(); hv=hvg_idx(Xtr_sp)
    Etr=Xtr_sp[:,hv].toarray(); Utr=np.vstack([DATA[s]["uni"] for s in trs])
    ytr_raw=np.concatenate([DATA[s]["y"] for s in trs])
    le=LabelEncoder().fit(ytr_raw); ytr=le.transform(ytr_raw)
    pe=fit_proc(Etr); pu=fit_proc(Utr)
    Etr_p=apply_proc(pe,Etr); Utr_p=apply_proc(pu,Utr)
    # 测试(逐切片保留 purity 的切片内邻域)
    te_blocks=[]
    for s in tes:
        ke=np.isin(DATA[s]["y"],le.classes_)
        E=DATA[s]["expr"][:,hv].toarray()[ke]; U=DATA[s]["uni"][ke]; y=le.transform(DATA[s]["y"][ke])
        coo=DATA[s]["coo"][ke]; pur=purity(coo,y)
        te_blocks.append(dict(s=s,E=apply_proc(pe,E),U=apply_proc(pu,U),y=y,pur=pur,coo=coo,
                              Eraw_dim=E.shape[1]))
    return dict(trs=trs,tes=tes,le=le,Etr=Etr_p,Utr=Utr_p,ytr=ytr,te=te_blocks,
                Etr_raw=Etr,Utr_raw=Utr,hv=hv,pe=pe,pu=pu)

folds={sj:build_fold(sj) for sj in SUBJECTS}
def probe(fold,which):
    Xtr={"expr":fold["Etr"],"uni":fold["Utr"],"expr+uni":np.hstack([fold["Etr"],fold["Utr"]])}[which]
    clf=LogisticRegression(max_iter=3000).fit(Xtr,fold["ytr"])
    ys=[];ps=[];purs=[]
    for b in fold["te"]:
        Xe={"expr":b["E"],"uni":b["U"],"expr+uni":np.hstack([b["E"],b["U"]])}[which]
        ps.append(clf.predict(Xe)); ys.append(b["y"]); purs.append(b["pur"])
    return np.concatenate(ys),np.concatenate(ps),np.concatenate(purs)

lin_res={f:{"ba":[],"inc":[]} for f in ["expr","uni","expr+uni"]}
lin_bins={f:{b:[] for b in BLAB} for f in ["expr","uni","expr+uni"]}
for sj in SUBJECTS:
    fold=folds[sj]
    store={}
    for f in ["expr","uni","expr+uni"]:
        y,p,pur=probe(fold,f); store[f]=(y,p,pur)
        lin_res[f]["ba"].append(BA(y,p))
        for i in range(len(EDGES)-1):
            m=(pur>=EDGES[i])&(pur<EDGES[i+1]); lin_bins[f][BLAB[i]].append(AC(y[m],p[m]) if m.any() else np.nan)
    ye,pe2,pur=store["expr"]; _,peu,_=store["expr+uni"]; hard=pur<0.7
    inc=AC(ye[hard],peu[hard])-AC(ye[hard],pe2[hard]); lin_res["expr+uni"]["inc"].append(inc)
    log(f"  留 {sj}: expr={BA(*store['expr'][:2]):.3f} uni={BA(*store['uni'][:2]):.3f} "
        f"expr+uni={BA(*store['expr+uni'][:2]):.3f} | 边界增量={inc:+.3f}")

print("\n"+"="*74); print("跨 subject 留一 (3折): 线性探针 [稳健性主结果]"); print("="*74)
print(f"{'feature':12s}{'balanced_acc':>16s}   | 各纯度桶 accuracy(mean±std)")
print(f"{'':28s}   | "+"".join(f"{b:>13s}" for b in BLAB))
for f in ["expr","uni","expr+uni"]:
    ba=np.array(lin_res[f]["ba"]); cells=[f"{np.nanmean(lin_bins[f][b]):.3f}±{np.nanstd(lin_bins[f][b]):.3f}" for b in BLAB]
    print(f"{f:12s}{f'{ba.mean():.3f}±{ba.std():.3f}':>16s}   | "+"".join(f"{c:>13s}" for c in cells))
inc=np.array(lin_res["expr+uni"]["inc"])
print("-"*74)
print(f">>> 跨subject 边界增量(纯度<0.7) (expr+uni)-(expr) = {inc.mean():+.3f} ± {inc.std():.3f}")
print(f"    各折: "+", ".join(f"{x:+.3f}" for x in inc))

# ================== 阶段3: 第一个多模态"方法"模型 (mm-mlp vs mm-sage) ==================
log("\n"+"="*64); log("阶段3: 多模态融合模型 (mm-mlp vs mm-sage), 跨subject留一"); log("="*64)
def knn_edges(xy,k=15):
    nnk=NearestNeighbors(n_neighbors=min(k+1,len(xy))).fit(xy); _,idx=nnk.kneighbors(xy)
    src=np.repeat(np.arange(len(xy)),idx.shape[1]-1); dst=idx[:,1:].reshape(-1)
    return np.vstack([np.concatenate([src,dst]),np.concatenate([dst,src])])
class Net(nn.Module):
    def __init__(self,kind,ind,nc,hid=128):
        super().__init__(); self.kind=kind; self.dp=nn.Dropout(0.3)
        if kind=="mlp": self.a=nn.Linear(ind,hid); self.b=nn.Linear(hid,hid)
        else: self.a=SAGEConv(ind,hid); self.b=SAGEConv(hid,hid)
        self.o=nn.Linear(hid,nc)
    def forward(self,x,ei):
        if self.kind=="mlp": h=F.relu(self.a(x)); h=self.dp(h); h=F.relu(self.b(h))
        else: h=F.relu(self.a(x,ei)); h=self.dp(h); h=F.relu(self.b(h,ei))
        return self.o(h)
def run_model(kind,fold,seed):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr=np.hstack([fold["Etr"],fold["Utr"]]).astype(np.float32); ytr=fold["ytr"]; nc=len(fold["le"].classes_)
    # 训练图: 按训练切片分块(无跨切片边)
    offs=[]; o=0
    for s in fold["trs"]:
        n=DATA[s]["expr"].shape[0]
        # 注意: Etr/Utr 行顺序与 trs 拼接一致, 用各切片 spot 数切块
    # 重新按切片长度切块构图
    lens=[ (DATA[s]["expr"].shape[0]) for s in fold["trs"] ]
    # Etr 是 HVG->PCA 后, 行数与原始一致
    eis=[]; off=0
    for s in fold["trs"]:
        n=DATA[s]["expr"].shape[0]; e=knn_edges(DATA[s]["coo"])+off; eis.append(e); off+=n
    EItr=np.concatenate(eis,1) if kind=="sage" else None
    Xt=torch.tensor(Xtr).to(DEV); yt=torch.tensor(ytr).to(DEV)
    eit=torch.tensor(EItr,dtype=torch.long).to(DEV) if EItr is not None else None
    rng=np.random.default_rng(seed); vm=np.zeros(len(ytr),bool); vm[rng.permutation(len(ytr))[:int(0.15*len(ytr))]]=True
    vm_t=torch.tensor(vm).to(DEV); tm_t=torch.tensor(~vm).to(DEV)
    cnt=np.bincount(ytr,minlength=nc).astype(np.float32); cnt[cnt==0]=1
    cw=torch.tensor(cnt.sum()/(nc*cnt),dtype=torch.float32).to(DEV)
    m=Net(kind,Xtr.shape[1],nc).to(DEV); opt=torch.optim.Adam(m.parameters(),lr=0.01,weight_decay=5e-4)
    best=-1;bs=None;bad=0
    for ep in range(1,201):
        m.train(); opt.zero_grad(); out=m(Xt,eit)
        F.cross_entropy(out[tm_t],yt[tm_t],weight=cw).backward(); opt.step()
        m.eval()
        with torch.no_grad(): vp=m(Xt,eit).argmax(1).cpu().numpy()[vm]
        v=BA(ytr[vm],vp)
        if v>best: best=v; bs={k:vv.cpu().clone() for k,vv in m.state_dict().items()}; bad=0
        else: bad+=1
        if bad>=30: break
    m.load_state_dict(bs); m.eval()
    # 测试: 各测试切片单独构图, 拼接预测
    ys=[];ps=[];purs=[]
    for b in fold["te"]:
        Xe=np.hstack([b["E"],b["U"]]).astype(np.float32)
        eie=torch.tensor(knn_edges(b["coo"]),dtype=torch.long).to(DEV) if kind=="sage" else None
        with torch.no_grad(): p=m(torch.tensor(Xe).to(DEV),eie).argmax(1).cpu().numpy()
        ys.append(b["y"]); ps.append(p); purs.append(b["pur"])
    return np.concatenate(ys),np.concatenate(ps),np.concatenate(purs)

mm={k:{"ba":[],"inc":[]} for k in ["mm-mlp","mm-sage"]}
mm_bins={k:{b:[] for b in BLAB} for k in ["mm-mlp","mm-sage"]}
for sj in SUBJECTS:
    fold=folds[sj]
    # expr 基线(用于增量)取阶段2线性 expr? 这里统一用本模型自身 expr 不便, 用线性 expr 作参照
    yb,pb,purb=probe(fold,"expr")
    for kind,name in [("mlp","mm-mlp"),("sage","mm-sage")]:
        bas=[];incs=[];binacc={b:[] for b in BLAB}
        for seed in [0,1]:
            y,p,pur=run_model(kind,fold,seed); bas.append(BA(y,p))
            hard=pur<0.7
            # 增量相对 expr 线性基线(同 fold 同测试集顺序一致)
            incs.append(AC(y[hard],p[hard])-AC(yb[hard],pb[hard]))
            for i in range(len(EDGES)-1):
                m=(pur>=EDGES[i])&(pur<EDGES[i+1]); binacc[BLAB[i]].append(AC(y[m],p[m]) if m.any() else np.nan)
        mm[name]["ba"].append(np.mean(bas)); mm[name]["inc"].append(np.mean(incs))
        for b in BLAB: mm_bins[name][b].append(np.nanmean(binacc[b]))
        log(f"  留 {sj} [{name}] bAcc={np.mean(bas):.3f} 边界增量(vs expr)={np.mean(incs):+.3f}")

print("\n"+"="*74); print("多模态融合模型 (跨subject留一, 2seeds): 是否优于线性concat"); print("="*74)
print(f"{'model':14s}{'balanced_acc':>16s}{'边界增量(vs expr)':>20s}")
lin_eu=np.array(lin_res["expr+uni"]["ba"])
print(f"{'linear(expr+uni)':14s}{f'{lin_eu.mean():.3f}±{lin_eu.std():.3f}':>16s}"
      f"{f'{np.array(lin_res[chr(39)+chr(39)]) if False else inc.mean():+.3f}':>20s}")
for k in ["mm-mlp","mm-sage"]:
    ba=np.array(mm[k]["ba"]); ic=np.array(mm[k]["inc"])
    print(f"{k:14s}{f'{ba.mean():.3f}±{ba.std():.3f}':>16s}{f'{ic.mean():+.3f}±{ic.std():.3f}':>20s}")
print("\n各纯度桶 (mm-sage):")
print("  "+"".join(f"{b:>12s}" for b in BLAB))
print("  "+"".join(f"{np.nanmean(mm_bins['mm-sage'][b]):>12.3f}" for b in BLAB))

# 保存
with open(os.path.join(OUT,"24_allsubj_summary.csv"),"w",newline="") as f:
    w=csv.writer(f); w.writerow(["model","balanced_acc_mean","balanced_acc_std","boundary_inc_mean"])
    for fk in ["expr","uni","expr+uni"]:
        ba=np.array(lin_res[fk]["ba"])
        w.writerow([f"linear-{fk}",f"{ba.mean():.4f}",f"{ba.std():.4f}",
                    f"{inc.mean():.4f}" if fk=="expr+uni" else ""])
    for k in ["mm-mlp","mm-sage"]:
        ba=np.array(mm[k]["ba"]); w.writerow([k,f"{ba.mean():.4f}",f"{ba.std():.4f}",f"{np.array(mm[k]['inc']).mean():.4f}"])
print("\n[完成] 汇总: 24_allsubj_summary.csv")
