import os, time, json, warnings
import numpy as np, pandas as pd
import scipy.sparse as sp
warnings.filterwarnings("ignore")
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)
DLPFC="/mnt/e/spatial_diff/dataset/DLPFC"
OUT="/mnt/e/whole_body/outputs"; FEAT=os.path.join(OUT,"dlpfc_uni"); os.makedirs(FEAT,exist_ok=True)
SAMPLES=["151507","151508","151509","151510"]   # 同一 subject 的相邻切片
PATCH=128; SEED=42

import torch, timm, tifffile, cv2, scanpy as sc, anndata as adlib
from huggingface_hub import hf_hub_download
DEV="cuda" if torch.cuda.is_available() else "cpu"
mean=(0.485,0.456,0.406); std=(0.229,0.224,0.225)
def to_tensor(p224):
    x=torch.from_numpy(p224).float().permute(2,0,1)/255.0
    for c in range(3): x[c]=(x[c]-mean[c])/std[c]
    return x

_UNI=[None]
def get_uni():
    if _UNI[0] is None:
        cfg=dict(img_size=224,patch_size=14,depth=24,num_heads=24,init_values=1e-5,
                 embed_dim=1536,mlp_ratio=2.66667*2,num_classes=0,no_embed_class=True,
                 mlp_layer=timm.layers.SwiGLUPacked,act_layer=torch.nn.SiLU,
                 reg_tokens=8,dynamic_img_size=True)
        m=timm.create_model("vit_giant_patch14_224",pretrained=False,**cfg)
        fp=hf_hub_download("MahmoodLab/UNI2-h",filename="pytorch_model.bin",
                           local_dir="/mnt/e/whole_body/data/uni_weights/UNI2-h")
        m.load_state_dict(torch.load(fp,map_location="cpu"),strict=True); m.eval().to(DEV)
        _UNI[0]=m
    return _UNI[0]

# ---------- 每切片: 切 patch + UNI 特征(缓存) ----------
def extract_slice(sample):
    fcache=os.path.join(FEAT,f"{sample}_uni.npy"); mcache=os.path.join(FEAT,f"{sample}_meta.csv")
    if os.path.exists(fcache) and os.path.exists(mcache):
        return pd.read_csv(mcache), np.load(fcache)
    sdir=os.path.join(DLPFC,sample)
    md=pd.read_csv(os.path.join(sdir,"metadata.tsv"),sep="\t")
    md_key=md["barcode"] if "barcode" in md.columns else md.iloc[:,0]
    md=md.assign(barcode=md_key.astype(str))
    pos=pd.read_csv(os.path.join(sdir,"spatial","tissue_positions_list.csv"),header=None)
    pos.columns=["barcode","in_tissue","array_row","array_col","pxl_row","pxl_col"]
    pos["barcode"]=pos["barcode"].astype(str)
    df=pos.merge(md[["barcode","layer_guess_reordered"]],on="barcode",how="inner")
    df=df[(df["in_tissue"]==1)&df["layer_guess_reordered"].notna()].reset_index(drop=True)
    log(f"  [{sample}] 带标注 spot {len(df)}")
    img=tifffile.imread(os.path.join(sdir,"spatial","full_image.tif")); H,W=img.shape[:2]; half=PATCH//2
    model=get_uni()
    rows=df[["pxl_row","pxl_col"]].values.astype(int); keep=np.zeros(len(rows),bool); tens=[]
    for i,(r,c) in enumerate(rows):
        if r-half<0 or c-half<0 or r+half>=H or c+half>=W: continue
        p=cv2.resize(img[r-half:r+half,c-half:c+half,:3],(224,224),interpolation=cv2.INTER_AREA)
        tens.append(to_tensor(p)); keep[i]=True
    feats=[]; bs=64
    for s in range(0,len(tens),bs):
        x=torch.stack(tens[s:s+bs]).to(DEV)
        with torch.no_grad(): feats.append(model(x).cpu().numpy())
    UNI=np.concatenate(feats,0).astype(np.float32); df=df[keep].reset_index(drop=True)
    np.save(fcache,UNI); df.to_csv(mcache,index=False)
    log(f"  [{sample}] UNI {UNI.shape} 已缓存"); 
    del img
    return df, UNI

# ---------- 每切片: 表达(lognorm, 对齐 UNI spot) ----------
def load_expr(sample, barcodes):
    sdir=os.path.join(DLPFC,sample)
    ad=sc.read_10x_h5(os.path.join(sdir,"filtered_feature_bc_matrix.h5")); ad.var_names_make_unique()
    ad.obs_names=[b.split("-")[0] for b in ad.obs_names]
    sc.pp.normalize_total(ad,target_sum=1e4); sc.pp.log1p(ad)
    bc=[b.split("-")[0] for b in barcodes]; sset=set(ad.obs_names)
    mask=np.array([b in sset for b in bc])
    ad=ad[[b for b in bc if b in sset]]
    return ad, mask

log("="*64); log("阶段1: 抽取/加载各切片 UNI 特征 + 表达"); log("="*64)
DATA={}
for s in SAMPLES:
    df,UNI=extract_slice(s)
    ad,mask=load_expr(s, df["barcode"].values)
    df=df[mask].reset_index(drop=True); UNI=UNI[mask]
    DATA[s]=dict(df=df, uni=UNI, ad=ad)
    log(f"  {s}: spots={len(df)} uni={UNI.shape} genes={ad.n_vars}")

# 共同基因(跨4切片交集),统一列顺序
common=set(DATA[SAMPLES[0]]["ad"].var_names)
for s in SAMPLES[1:]: common &= set(DATA[s]["ad"].var_names)
common=sorted(common); log("共同基因数:",len(common))
for s in SAMPLES:
    ad=DATA[s]["ad"][:,common]
    DATA[s]["expr"]=ad.X.tocsr().astype(np.float32)   # n×Gcommon, lognorm
    DATA[s]["y"]=DATA[s]["df"]["layer_guess_reordered"].values
    DATA[s]["coo"]=DATA[s]["df"][["pxl_row","pxl_col"]].values.astype(float)

# ---------- 工具 ----------
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as BA, accuracy_score as AC

def hvg_idx(Xsp, n_top=2000):
    a=adlib.AnnData(X=Xsp.copy()); sc.pp.highly_variable_genes(a,n_top_genes=n_top,flavor="seurat")
    return np.where(a.var["highly_variable"].values)[0]
def proc(Xtr,Xte,pca_dim=100):
    s_=StandardScaler().fit(Xtr); a=s_.transform(Xtr); b=s_.transform(Xte)
    if a.shape[1]>pca_dim:
        pc=PCA(pca_dim,random_state=SEED).fit(a); a=pc.transform(a); b=pc.transform(b)
    return a.astype(np.float32), b.astype(np.float32)
def purity_of(coo,Yenc,k=15):
    nn=NearestNeighbors(n_neighbors=k+1).fit(coo); _,ni=nn.kneighbors(coo); ni=ni[:,1:]
    return (Yenc[ni]==Yenc[:,None]).mean(1)

edges=[0,0.5,0.7,0.85,0.95,1.0001]; blab=["0-.5","-.7","-.85","-.95","-1.0"]
FEATSETS=["expr","uni","expr+uni"]
fold_overall={f:[] for f in FEATSETS}      # (bAcc,acc) per fold
fold_bins={f:{b:[] for b in blab} for f in FEATSETS}
fold_bnd_inc=[]; per_fold_rows=[]

log("\n"+"="*64); log("阶段2: 留一切片 LOOCV"); log("="*64)
for test in SAMPLES:
    trains=[s for s in SAMPLES if s!=test]
    # 训练池表达 -> HVG(仅训练)
    Xtr_sp=sp.vstack([DATA[s]["expr"] for s in trains]).tocsr()
    hv=hvg_idx(Xtr_sp,2000)
    exprtr=Xtr_sp[:,hv].toarray(); exprte=DATA[test]["expr"][:,hv].toarray()
    unitr=np.vstack([DATA[s]["uni"] for s in trains]); unite=DATA[test]["uni"]
    ytr_raw=np.concatenate([DATA[s]["y"] for s in trains]); yte_raw=DATA[test]["y"]
    le=LabelEncoder().fit(ytr_raw)
    keep=np.isin(yte_raw,le.classes_)
    exprte,unite,yte_raw=exprte[keep],unite[keep],yte_raw[keep]
    coo_te=DATA[test]["coo"][keep]
    ytr=le.transform(ytr_raw); yte=le.transform(yte_raw)
    pur=purity_of(coo_te,yte)
    # 三模态
    Etr,Ete=proc(exprtr,exprte); Utr,Ute=proc(unitr,unite)
    feats={"expr":(Etr,Ete),"uni":(Utr,Ute),"expr+uni":(np.hstack([Etr,Utr]),np.hstack([Ete,Ute]))}
    preds={}
    for fk,(Xtr,Xte) in feats.items():
        clf=LogisticRegression(max_iter=3000,C=1.0).fit(Xtr,ytr)
        p=clf.predict(Xte); preds[fk]=p
        ba=BA(yte,p); ac=AC(yte,p); fold_overall[fk].append((ba,ac))
        for i in range(len(edges)-1):
            m=(pur>=edges[i])&(pur<edges[i+1])
            fold_bins[fk][blab[i]].append(AC(yte[m],p[m]) if m.sum() else np.nan)
        per_fold_rows.append(dict(test=test,feat=fk,bAcc=round(ba,4),acc=round(ac,4),n=len(yte)))
        log(f"  test={test} {fk:9s} bAcc={ba:.3f} acc={ac:.3f}")
    hard=pur<0.7
    inc=AC(yte[hard],preds["expr+uni"][hard])-AC(yte[hard],preds["expr"][hard])
    fold_bnd_inc.append(inc)
    log(f"  test={test} 边界(纯度<0.7,n={int(hard.sum())}) (expr+uni)-(expr)={inc:+.3f}")
    np.savez_compressed(os.path.join(OUT,f"16_fold_{test}.npz"),
        yte=yte,purity=pur,**{f"pred_{k}":v for k,v in preds.items()})

# ---------- 汇总 ----------
import csv
with open(os.path.join(OUT,"16_dlpfc_loocv.csv"),"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(per_fold_rows[0].keys())); w.writeheader(); [w.writerow(r) for r in per_fold_rows]
print("\n"+"="*78); print("DLPFC 留一切片 (4折, 逻辑回归探针): 分层注释"); print("="*78)
print(f"{'feature':12s}{'balanced_acc':>16s}{'accuracy':>14s}   | 边界桶 accuracy(mean±std)")
print(f"{'':42s}   | "+"".join(f"{b:>13s}" for b in blab))
for fk in FEATSETS:
    ba=np.array([x[0] for x in fold_overall[fk]]); ac=np.array([x[1] for x in fold_overall[fk]])
    cells=[]
    for b in blab:
        a=np.array(fold_bins[fk][b]); cells.append(f"{np.nanmean(a):.3f}±{np.nanstd(a):.3f}")
    print(f"{fk:12s}{f'{ba.mean():.3f}±{ba.std():.3f}':>16s}{f'{ac.mean():.3f}±{ac.std():.3f}':>14s}   | "+"".join(f"{c:>13s}" for c in cells))
inc=np.array(fold_bnd_inc)
print("-"*78)
print(f">>> 边界区(纯度<0.7) (expr+uni)−(expr) 增量 = {inc.mean():+.3f} ± {inc.std():.3f}  (4折)")
print(f"    各折: "+", ".join(f"{x:+.3f}" for x in inc))
print("\n[完成] 跨切片留一下, 该增量稳定为正即为后半篇的外部铁证。")
