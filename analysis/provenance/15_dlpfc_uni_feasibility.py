import os, time, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)
DLPFC="/mnt/e/spatial_diff/dataset/DLPFC"
OUT="/mnt/e/whole_body/outputs"; FEAT=os.path.join(OUT,"dlpfc_uni"); os.makedirs(FEAT,exist_ok=True)
PATCH=128; SEED=42
SAMPLE="151507"

import torch, timm, tifffile, cv2
from huggingface_hub import hf_hub_download
DEV="cuda" if torch.cuda.is_available() else "cpu"

def build_uni():
    cfg=dict(img_size=224,patch_size=14,depth=24,num_heads=24,init_values=1e-5,
             embed_dim=1536,mlp_ratio=2.66667*2,num_classes=0,no_embed_class=True,
             mlp_layer=timm.layers.SwiGLUPacked,act_layer=torch.nn.SiLU,
             reg_tokens=8,dynamic_img_size=True)
    m=timm.create_model("vit_giant_patch14_224",pretrained=False,**cfg)
    fp=hf_hub_download("MahmoodLab/UNI2-h",filename="pytorch_model.bin",
                       local_dir="/mnt/e/whole_body/data/uni_weights/UNI2-h")
    m.load_state_dict(torch.load(fp,map_location="cpu"),strict=True); m.eval().to(DEV)
    return m
mean=(0.485,0.456,0.406); std=(0.229,0.224,0.225)
def to_tensor(patch224):
    x=torch.from_numpy(patch224).float().permute(2,0,1)/255.0
    for c in range(3): x[c]=(x[c]-mean[c])/std[c]
    return x

sdir=os.path.join(DLPFC,SAMPLE)
md=pd.read_csv(os.path.join(sdir,"metadata.tsv"),sep="\t")
pos=pd.read_csv(os.path.join(sdir,"spatial","tissue_positions_list.csv"),header=None)
pos.columns=["barcode","in_tissue","array_row","array_col","pxl_row","pxl_col"]
sf=json.load(open(os.path.join(sdir,"spatial","scalefactors_json.json")))
log("spot_diameter_fullres:",round(sf["spot_diameter_fullres"],1),"| patch:",PATCH)

md_key=md["barcode"] if "barcode" in md.columns else md.iloc[:,0]
md=md.assign(barcode=md_key.astype(str)); pos["barcode"]=pos["barcode"].astype(str)
df=pos.merge(md[["barcode","layer_guess_reordered","imagerow","imagecol"]],on="barcode",how="inner")
df=df[(df["in_tissue"]==1) & df["layer_guess_reordered"].notna()].reset_index(drop=True)
log("有效带标注 spot 数:",len(df),"| 层:",sorted(df["layer_guess_reordered"].unique()))

fcache=os.path.join(FEAT,f"{SAMPLE}_uni.npy"); mcache=os.path.join(FEAT,f"{SAMPLE}_meta.csv")
if os.path.exists(fcache):
    log("加载已缓存 UNI 特征"); UNI=np.load(fcache); df=pd.read_csv(mcache)
else:
    log("读取全分辨率 H&E ...")
    img=tifffile.imread(os.path.join(sdir,"spatial","full_image.tif"))
    H,W=img.shape[:2]; half=PATCH//2
    model=build_uni()
    rows=df[["pxl_row","pxl_col"]].values.astype(int)
    # 先收集所有合法 patch 的张量与对应行号(直白循环,无闭包)
    keep=np.zeros(len(rows),bool); tensors=[]
    t0=time.time()
    for i,(r,c) in enumerate(rows):
        if r-half<0 or c-half<0 or r+half>=H or c+half>=W: continue
        p=img[r-half:r+half, c-half:c+half, :3]
        p=cv2.resize(p,(224,224),interpolation=cv2.INTER_AREA)
        tensors.append(to_tensor(p)); keep[i]=True
        if i%2000==0: log(f"  切patch {i}/{len(rows)} ({time.time()-t0:.0f}s)")
    log(f"合法 patch {len(tensors)} 个, 开始抽 UNI 特征 ...")
    feats=[]; bs=64
    for s in range(0,len(tensors),bs):
        x=torch.stack(tensors[s:s+bs]).to(DEV)
        with torch.no_grad(): feats.append(model(x).cpu().numpy())
        if s%(bs*20)==0: log(f"  抽特征 {s}/{len(tensors)} ({time.time()-t0:.0f}s)")
    UNI=np.concatenate(feats,0).astype(np.float32)
    df=df[keep].reset_index(drop=True)
    np.save(fcache,UNI); df.to_csv(mcache,index=False)
    log("UNI 特征:",UNI.shape,"已缓存")

import scanpy as sc
ad=sc.read_10x_h5(os.path.join(sdir,"filtered_feature_bc_matrix.h5")); ad.var_names_make_unique()
ad.obs_names=[b.split("-")[0] for b in ad.obs_names]
bc=[b.split("-")[0] for b in df["barcode"]]
sset=set(ad.obs_names); common=np.array([b in sset for b in bc])
log("表达可对齐 spot:",int(common.sum()),"/",len(df))
ad=ad[[b for b in bc if b in sset]]
sc.pp.normalize_total(ad,target_sum=1e4); sc.pp.log1p(ad)
sc.pp.highly_variable_genes(ad,n_top_genes=2000); ad=ad[:,ad.var.highly_variable]
EXPR=ad.X.toarray().astype(np.float32)
df=df[common].reset_index(drop=True); UNI=UNI[common]
y=df["layer_guess_reordered"].values; coords=df[["pxl_row","pxl_col"]].values.astype(float)
log("最终对齐:",EXPR.shape,UNI.shape,len(y))

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score as BA, accuracy_score as AC
le=LabelEncoder().fit(y); Y=le.transform(y)
nn=NearestNeighbors(n_neighbors=16).fit(coords); _,nidx=nn.kneighbors(coords); nidx=nidx[:,1:]
purity=(Y[nidx]==Y[:,None]).mean(1)

def evalfeat(X):
    skf=StratifiedKFold(5,shuffle=True,random_state=SEED); pred=np.zeros_like(Y)
    for tr,te in skf.split(X,Y):
        s_=StandardScaler().fit(X[tr]); Xt=s_.transform(X[tr]); Xe=s_.transform(X[te])
        if X.shape[1]>100:
            pca=PCA(n_components=100,random_state=SEED).fit(Xt); Xt=pca.transform(Xt); Xe=pca.transform(Xe)
        clf=LogisticRegression(max_iter=2000,C=1.0).fit(Xt,Y[tr]); pred[te]=clf.predict(Xe)
    return pred
log("\n跑三路对照(5折CV, 逻辑回归探针)...")
P={"expr":evalfeat(EXPR),"uni":evalfeat(UNI),"expr+uni":evalfeat(np.hstack([EXPR,UNI]))}

edges=[0,0.5,0.7,0.85,0.95,1.0001]; blab=["0-.5","-.7","-.85","-.95","-1.0"]
print("\n"+"="*72); print(f"DLPFC {SAMPLE}: UNI形态学可行性 (分层注释)"); print("="*72)
print(f"{'feature':12s}{'bAcc':>8s}{'acc':>8s}   | 各纯度桶 accuracy")
print(f"{'':28s}   | "+"".join(f"{b:>8s}" for b in blab))
for k in ["expr","uni","expr+uni"]:
    ba=BA(Y,P[k]); ac=AC(Y,P[k]); binacc=[]
    for i in range(len(edges)-1):
        m=(purity>=edges[i])&(purity<edges[i+1])
        binacc.append(f"{AC(Y[m],P[k][m]):.3f}" if m.sum() else "  -  ")
    print(f"{k:12s}{ba:8.3f}{ac:8.3f}   | "+"".join(f"{b:>8s}" for b in binacc))
hard=purity<0.7
due=AC(Y[hard],P["expr+uni"][hard])-AC(Y[hard],P["expr"][hard])
print("-"*72)
print(f"边界区(纯度<0.7)占比={hard.mean():.3f}  n={int(hard.sum())}")
print(f">>> 边界区: (expr+uni) − (expr) = {due:+.3f}   [>0 说明UNI形态学在边界带来增量]")
print(f">>> 边界区: uni单独={AC(Y[hard],P['uni'][hard]):.3f}  expr单独={AC(Y[hard],P['expr'][hard]):.3f}")
np.savez_compressed(os.path.join(OUT,f"15_dlpfc_{SAMPLE}.npz"),Y=Y,purity=purity,
    **{f"pred_{k}":v for k,v in P.items()})
print("\n[完成] 单切片CV可行性; 看边界增量正负定下一步。")
