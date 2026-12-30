import os, time, warnings, csv
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)
DLPFC="/mnt/e/spatial_diff/dataset/DLPFC"; OUT="/mnt/e/whole_body/outputs"; FEAT=os.path.join(OUT,"dlpfc_uni")
SAMPLES=["151507","151508","151509","151510","151669","151670","151671","151672","151673","151674","151675","151676"]
import scanpy as sc, SpaGCN as spg, tifffile, random, torch
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import balanced_accuracy_score as BA, accuracy_score as AC
from scipy.optimize import linear_sum_assignment

EDGES=[0,0.5,0.7,0.85,0.95,1.0001]; BLAB=["<.5",".5-.7",".7-.85",".85-.95",">.95"]
def purity(coo,Y,k=15):
    nn=NearestNeighbors(n_neighbors=min(k+1,len(coo))).fit(coo); _,ni=nn.kneighbors(coo); return (Y[ni[:,1:]]==Y[:,None]).mean(1)
def hungarian_acc(km,y):
    K=max(int(y.max()),int(km.max()))+1; M=np.zeros((K,K))
    for a,b in zip(km,y): M[int(a),int(b)]+=1
    ri,ci=linear_sum_assignment(-M); mp={ri[i]:ci[i] for i in range(len(ri))}
    return np.array([mp.get(int(v),int(v)) for v in km])

def load_sample(s):
    sdir=os.path.join(DLPFC,s)
    ad=sc.read_10x_h5(os.path.join(sdir,"filtered_feature_bc_matrix.h5")); ad.var_names_make_unique()
    ad.obs_names=[b.split("-")[0] for b in ad.obs_names]
    # 用之前缓存的meta对齐(保证和脚本42同样的spot集)
    meta=pd.read_csv(os.path.join(FEAT,f"{s}_meta.csv"))
    meta["bc"]=meta["barcode"].astype(str).map(lambda b:b.split("-")[0])
    keep=[b for b in ad.obs_names if b in set(meta["bc"])]
    ad=ad[keep].copy(); meta=meta.set_index("bc").loc[keep]
    ad.obs["layer"]=meta["layer_guess_reordered"].values
    ad.obs["arow"]=meta["array_row"].values if "array_row" in meta else meta["arow"].values
    ad.obs["acol"]=meta["array_col"].values if "array_col" in meta else meta["acol"].values
    ad.obs["pr"]=meta["pxl_row"].values; ad.obs["pc"]=meta["pxl_col"].values
    return ad,meta

def run_spagcn(ad, adj, n_clusters, seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    l=spg.search_l(0.5,adj,start=0.01,end=1000,tol=0.01,max_run=100)
    res=spg.search_res(ad,adj,l,n_clusters,start=0.7,step=0.1,tol=5e-3,lr=0.05,max_epochs=20,
                       r_seed=seed,t_seed=seed,n_seed=seed)
    clf=spg.SpaGCN(); clf.set_l(l)
    clf.train(ad,adj,init_spa=True,init="louvain",res=res,tol=5e-3,lr=0.05,max_epochs=200)
    yp,_=clf.predict(); return np.array(yp)

results={"SpaGCN":{"ba":[],"bnd":[]},"SpaGCN+H&E":{"ba":[],"bnd":[]}}
log("="*64); log("SpaGCN 两版本 (per-sample聚类+匈牙利对齐)"); log("="*64)
for s in SAMPLES:
    try:
        ad,meta=load_sample(s)
        ad_p=ad.copy(); sc.pp.normalize_total(ad_p,target_sum=1e4); sc.pp.log1p(ad_p)
        sc.pp.highly_variable_genes(ad_p,n_top_genes=2000)
        y=LabelEncoder().fit_transform(ad.obs["layer"]); ncl=len(np.unique(y))
        coo=ad.obs[["pr","pc"]].values.astype(float); pur=purity(coo,y); hard=pur<0.7
        x_arr=ad.obs["acol"].tolist(); y_arr=ad.obs["arow"].tolist()

        # --- 版本1: 无H&E ---
        adj=spg.calculate_adj_matrix(x=x_arr,y=y_arr,histology=False)
        ad1=ad_p.copy()
        yp=run_spagcn(ad1,adj,ncl); yp=hungarian_acc(yp,y)
        results["SpaGCN"]["ba"].append(BA(y,yp)); results["SpaGCN"]["bnd"].append(AC(y[hard],yp[hard]))
        log(f"  {s} SpaGCN(无H&E): bAcc={BA(y,yp):.3f} 边界acc={AC(y[hard],yp[hard]):.3f}")

        # --- 版本2: 带H&E ---
        try:
            img=tifffile.imread(os.path.join(DLPFC,s,"spatial","full_image.tif"))
            adj_h=spg.calculate_adj_matrix(x=x_arr,y=y_arr,
                  x_pixel=ad.obs["pc"].astype(int).tolist(),y_pixel=ad.obs["pr"].astype(int).tolist(),
                  image=img,histology=True,beta=49,alpha=1)
            ad2=ad_p.copy()
            yph=run_spagcn(ad2,adj_h,ncl); yph=hungarian_acc(yph,y)
            results["SpaGCN+H&E"]["ba"].append(BA(y,yph)); results["SpaGCN+H&E"]["bnd"].append(AC(y[hard],yph[hard]))
            log(f"  {s} SpaGCN+H&E:  bAcc={BA(y,yph):.3f} 边界acc={AC(y[hard],yph[hard]):.3f}")
            del img
        except Exception as e:
            log(f"  {s} SpaGCN+H&E失败: {repr(e)[:80]}")
    except Exception as e:
        import traceback; log(f"  {s} 整体失败:"); traceback.print_exc()

print("\n"+"="*68); print("SpaGCN 基线汇总 (DLPFC, per-sample无监督+匈牙利对齐)"); print("="*68)
print(f"{'method':16s}{'balanced_acc':>16s}{'边界acc(<.7)':>16s}{'n样本':>8s}")
for k in ["SpaGCN","SpaGCN+H&E"]:
    if results[k]["ba"]:
        ba=np.array(results[k]["ba"]); bn=np.array(results[k]["bnd"])
        print(f"{k:16s}{f'{ba.mean():.3f}±{ba.std():.3f}':>16s}{f'{bn.mean():.3f}±{bn.std():.3f}':>16s}{len(ba):>8d}")

with open(os.path.join(OUT,"43_spagcn_baseline.csv"),"w",newline="") as f:
    w=csv.writer(f); w.writerow(["method","class","bAcc_mean","bAcc_std","bnd_acc_mean","bnd_acc_std"])
    for k in ["SpaGCN","SpaGCN+H&E"]:
        if results[k]["ba"]:
            ba=np.array(results[k]["ba"]); bn=np.array(results[k]["bnd"])
            w.writerow([k,"unsupervised",f"{ba.mean():.4f}",f"{ba.std():.4f}",f"{bn.mean():.4f}",f"{bn.std():.4f}"])
print("\n[完成] 43_spagcn_baseline.csv")
print("两类基线:")
print("  监督类(脚本42): expr-SAGE/rgb-SAGE/concat-GCN/mm-mlp/mm-SAGE")
print("  无监督类: GraphST(脚本44) + SpaGCN/SpaGCN+H&E(本脚本)")
