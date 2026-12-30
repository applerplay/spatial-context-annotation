"""
66b. 机制探针 — 修正版
修两处问题:
  (1) 原 66 的 "cross-individual" LOOCV 实际是 leave-one-SECTION-out
      (have=12切片, 留出1个切片时同个体的其余3个切片仍在训练集) -> 改为 leave-one-INDIVIDUAL-out
  (2) 原 66 的 HVG / StandardScaler / PCA 在全部12切片上 pooled 拟合 -> 改为每折仅用训练个体拟合
      (与 Methods 2.2 "strict train-only fitting" 一致)
输出: 66b_mechanism.csv 和 66b_loi_perfold.csv。跨个体结果按留出供体等权汇总。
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
ALL=[s for v in SUBJECTS.values() for s in v]; SEED=42; K=15

import scanpy as sc, anndata as adlib
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import balanced_accuracy_score as BA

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
    DATA[s]=dict(ad=ad, y=df["layer_guess_reordered"].values[mask],
                 coo=df[["pxl_row","pxl_col"]].values.astype(float)[mask])
have=[s for s in ALL if s in DATA]
common=set(DATA[have[0]]["ad"].var_names)
for s in have[1:]: common&=set(DATA[s]["ad"].var_names)
common=sorted(common)
for s in have: DATA[s]["expr"]=DATA[s]["ad"][:,common].X.tocsr().astype(np.float32)
log(f"载入 {len(have)} 切片, 共同基因 {len(common)}")

def hvg_idx(Xsp,n=2000):
    a=adlib.AnnData(X=Xsp.copy()); sc.pp.highly_variable_genes(a,n_top_genes=n,flavor="seurat")
    return np.where(a.var["highly_variable"].values)[0]

def aggregate(X,coo,k=K):
    """空间聚合: k近邻 + 自身 的均值 (k+1=16个点), 与主实验一致"""
    nn=NearestNeighbors(n_neighbors=min(k+1,len(coo))).fit(coo); _,idx=nn.kneighbors(coo)
    return X[idx].mean(1)      # idx[:,0] 是自身 -> 含中心点

# =========================================================================
#  (iii) 跨个体迁移: leave-one-INDIVIDUAL-out, 每折 train-only 拟合预处理
# =========================================================================
print("\n"+"="*70)
print("(iii) 跨个体迁移 — leave-one-INDIVIDUAL-out (train-only 预处理)")
print("="*70)

rows=[]
for held in SUBJECTS:
    te=[s for s in SUBJECTS[held] if s in DATA]
    tr=[s for s in have if s not in te]
    if not te or not tr: continue

    # --- 仅用训练个体拟合 HVG / scaler / PCA ---
    Xtr_sp=sp.vstack([DATA[s]["expr"] for s in tr]).tocsr()
    hv=hvg_idx(Xtr_sp)
    Etr=Xtr_sp[:,hv].toarray()
    scaler=StandardScaler().fit(Etr)
    pca=PCA(100,random_state=SEED).fit(scaler.transform(Etr))

    ytr_raw=np.concatenate([DATA[s]["y"] for s in tr])
    le=LabelEncoder().fit(ytr_raw); ytr=le.transform(ytr_raw)

    def feats(slices):
        """返回 (raw_pc, agg_pc, y) ; 聚合在标准化基因空间内按切片进行"""
        R=[]; A=[]; Y=[]
        for s in slices:
            keep=np.isin(DATA[s]["y"], le.classes_)      # 训练中未出现的层不参与评测
            Xg=scaler.transform(DATA[s]["expr"][:,hv].toarray()[keep])
            coo=DATA[s]["coo"][keep]
            R.append(pca.transform(Xg))
            A.append(pca.transform(aggregate(Xg,coo,K)))  # 按切片聚合, 不跨切片
            Y.append(le.transform(DATA[s]["y"][keep]))
        return (np.vstack(R).astype(np.float32),
                np.vstack(A).astype(np.float32),
                np.concatenate(Y))

    Rtr,Atr,Ytr=feats(tr)
    Rte,Ate,Yte=feats(te)

    a_raw=BA(Yte, LogisticRegression(max_iter=1000).fit(Rtr,Ytr).predict(Rte))
    a_agg=BA(Yte, LogisticRegression(max_iter=1000).fit(Atr,Ytr).predict(Ate))
    rows.append(dict(held_out=held, n_test=len(Yte), raw=a_raw, aggregated=a_agg, delta=a_agg-a_raw))
    log(f"  留出 {held}: raw={a_raw:.3f}  aggregated={a_agg:.3f}  Δ={a_agg-a_raw:+.3f}")

df=pd.DataFrame(rows)
raw_m, agg_m = df["raw"].mean(), df["aggregated"].mean()
print(f"\n  === 跨个体 (leave-one-individual-out, {len(df)} folds) ===")
print(f"  raw features        bAcc = {raw_m:.3f} ± {df['raw'].std():.3f}")
print(f"  spatially aggregated bAcc = {agg_m:.3f} ± {df['aggregated'].std():.3f}")
print(f"  Δ = {agg_m-raw_m:+.3f}")

# =========================================================================
#  (i)/(ii) 保持原口径 (标签场性质 / pooled 线性探针) — 供对照, 无需改
# =========================================================================
print("\n"+"="*70)
print("(i)(ii) 标签场一致性 与 类别可分性 (pooled 线性探针, 口径不变)")
print("="*70)
Xsp=sp.vstack([DATA[s]["expr"] for s in have]).tocsr()
hv_all=hvg_idx(Xsp); Xg_all=StandardScaler().fit_transform(Xsp[:,hv_all].toarray())
pca_all=PCA(100,random_state=SEED).fit(Xg_all)
y_all=np.concatenate([DATA[s]["y"] for s in have])
le_all=LabelEncoder().fit(y_all); yc=le_all.transform(y_all)
Xraw_pc=pca_all.transform(Xg_all).astype(np.float32)
agg=[]; off=0
for s in have:
    n=DATA[s]["expr"].shape[0]
    agg.append(aggregate(Xg_all[off:off+n], DATA[s]["coo"], K)); off+=n
Xagg_pc=pca_all.transform(np.vstack(agg)).astype(np.float32)

def probe(X,t): return cross_val_score(LogisticRegression(max_iter=1000),X,t,cv=3,
                                       scoring="balanced_accuracy").mean()
sep_raw=probe(Xraw_pc,yc); sep_agg=probe(Xagg_pc,yc)

cons=[]; off=0
for s in have:
    n=DATA[s]["expr"].shape[0]; yl=yc[off:off+n]; coo=DATA[s]["coo"]
    nn=NearestNeighbors(n_neighbors=min(K+1,len(coo))).fit(coo); _,idx=nn.kneighbors(coo)
    oh=np.eye(len(le_all.classes_))[yl]
    cons.append(oh[idx[:,1:]].mean(1)); off+=n      # 邻域(不含自身)的标签分布
cons=np.vstack(cons)
cons_pred=probe(cons,yc)
print(f"  邻域标签共识 -> 中心标签 bAcc = {cons_pred:.3f}")
print(f"  类别可分性  raw={sep_raw:.3f}  aggregated={sep_agg:.3f}  Δ={sep_agg-sep_raw:+.3f}")

# ---------------- 存盘 ----------------
df.to_csv(os.path.join(OUT,"66b_loi_perfold.csv"),index=False)
pd.DataFrame({
 "quantity":["Neighborhood-consensus -> center label (bAcc)",
             "Class separability, linear probe (bAcc)",
             "Cross-individual transfer, leave-one-individual-out (bAcc)"],
 "raw_features":["-", f"{sep_raw:.3f}", f"{raw_m:.3f}"],
 "spatially_aggregated":[f"{cons_pred:.3f}", f"{sep_agg:.3f}", f"{agg_m:.3f}"],
}).to_csv(os.path.join(OUT,"66b_mechanism.csv"),index=False)
print("\n[已存] 66b_mechanism.csv  +  66b_loi_perfold.csv")
print(f"Cross-individual bAcc, raw {raw_m:.3f}, aggregated {agg_m:.3f}, change {agg_m-raw_m:+.3f}")
