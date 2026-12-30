import os, json, warnings, time, csv
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)
DST="/mnt/e/spatial_diff/dataset/HEST_kidney"; os.makedirs(DST,exist_ok=True)
OUT="/mnt/e/whole_body/outputs"; FEAT=os.path.join(OUT,"kidney_uni"); os.makedirs(FEAT,exist_ok=True)
from huggingface_hub import hf_hub_download
import anndata as adlib, scanpy as sc
import torch, timm, cv2
from PIL import Image; Image.MAX_IMAGE_PIXELS=None
DEV="cuda" if torch.cuda.is_available() else "cpu"; log("device",DEV)

SAMPLES=["NCBI712","NCBI713","NCBI714","NCBI711","NCBI710","NCBI709","NCBI599","NCBI568"]
CORTEX=["LRP2","SLC34A1","SLC5A12","MIOX","GATM","NPHS1","NPHS2","PODXL"]
MEDULLA=["UMOD","SLC12A1","CLDN16","AQP2","AQP3","SCNN1B"]
SEED=42; PATCH_UM=55  # 一个spot约55um

# ---------- UNI ----------
_M=[None]
def uni():
    if _M[0] is None:
        cfg=dict(img_size=224,patch_size=14,depth=24,num_heads=24,init_values=1e-5,
                 embed_dim=1536,mlp_ratio=2.66667*2,num_classes=0,no_embed_class=True,
                 mlp_layer=timm.layers.SwiGLUPacked,act_layer=torch.nn.SiLU,reg_tokens=8,dynamic_img_size=True)
        m=timm.create_model("vit_giant_patch14_224",pretrained=False,**cfg)
        fp=hf_hub_download("MahmoodLab/UNI2-h",filename="pytorch_model.bin",local_dir="/mnt/e/whole_body/data/uni_weights/UNI2-h")
        m.load_state_dict(torch.load(fp,map_location="cpu"),strict=True); m.eval().to(DEV); _M[0]=m
    return _M[0]
mean=(0.485,0.456,0.406); std=(0.229,0.224,0.225)
def to_t(p):
    x=torch.from_numpy(p).float().permute(2,0,1)/255.0
    for c in range(3): x[c]=(x[c]-mean[c])/std[c]
    return x

def fetch_wsi(s):
    # HEST WSI 在 wsis/{id}.tif
    for sub in ["wsis","pixel_vis"]:
        try:
            return hf_hub_download(repo_id="MahmoodLab/hest",repo_type="dataset",filename=f"{sub}/{s}.tif",local_dir=DST)
        except Exception: continue
    return None

def grad_of(A):
    def zmean(genes):
        gs=[g for g in genes if g in A.var_names]
        X=A[:,gs].X; X=X.toarray() if hasattr(X,"toarray") else np.asarray(X)
        return ((X-X.mean(0))/(X.std(0)+1e-8)).mean(1)
    return zmean(CORTEX)-zmean(MEDULLA)

# ---------- 抽取每样本: UNI + 梯度 + 坐标 ----------
def process(s):
    fc=os.path.join(FEAT,f"{s}_uni.npy"); gc=os.path.join(FEAT,f"{s}_data.npz")
    if os.path.exists(fc) and os.path.exists(gc):
        d=np.load(gc); return np.load(fc),d["grad"],d["coo"],d["expr"]
    p=hf_hub_download(repo_id="MahmoodLab/hest",repo_type="dataset",filename=f"st/{s}.h5ad",local_dir=DST)
    A=adlib.read_h5ad(p); A.var_names=[str(v) for v in A.var_names]; A.var_names_make_unique()
    raw=A.copy()
    sc.pp.normalize_total(A,target_sum=1e4); sc.pp.log1p(A)
    grad=grad_of(A)
    coo=A.obsm["spatial"].astype(float)
    # 表达 HVG2000
    sc.pp.highly_variable_genes(A,n_top_genes=2000); Asub=A[:,A.var.highly_variable]
    expr=Asub.X.toarray().astype(np.float32) if hasattr(Asub.X,"toarray") else np.asarray(Asub.X,dtype=np.float32)
    # UNI: 下WSI切patch
    meta=json.load(open(hf_hub_download(repo_id="MahmoodLab/hest",repo_type="dataset",filename=f"metadata/{s}.json",local_dir=DST)))
    pxum=meta.get("pixel_size_um_estimated",0.5); half=int((PATCH_UM/pxum)/2)
    wsi=fetch_wsi(s)
    if wsi is None: log(f"  [{s}] WSI下载失败,跳过UNI"); return None,grad,coo,expr
    img=np.array(Image.open(wsi).convert("RGB")); H,W=img.shape[:2]
    model=uni(); tens=[]; keep=np.zeros(len(coo),bool)
    for i,(x,y) in enumerate(coo):   # HEST spatial: [x,y]=[col,row]
        c,r=int(x),int(y)
        if r-half<0 or c-half<0 or r+half>=H or c+half>=W: continue
        tens.append(to_t(cv2.resize(img[r-half:r+half,c-half:c+half],(224,224),interpolation=cv2.INTER_AREA))); keep[i]=True
    feats=[]
    for k in range(0,len(tens),64):
        with torch.no_grad(): feats.append(model(torch.stack(tens[k:k+64]).to(DEV)).cpu().numpy())
    U=np.concatenate(feats,0).astype(np.float32) if feats else np.zeros((0,1536),np.float32)
    grad=grad[keep]; coo=coo[keep]; expr=expr[keep]
    np.save(fc,U); np.savez_compressed(gc,grad=grad,coo=coo,expr=expr)
    del img; log(f"  [{s}] UNI{U.shape} grad{grad.shape} 已缓存")
    return U,grad,coo,expr

log("="*64); log("阶段1: 下载+抽取 8 个健康肾样本"); log("="*64)
DATA={}
for s in SAMPLES:
    try:
        U,g,coo,expr=process(s)
        if U is None or len(U)==0: log(f"  {s} 无UNI,跳过"); continue
        DATA[s]=dict(uni=U,grad=g,coo=coo,expr=expr)
        log(f"  {s}: spots={len(U)}")
    except Exception as e:
        import traceback; log(f"  {s} 失败:",repr(e)[:100])
have=list(DATA.keys()); log("成功样本:",have)
if len(have)<3:
    log("可用样本不足3个,无法跨样本留一,停止"); raise SystemExit

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import balanced_accuracy_score as BA, accuracy_score as AC
import torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import SAGEConv

def proc_fit(X,d=100):
    s_=StandardScaler().fit(X); a=s_.transform(X)
    pc=PCA(min(d,a.shape[1]),random_state=SEED).fit(a) if a.shape[1]>d else None
    return s_,pc
def proc_app(p,X):
    s_,pc=p; a=s_.transform(X); return (pc.transform(a) if pc is not None else a).astype(np.float32)
def knn_edges(xy,k=12):
    nnk=NearestNeighbors(n_neighbors=min(k+1,len(xy))).fit(xy); _,idx=nnk.kneighbors(xy)
    src=np.repeat(np.arange(len(xy)),idx.shape[1]-1); dst=idx[:,1:].reshape(-1)
    return np.vstack([np.concatenate([src,dst]),np.concatenate([dst,src])])

# 三类标签: 皮质(>0.5)/过渡(|.|<=0.5)/髓质(<-0.5)
def to_cls(g): 
    y=np.ones(len(g),int)  # 1=过渡
    y[g>0.5]=2; y[g<-0.5]=0
    return y

# ============ 阶段2: 回归主任务 (跨样本留一) ============
log("\n"+"="*64); log("阶段2: 回归主任务 - 跨样本留一"); log("="*64)
GRADBINS=np.linspace(-2,2,9)  # 误差vs梯度位置
reg_res={k:{"r":[],"mae":[],"transition_mae":[]} for k in ["expr","uni","expr+uni"]}
err_curve={k:[[] for _ in range(len(GRADBINS)-1)] for k in ["expr","expr+uni"]}
for test in have:
    trs=[s for s in have if s!=test]
    Etr=np.vstack([DATA[s]["expr"] for s in trs]); Utr=np.vstack([DATA[s]["uni"] for s in trs])
    gtr=np.concatenate([DATA[s]["grad"] for s in trs])
    pe=proc_fit(Etr); pu=proc_fit(Utr)
    Etr_p=proc_app(pe,Etr); Utr_p=proc_app(pu,Utr)
    Ete=proc_app(pe,DATA[test]["expr"]); Ute=proc_app(pu,DATA[test]["uni"]); gte=DATA[test]["grad"]
    feats={"expr":(Etr_p,Ete),"uni":(Utr_p,Ute),"expr+uni":(np.hstack([Etr_p,Utr_p]),np.hstack([Ete,Ute]))}
    for k,(Xtr,Xte) in feats.items():
        rg=Ridge(alpha=1.0).fit(Xtr,gtr); pred=rg.predict(Xte)
        r=np.corrcoef(pred,gte)[0,1]; mae=np.mean(np.abs(pred-gte))
        tmask=np.abs(gte)<0.5; tmae=np.mean(np.abs(pred-gte)[tmask])
        reg_res[k]["r"].append(r); reg_res[k]["mae"].append(mae); reg_res[k]["transition_mae"].append(tmae)
        if k in("expr","expr+uni"):
            ae=np.abs(pred-gte)
            for b in range(len(GRADBINS)-1):
                m=(gte>=GRADBINS[b])&(gte<GRADBINS[b+1])
                if m.any(): err_curve[k][b].append(ae[m].mean())
    log(f"  留{test}: r(expr+uni)={reg_res['expr+uni']['r'][-1]:.3f} "
        f"过渡区MAE expr={reg_res['expr']['transition_mae'][-1]:.3f} expr+uni={reg_res['expr+uni']['transition_mae'][-1]:.3f}")

print("\n"+"="*70); print("回归主任务: 跨样本留一 (Ridge, 预测皮髓质梯度)"); print("="*70)
print(f"{'feature':12s}{'Pearson r':>14s}{'整体MAE':>12s}{'过渡区MAE':>14s}")
for k in ["expr","uni","expr+uni"]:
    r=np.array(reg_res[k]["r"]); mae=np.array(reg_res[k]["mae"]); tm=np.array(reg_res[k]["transition_mae"])
    print(f"{k:12s}{f'{r.mean():.3f}±{r.std():.3f}':>14s}{f'{mae.mean():.3f}':>12s}{f'{tm.mean():.3f}±{tm.std():.3f}':>14s}")
imp=np.array(reg_res["expr"]["transition_mae"]).mean()-np.array(reg_res["expr+uni"]["transition_mae"]).mean()
print(f"\n>>> 过渡区(|grad|<0.5)误差降低: expr→expr+uni = {imp:+.3f} (正=形态学在梯度区降误差)")
print("\n误差vs梯度位置 (各bin平均MAE, 看中段是否最高且expr+uni降得最多):")
print("  梯度bin: "+" ".join(f"{GRADBINS[i]:+.1f}" for i in range(len(GRADBINS)-1)))
for k in ["expr","expr+uni"]:
    print(f"  {k:9s}: "+" ".join(f"{np.mean(err_curve[k][b]):.3f}" if err_curve[k][b] else "  -  " for b in range(len(GRADBINS)-1)))

# ============ 阶段3: 分类辅任务 + mm-sage图对照 ============
log("\n"+"="*64); log("阶段3: 分类辅任务 + mm-sage图对照"); log("="*64)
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
def train_model(kind,fold,seed,graph="real"):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr=np.hstack([fold["Etr"],fold["Utr"]]).astype(np.float32); ytr=fold["ytr"]; nc=3
    eit=None
    if kind=="sage":
        eis=[];off=0
        for coo in fold["trs_coo"]:
            n=len(coo)
            if graph=="real": e=knn_edges(coo)
            else:
                rng=np.random.default_rng(seed); e=np.vstack([rng.integers(0,n,n*12),rng.integers(0,n,n*12)])
            eis.append(e+off); off+=n
        eit=torch.tensor(np.concatenate(eis,1),dtype=torch.long).to(DEV)
    Xt=torch.tensor(Xtr).to(DEV); yt=torch.tensor(ytr).to(DEV)
    rng=np.random.default_rng(seed); vm=np.zeros(len(ytr),bool); vm[rng.permutation(len(ytr))[:int(0.15*len(ytr))]]=True
    cnt=np.bincount(ytr,minlength=nc).astype(np.float32); cnt[cnt==0]=1
    cw=torch.tensor(cnt.sum()/(nc*cnt),dtype=torch.float32).to(DEV)
    m=Net(kind,Xtr.shape[1],nc).to(DEV); opt=torch.optim.Adam(m.parameters(),lr=0.01,weight_decay=5e-4)
    tm_t=torch.tensor(~vm).to(DEV); best=-1;bs=None;bad=0
    for ep in range(200):
        m.train(); opt.zero_grad(); F.cross_entropy(m(Xt,eit)[tm_t],yt[tm_t],weight=cw).backward(); opt.step()
        m.eval()
        with torch.no_grad(): vp=m(Xt,eit).argmax(1).cpu().numpy()[vm]
        v=BA(ytr[vm],vp)
        if v>best: best=v;bs={k:vv.cpu().clone() for k,vv in m.state_dict().items()};bad=0
        else: bad+=1
        if bad>=30: break
    m.load_state_dict(bs); m.eval()
    ys=[];ps=[];gs=[]
    for b in fold["te"]:
        Xe=np.hstack([b["E"],b["U"]]).astype(np.float32)
        eie=torch.tensor(knn_edges(b["coo"]),dtype=torch.long).to(DEV) if kind=="sage" else None
        with torch.no_grad(): p=m(torch.tensor(Xe).to(DEV),eie).argmax(1).cpu().numpy()
        ys.append(b["y"]);ps.append(p);gs.append(b["grad"])
    return np.concatenate(ys),np.concatenate(ps),np.concatenate(gs)

def build_fold(test):
    trs=[s for s in have if s!=test]
    Etr=np.vstack([DATA[s]["expr"] for s in trs]); Utr=np.vstack([DATA[s]["uni"] for s in trs])
    ytr=to_cls(np.concatenate([DATA[s]["grad"] for s in trs]))
    pe=proc_fit(Etr); pu=proc_fit(Utr)
    te=[]
    for s in [test]:
        te.append(dict(E=proc_app(pe,DATA[s]["expr"]),U=proc_app(pu,DATA[s]["uni"]),
                       y=to_cls(DATA[s]["grad"]),coo=DATA[s]["coo"],grad=DATA[s]["grad"]))
    return dict(Etr=proc_app(pe,Etr),Utr=proc_app(pu,Utr),ytr=ytr,te=te,
                trs_coo=[DATA[s]["coo"] for s in trs])

configs=[("linear",None,None),("mm-mlp","mlp","real"),("mm-sage-real","sage","real"),("mm-sage-shuf","sage","shuf")]
cls_res={c[0]:{"ba":[],"tinc":[]} for c in configs}
for test in have:
    fold=build_fold(test)
    # expr线性基线(过渡区增量参照)
    clf=LogisticRegression(max_iter=2000).fit(fold["Etr"],fold["ytr"])
    b=fold["te"][0]; pbase=clf.predict(b["E"]); ybase=b["y"]; gbase=b["grad"]; tmask=np.abs(gbase)<0.5
    for name,kind,graph in configs:
        if name=="linear":
            clf2=LogisticRegression(max_iter=2000).fit(np.hstack([fold["Etr"],fold["Utr"]]),fold["ytr"])
            p=clf2.predict(np.hstack([b["E"],b["U"]])); y=b["y"]
        else:
            for seed in [0,1]:
                y,p,g=train_model(kind,fold,seed,graph)
            # 只取最后seed(简化); 也可平均
        ba=BA(y,p); tinc=AC(y[tmask],p[tmask])-AC(ybase[tmask],pbase[tmask])
        cls_res[name]["ba"].append(ba); cls_res[name]["tinc"].append(tinc)
    log(f"  留{test} done")

print("\n"+"="*70); print("分类辅任务 + mm-sage图对照 (跨样本留一, 三类: 皮质/过渡/髓质)"); print("="*70)
print(f"{'config':16s}{'balanced_acc':>16s}{'过渡区增量(vs expr)':>22s}")
for name,_,_ in configs:
    ba=np.array(cls_res[name]["ba"]); ti=np.array(cls_res[name]["tinc"])
    print(f"{name:16s}{f'{ba.mean():.3f}±{ba.std():.3f}':>16s}{f'{ti.mean():+.3f}±{ti.std():.3f}':>22s}")
sr=np.array(cls_res["mm-sage-real"]["tinc"]); ss=np.array(cls_res["mm-sage-shuf"]["tinc"])
print(f"\n>>> 真假图图对照(过渡区增量): 真图={sr.mean():+.3f} 假图={ss.mean():+.3f} Δ={sr.mean()-ss.mean():+.3f}")

# 保存
with open(os.path.join(OUT,"39_kidney_results.csv"),"w",newline="") as f:
    w=csv.writer(f); w.writerow(["task","config","metric_mean","metric_std"])
    for k in ["expr","uni","expr+uni"]:
        w.writerow(["reg_transMAE",k,f'{np.mean(reg_res[k]["transition_mae"]):.4f}',f'{np.std(reg_res[k]["transition_mae"]):.4f}'])
    for name,_,_ in configs:
        w.writerow(["cls_bAcc",name,f'{np.mean(cls_res[name]["ba"]):.4f}',f'{np.std(cls_res[name]["ba"]):.4f}'])
print("\n[完成] 39_kidney_results.csv")
