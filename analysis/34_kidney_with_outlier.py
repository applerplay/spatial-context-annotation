# 40b = 40_kidney_clean_rerun.py + 敏感性开关: INCLUDE_568=1 时把离群切片 NCBI568 也纳入
import os, warnings, csv
import numpy as np
warnings.filterwarnings("ignore")
def log(*a): print(*a, flush=True)
OUT="/mnt/e/whole_body/outputs"; FEAT=os.path.join(OUT,"kidney_uni")
ALL=["NCBI712","NCBI713","NCBI714","NCBI711","NCBI710","NCBI709","NCBI599","NCBI568"]
SEED=42

# 载入缓存
DATA={}
for s in ALL:
    fc=os.path.join(FEAT,f"{s}_uni.npy"); gc=os.path.join(FEAT,f"{s}_data.npz")
    if os.path.exists(fc) and os.path.exists(gc):
        d=np.load(gc); DATA[s]=dict(uni=np.load(fc),grad=d["grad"],coo=d["coo"],expr=d["expr"])

print("="*68); print("[1] 重复样本排查: 两两UNI均值向量 + 梯度分布相似度"); print("="*68)
keys=list(DATA.keys())
# 用每样本UNI特征均值向量 + 梯度直方图 比相似度
def signature(s):
    u=DATA[s]["uni"].mean(0); g=DATA[s]["grad"]
    h,_=np.histogram(g,bins=20,range=(-3,3),density=True)
    return u,h
for i in range(len(keys)):
    for j in range(i+1,len(keys)):
        ui,hi=signature(keys[i]); uj,hj=signature(keys[j])
        cu=np.dot(ui,uj)/(np.linalg.norm(ui)*np.linalg.norm(uj)+1e-9)
        ch=np.dot(hi,hj)/(np.linalg.norm(hi)*np.linalg.norm(hj)+1e-9)
        n_i,n_j=len(DATA[keys[i]]["grad"]),len(DATA[keys[j]]["grad"])
        flag=""
        if cu>0.999 and ch>0.999: flag="  <<<< 高度疑似重复!"
        elif cu>0.99: flag="  <可疑"
        if flag or (n_i==n_j and abs(cu)>0.98):
            log(f"  {keys[i]}(n={n_i}) vs {keys[j]}(n={n_j}): UNI均值cos={cu:.4f} 梯度分布cos={ch:.4f}{flag}")

print("\n"+"="*68); print("[2] 各样本质量画像"); print("="*68)
for s in keys:
    g=DATA[s]["grad"]; e=DATA[s]["expr"]
    log(f"  {s}: spots={len(g):4d}  grad[{g.min():+.1f},{g.max():+.1f}] std={g.std():.2f}  "
        f"过渡区占比={np.mean(np.abs(g)<0.5):.2f}  表达均值={e.mean():.3f} 表达稀疏度={(e==0).mean():.2f}")

# 确定干净集: 去掉确认重复的(保留一个) + 离群的NCBI568
# 先自动检测重复对
dup_to_drop=set()
for i in range(len(keys)):
    for j in range(i+1,len(keys)):
        ui,hi=signature(keys[i]); uj,hj=signature(keys[j])
        cu=np.dot(ui,uj)/(np.linalg.norm(ui)*np.linalg.norm(uj)+1e-9)
        if cu>0.999 and len(DATA[keys[i]]["grad"])==len(DATA[keys[j]]["grad"]):
            dup_to_drop.add(keys[j])  # 丢后一个
# NCBI568 离群判定: 梯度std或过渡MAE异常
CLEAN=[s for s in keys if s not in dup_to_drop and (s!="NCBI568" or os.environ.get("INCLUDE_568")=="1")]
log(f"\n  自动检测重复待删: {dup_to_drop if dup_to_drop else '无'}")
log(f"  额外排除离群: NCBI568")
log(f"  >>> 干净样本集({len(CLEAN)}): {CLEAN}")
if len(CLEAN)<3:
    log("  干净样本不足3个,无法留一"); raise SystemExit

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import balanced_accuracy_score as BA, accuracy_score as AC
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import SAGEConv
DEV="cuda" if torch.cuda.is_available() else "cpu"
def pf(X,d=100):
    s_=StandardScaler().fit(X); a=s_.transform(X)
    pc=PCA(min(d,a.shape[1]),random_state=SEED).fit(a) if a.shape[1]>d else None
    return s_,pc
def pa(p,X):
    s_,pc=p; a=s_.transform(X); return (pc.transform(a) if pc is not None else a).astype(np.float32)
def knn_edges(xy,k=12):
    nnk=NearestNeighbors(n_neighbors=min(k+1,len(xy))).fit(xy); _,idx=nnk.kneighbors(xy)
    src=np.repeat(np.arange(len(xy)),idx.shape[1]-1); dst=idx[:,1:].reshape(-1)
    return np.vstack([np.concatenate([src,dst]),np.concatenate([dst,src])])
def to_cls(g):
    y=np.ones(len(g),int); y[g>0.5]=2; y[g<-0.5]=0; return y

print("\n"+"="*68); print("[3] 干净集回归主任务 (跨样本留一)"); print("="*68)
GB=np.linspace(-2,2,9)
reg={k:{"r":[],"tmae":[]} for k in ["expr","uni","expr+uni"]}
curve={k:[[] for _ in range(len(GB)-1)] for k in ["expr","expr+uni"]}
for test in CLEAN:
    trs=[s for s in CLEAN if s!=test]
    Etr=np.vstack([DATA[s]["expr"] for s in trs]); Utr=np.vstack([DATA[s]["uni"] for s in trs])
    gtr=np.concatenate([DATA[s]["grad"] for s in trs])
    pe=pf(Etr); pu=pf(Utr); Etr_p=pa(pe,Etr); Utr_p=pa(pu,Utr)
    Ete=pa(pe,DATA[test]["expr"]); Ute=pa(pu,DATA[test]["uni"]); gte=DATA[test]["grad"]
    F_={"expr":(Etr_p,Ete),"uni":(Utr_p,Ute),"expr+uni":(np.hstack([Etr_p,Utr_p]),np.hstack([Ete,Ute]))}
    for k,(Xtr,Xte) in F_.items():
        pr=Ridge(alpha=1.0).fit(Xtr,gtr).predict(Xte)
        reg[k]["r"].append(np.corrcoef(pr,gte)[0,1])
        tm=np.abs(gte)<0.5; reg[k]["tmae"].append(np.mean(np.abs(pr-gte)[tm]))
        if k in("expr","expr+uni"):
            ae=np.abs(pr-gte)
            for b in range(len(GB)-1):
                m=(gte>=GB[b])&(gte<GB[b+1])
                if m.any(): curve[k][b].append(ae[m].mean())
print(f"{'feat':12s}{'Pearson r':>14s}{'过渡区MAE':>14s}")
for k in ["expr","uni","expr+uni"]:
    r=np.array(reg[k]["r"]); t=np.array(reg[k]["tmae"])
    print(f"{k:12s}{f'{r.mean():.3f}±{r.std():.3f}':>14s}{f'{t.mean():.3f}±{t.std():.3f}':>14s}")
imp=np.mean(reg["expr"]["tmae"])-np.mean(reg["expr+uni"]["tmae"])
print(f"\n>>> 过渡区误差降低 expr->expr+uni = {imp:+.3f}")
print("误差vs梯度位置:")
print("  bin: "+" ".join(f"{GB[i]:+.1f}" for i in range(len(GB)-1)))
for k in ["expr","expr+uni"]:
    print(f"  {k:9s}: "+" ".join(f"{np.mean(curve[k][b]):.3f}" if curve[k][b] else "  -  " for b in range(len(GB)-1)))

print("\n"+"="*68); print("[4] 干净集分类+图对照"); print("="*68)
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
def run(kind,fold,seed,graph="real"):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr=np.hstack([fold["Etr"],fold["Utr"]]).astype(np.float32); ytr=fold["ytr"]; nc=3; eit=None
    if kind=="sage":
        eis=[];off=0
        for coo in fold["trs_coo"]:
            n=len(coo)
            e=knn_edges(coo) if graph=="real" else np.vstack([np.random.randint(0,n,n*12),np.random.randint(0,n,n*12)])
            eis.append(e+off); off+=n
        eit=torch.tensor(np.concatenate(eis,1),dtype=torch.long).to(DEV)
    Xt=torch.tensor(Xtr).to(DEV); yt=torch.tensor(ytr).to(DEV)
    rng=np.random.default_rng(seed); vm=np.zeros(len(ytr),bool); vm[rng.permutation(len(ytr))[:int(0.15*len(ytr))]]=True
    cnt=np.bincount(ytr,minlength=nc).astype(np.float32); cnt[cnt==0]=1
    cw=torch.tensor(cnt.sum()/(nc*cnt),dtype=torch.float32).to(DEV); tm_t=torch.tensor(~vm).to(DEV)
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
    b=fold["te"]; Xe=np.hstack([b["E"],b["U"]]).astype(np.float32)
    eie=torch.tensor(knn_edges(b["coo"]),dtype=torch.long).to(DEV) if kind=="sage" else None
    with torch.no_grad(): p=m(torch.tensor(Xe).to(DEV),eie).argmax(1).cpu().numpy()
    return b["y"],p,b["grad"]
def build(test):
    trs=[s for s in CLEAN if s!=test]
    Etr=np.vstack([DATA[s]["expr"] for s in trs]); Utr=np.vstack([DATA[s]["uni"] for s in trs])
    ytr=to_cls(np.concatenate([DATA[s]["grad"] for s in trs])); pe=pf(Etr); pu=pf(Utr)
    return dict(Etr=pa(pe,Etr),Utr=pa(pu,Utr),ytr=ytr,trs_coo=[DATA[s]["coo"] for s in trs],
                te=dict(E=pa(pe,DATA[test]["expr"]),U=pa(pu,DATA[test]["uni"]),y=to_cls(DATA[test]["grad"]),
                        coo=DATA[test]["coo"],grad=DATA[test]["grad"]))
cfgs=[("linear",None,None),("mm-mlp","mlp","real"),("mm-sage-real","sage","real"),("mm-sage-shuf","sage","shuf")]
res={c[0]:{"ba":[],"ti":[]} for c in cfgs}
for test in CLEAN:
    fold=build(test); clf=LogisticRegression(max_iter=2000).fit(fold["Etr"],fold["ytr"])
    b=fold["te"]; pbase=clf.predict(b["E"]); tm=np.abs(b["grad"])<0.5
    for name,kind,graph in cfgs:
        if name=="linear":
            c2=LogisticRegression(max_iter=2000).fit(np.hstack([fold["Etr"],fold["Utr"]]),fold["ytr"])
            p=c2.predict(np.hstack([b["E"],b["U"]])); y=b["y"]
        else:
            y,p,g=run(kind,fold,0,graph)
        res[name]["ba"].append(BA(y,p)); res[name]["ti"].append(AC(y[tm],p[tm])-AC(b["y"][tm],pbase[tm]))
print(f"{'config':16s}{'bAcc':>16s}{'过渡区增量':>18s}")
for name,_,_ in cfgs:
    ba=np.array(res[name]["ba"]); ti=np.array(res[name]["ti"])
    print(f"{name:16s}{f'{ba.mean():.3f}±{ba.std():.3f}':>16s}{f'{ti.mean():+.3f}±{ti.std():.3f}':>18s}")
sr=np.mean(res["mm-sage-real"]["ti"]); ss=np.mean(res["mm-sage-shuf"]["ti"])
print(f"\n>>> 真假图Δ={sr-ss:+.3f}")
print(f"\n[汇总] 本次纳入集: 过渡区回归增量={imp:+.3f}, 分类真假图Δ={sr-ss:+.3f}")
print("  结果仅适用于本次纳入的切片及表达定义的指标。")
print("  可与另一纳入方案比较。差异本身不能确定样本质量问题。")
