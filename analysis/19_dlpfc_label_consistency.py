"""
补测: DLPFC 分层标签的空间一致性 (用与心脏脚本68完全相同的方法和指标)
目的: 让 DLPFC vs 心脏 的对比严格公平 (同指标: 同类邻居比例/多数票/共识LR-bAcc)
DLPFC 数据加载方式与机制脚本66一致 (meta.csv: barcode, pxl_row, pxl_col, layer_guess_reordered)
"""
import os, glob, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

OUT="/mnt/e/whole_body/outputs"; FEAT=os.path.join(OUT,"dlpfc_uni"); K=15
SUBJECTS={"subj1":["151507","151508","151509","151510"],
          "subj2":["151669","151670","151671","151672"],
          "subj3":["151673","151674","151675","151676"]}
ALL=[s for v in SUBJECTS.values() for s in v]

def majority_acc(yc, nbr):
    out=np.empty(len(yc),dtype=int)
    for i in range(len(yc)):
        out[i]=np.bincount(yc[nbr[i]]).argmax()
    return (out==yc).mean()

print(f"找到DLPFC切片, k={K}\n")
print(f"{'='*82}")
print("DLPFC 分层标签空间一致性 (与心脏脚本68同方法)")
print(f"{'='*82}")

results=[]
for s in ALL:
    mc=os.path.join(FEAT,f"{s}_meta.csv")
    if not os.path.exists(mc):
        continue
    df=pd.read_csv(mc)
    # 标签列(去NaN)
    y=df["layer_guess_reordered"].astype(str).values
    coo=df[["pxl_row","pxl_col"]].values.astype(float)
    # 去掉标签为nan的spot
    keep=~pd.isna(df["layer_guess_reordered"].values)
    y=y[keep]; coo=coo[keep]
    yc=LabelEncoder().fit_transform(y); nc=len(np.unique(yc))

    nn=NearestNeighbors(n_neighbors=K+1).fit(coo); _,idx=nn.kneighbors(coo)
    nbr=idx[:,1:]

    same=float(np.mean([(yc[nbr[i]]==yc[i]).mean() for i in range(len(yc))]))
    maj=majority_acc(yc,nbr)
    oh=np.eye(nc)[yc]; cons=oh[nbr].mean(1)
    try:
        lr=cross_val_score(LogisticRegression(max_iter=1000),cons,yc,cv=3,
                           scoring="balanced_accuracy").mean()
    except Exception:
        lr=float("nan")
    dom=np.bincount(yc).max()/len(yc)
    results.append(dict(slice=s,spots=len(yc),classes=nc,dominant_frac=dom,
                        same_neighbor=same,majority_acc=maj,consensus_lr_bAcc=lr))
    print(f"{s:10s} spots={len(yc):5d} cls={nc:2d} 主导类={dom:.2f} "
          f"同类邻居={same:.3f} 多数票={maj:.3f} 共识LR-bAcc={lr:.3f}")

df=pd.DataFrame(results)
df.to_csv(os.path.join(OUT,"69_dlpfc_label_consistency.csv"),index=False)

print(f"\n{'='*82}")
print("DLPFC 汇总  (同方法, 可直接与心脏对比)")
print(f"{'='*82}")
print(f"  DLPFC 同类邻居比例:  均值={df['same_neighbor'].mean():.3f}  范围[{df['same_neighbor'].min():.3f}, {df['same_neighbor'].max():.3f}]")
print(f"  DLPFC 多数票准确率:  均值={df['majority_acc'].mean():.3f}  范围[{df['majority_acc'].min():.3f}, {df['majority_acc'].max():.3f}]")
print(f"  DLPFC 共识LR-bAcc:   均值={df['consensus_lr_bAcc'].mean():.3f}  范围[{df['consensus_lr_bAcc'].min():.3f}, {df['consensus_lr_bAcc'].max():.3f}]")

# 若心脏结果存在, 直接并排对比
heart_csv=os.path.join(OUT,"68_heart_label_consistency.csv")
if os.path.exists(heart_csv):
    h=pd.read_csv(heart_csv)
    print(f"\n{'='*82}")
    print("公平对比: DLPFC(脑,分层) vs 心脏(cell type)  -- 同指标同方法")
    print(f"{'='*82}")
    print(f"  {'指标':22s} {'DLPFC':>12s} {'心脏':>12s} {'差异':>10s}")
    for col,nm in [("same_neighbor","同类邻居比例"),("majority_acc","多数票准确率"),("consensus_lr_bAcc","共识LR-bAcc")]:
        d=df[col].mean(); ht=h[col].mean()
        print(f"  {nm:22s} {d:12.3f} {ht:12.3f} {d-ht:+10.3f}")
    print("\n  同类邻居比例受各类别频率影响。")
    print("  按类别比例校正的分析见 37_adjusted_homophily.py。")
    print("  这里比较标签的一致性，不估计图模型的预测增益。")
    print("  图增益需以相应图对照实验为准。")

print(f"\n[已存] 69_dlpfc_label_consistency.csv")
