"""
验证: Kuppe心脏 cell_type 标签的空间一致性 是否低于 DLPFC 分层标签
方法与DLPFC机制脚本(66)的H1完全一致: k=15邻域共识 + LR-3fold-bAcc
本脚本计算标签空间一致性。图模型的增益需由单独的图对照分析估计。
"""
import os, glob, warnings
import numpy as np
warnings.filterwarnings("ignore")
import scanpy as sc
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

KD="/mnt/e/spatial_diff/dataset/kuppe_heart"; OUT="/mnt/e/whole_body/outputs"; K=15
files=sorted(glob.glob(f"{KD}/*.h5ad"))
print(f"找到{len(files)}个心脏切片, k={K}\n")
print(f"{'='*78}")
print("心脏标签空间一致性")
print(f"{'='*78}")

def majority_acc(yc, nbr):
    # 邻域多数票 == 中心标签 的比例(直观指标)
    out=np.empty(len(yc),dtype=int)
    for i in range(len(yc)):
        vals=yc[nbr[i]]
        out[i]=np.bincount(vals).argmax()
    return (out==yc).mean()

results=[]
for f in files:
    ad=sc.read_h5ad(f); name=os.path.basename(f).replace(".h5ad","")
    coo=np.asarray(ad.obsm["X_spatial"],dtype=float)
    y=ad.obs["cell_type_original"].astype(str).values
    yc=LabelEncoder().fit_transform(y); nc=len(np.unique(yc))

    nn=NearestNeighbors(n_neighbors=K+1).fit(coo); _,idx=nn.kneighbors(coo)
    nbr=idx[:,1:]  # 去自己

    # 指标1: 同类邻居比例(标签成片程度)
    same=float(np.mean([(yc[nbr[i]]==yc[i]).mean() for i in range(len(yc))]))
    # 指标2: 多数票准确率
    maj=majority_acc(yc,nbr)
    # 指标3: 与DLPFC一致 - 邻域标签分布(one-hot均值)做特征, LR-3fold-bAcc预测中心标签
    oh=np.eye(nc)[yc]
    cons=oh[nbr].mean(1)
    try:
        lr=cross_val_score(LogisticRegression(max_iter=1000),cons,yc,cv=3,
                           scoring="balanced_accuracy").mean()
    except Exception as e:
        lr=float("nan")
    # 主导类占比(衡量不平衡)
    dom=np.bincount(yc).max()/len(yc)
    results.append(dict(slice=name,spots=len(yc),classes=nc,dominant_frac=dom,
                        same_neighbor=same,majority_acc=maj,consensus_lr_bAcc=lr))
    print(f"{name:22s} spots={len(yc):5d} cls={nc:2d} 主导类={dom:.2f} "
          f"同类邻居={same:.3f} 多数票={maj:.3f} 共识LR-bAcc={lr:.3f}")

import pandas as pd
df=pd.DataFrame(results)
df.to_csv(os.path.join(OUT,"68_heart_label_consistency.csv"),index=False)

print(f"\n{'='*78}")
print("汇总对比")
print(f"{'='*78}")
print(f"  心脏 同类邻居比例:   均值={df['same_neighbor'].mean():.3f}  范围[{df['same_neighbor'].min():.3f}, {df['same_neighbor'].max():.3f}]")
print(f"  心脏 多数票准确率:   均值={df['majority_acc'].mean():.3f}  范围[{df['majority_acc'].min():.3f}, {df['majority_acc'].max():.3f}]")
print(f"  心脏 共识LR-bAcc:    均值={df['consensus_lr_bAcc'].mean():.3f}  范围[{df['consensus_lr_bAcc'].min():.3f}, {df['consensus_lr_bAcc'].max():.3f}]")
print("\n  DLPFC 的对应指标见 69_dlpfc_label_consistency.csv。")
print("  多数票准确率与逻辑回归平衡准确率的定义不同。")
print("  标签一致性不能单独判定图模型的预测增益。")
print(f"\n[已存] 68_heart_label_consistency.csv")
