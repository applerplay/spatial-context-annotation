# -*- coding: utf-8 -*-
"""全盲队列的读取 (协议 16 第 4 节第 1 步: 看过文件格式与标签计数之后写; 只负责读取, 类别规则在 cohorts.class_rule)。
返回 (切片列表, k); 切片含 X=原始计数 csr, xy, y=原始标签, tot=总计数, unit, name。"""
import os, glob, numpy as np, pandas as pd, scipy.sparse as sp
from cohorts import SD, common_genes


def load_her2():
    """Andersson 2021, github.com/almaan/her2st @85df7411。每位患者一张病理标注切片 (A1..F1, G2, H1);
    标签文件另有 J1, 仓库中没有它的计数矩阵, 不属于论文的 36 张切片, 不用。坐标 = 标签文件的阵列坐标 x, y。"""
    D = f"{SD}/her2st/data"; R, I = [], []
    for f in sorted(glob.glob(f"{D}/ST-pat/lbl/*_labeled_coordinates.tsv")):
        s = os.path.basename(f).split("_")[0]; c = f"{D}/ST-cnts/{s}.tsv.gz"
        if not os.path.exists(c): continue
        t = pd.read_csv(f, sep="\t").dropna(subset=["x", "y"]); t.index = [f"{int(np.rint(a))}x{int(np.rint(b))}" for a, b in zip(t.x, t.y)]; assert t.index.is_unique
        M = pd.read_csv(c, sep="\t", index_col=0); b = [i for i in M.index if i in t.index]; M = M.loc[b]; t = t.loc[b]
        R.append((sp.csr_matrix(M.values.astype(np.float32)), list(M.columns))); I.append((s, t[["x", "y"]].values.astype(float), t.label.astype(str).values, M.values.sum(1)))
    assert len(I) == 8, len(I)
    Xs, _ = common_genes(R)
    return [dict(X=X, xy=xy, y=y, tot=tot, unit=s[0], name=s) for X, (s, xy, y, tot) in zip(Xs, I)], 8
