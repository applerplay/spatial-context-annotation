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


def load_crc():
    """Valdeolivas 2024, Zenodo 7760264 (CC BY 4.0): 7 位患者 14 张 Visium。标签 = 病理医生逐点注释 (第 2 列, 列名各文件不同), 拼写不作任何更正;
    坐标 = 全分辨率图像像素 (行, 列)。"""
    import scipy.io as sio
    from cohorts import _text
    D = f"{SD}/crc_valdeolivas"; R, I = [], []
    for f in sorted(glob.glob(f"{D}/Pathology_SpotAnnotations/Pathology_SpotAnnotations/*.csv")):
        s = os.path.basename(f)[len("Pathologist_Annotations_"):-4]; d = f"{D}/{s}/{s}"; m = f"{d}/filtered_feature_bc_matrix"
        with _text(f"{m}/barcodes.tsv.gz") as fh: bc = [l.strip() for l in fh if l.strip()]
        with _text(f"{m}/features.tsv.gz") as fh: g = [l.rstrip("\n").split("\t")[1] for l in fh if l.strip()]
        with _text(f"{m}/matrix.mtx.gz") as fh: M = sio.mmread(fh).T.tocsr().astype(np.float32)
        assert M.shape == (len(bc), len(g))
        t = pd.read_csv(f).set_index("Barcode"); p = pd.read_csv(f"{d}/spatial/tissue_positions_list.csv", header=None, index_col=0); assert t.index.is_unique and set(bc) == set(t.index)
        R.append((M, g)); I.append((s, p.loc[bc, [4, 5]].values.astype(float), t.loc[bc].iloc[:, 0].astype(str).values, np.asarray(M.sum(1)).ravel()))
    assert len(I) == 14, len(I)
    Xs, _ = common_genes(R)
    return [dict(X=X, xy=xy, y=y, tot=tot, unit=s.split("_")[1], name=s) for X, (s, xy, y, tot) in zip(Xs, I)], 15
