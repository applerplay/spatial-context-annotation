# -*- coding: utf-8 -*-
"""
101. 乳腺病理注释 → mapB 三大类的逐词条核查 (2026-12-01; 只读元数据, 不训练)
78 号 (仓库 31) 的 mapB 按关键词优先级归类: 先 cancer/DCIS/carcinoma → Tumor, 再 lymphocyte/TLS → Immune,
再 stroma/adipose/normal/duct/gland → Stroma/Normal, 其余 → Drop; 伪影/不确定的正则 (DROP) 在归类之后才作用。
本脚本照 78 号的读取方式 (元数据 barcode ∩ 计数矩阵 barcode ∩ in_tissue), 列出每个原始注释词条的点数、
患者、mapB 目标类, 以及词条中是否含坏死 / 伪影 / 不确定等词 (因而按"丢弃这些点"的说法本应排除)。
输出: 101_breast_label_audit.csv、101_breast_label_audit_log.txt (OUT_DIR; 已存在则拒绝)
运行: WU_DIR=<Wu2021_BreastCancer> OUT_DIR=<outputs> python 101_breast_label_audit.py   (只需 pandas)
"""
import os, re, sys, glob, gzip
import pandas as pd
WU = os.environ.get("WU_DIR", "/mnt/e/spatial_diff/dataset/Wu2021_BreastCancer")
OUT = os.environ.get("OUT_DIR", "/mnt/e/whole_body/outputs")
F1, F2 = os.path.join(OUT, "101_breast_label_audit.csv"), os.path.join(OUT, "101_breast_label_audit_log.txt")
if os.path.exists(F1) or os.path.exists(F2): sys.exit("输出已存在, 拒绝覆盖")
IDS = ["1142243F", "1160920F", "CID4290", "CID4465", "CID44971", "CID4535"]
DROP = re.compile(r"artefact|artifact|uncertain|exclude|^drop$|^nan$|^none$|^$", re.I)          # 78 号原样
FLAG = re.compile(r"necro|artefact|artifact|uncertain|exclude", re.I)                              # 本核查关心的词
def mapB(c):                                                                                       # 78 号原样
    c = str(c).lower()
    if "cancer" in c or "dcis" in c or "carcinoma" in c: return "Tumor"
    if "lymphocyte" in c or "tls" in c: return "Immune"
    if "stroma" in c or "adipose" in c or "normal" in c or "duct" in c or "gland" in c: return "Stroma/Normal"
    return "Drop"
def norm_bc(b):
    m = re.search(r"([ACGT]{12,20}-\d+)", str(b)); return m.group(1) if m else str(b)
def opn(fp):
    with open(fp, "rb") as fh: g = fh.read(2) == b"\x1f\x8b"
    return gzip.open(fp, "rt") if g else open(fp, "rt")
allf = [f for f in glob.glob(os.path.join(WU, "**", "*"), recursive=True) if os.path.isfile(f)]
L = []; P = lambda *a: (print(*a), L.append(" ".join(map(str, a))))
rows = []
for sid in IDS:
    fs = [f for f in allf if sid in f]
    meta = [f for f in fs if re.search(r"metadata.*\.csv$", os.path.basename(f), re.I)][0]
    pos = [f for f in fs if re.search(r"tissue_positions.*\.csv$", os.path.basename(f))][0]
    bcf = [f for f in fs if "barcode" in os.path.basename(f).lower()][0]
    md = pd.read_csv(meta); bcre = re.compile(r"[ACGT]{12,20}-\d+")
    bc_col = next((c for c in md.columns if md[c].astype(str).str.contains(bcre).mean() > 0.9), None)
    md.index = [norm_bc(b) for b in (md[bc_col] if bc_col else md.index)]
    col = [c for c in md.columns if re.search(r"classif|annot|patholog|histo", c, re.I)][0]
    pdf = pd.read_csv(pos, header=None)
    if not str(pdf.iloc[0, 1]).strip().lstrip("-").isdigit(): pdf = pd.read_csv(pos)
    pdf = pdf.iloc[:, :2]; pdf.columns = ["bc", "in_tissue"]; pdf.index = pdf.bc.map(norm_bc)
    with opn(bcf) as fh: bcs = {norm_bc(l.strip().split("\t")[0]) for l in fh if l.strip()}
    common = [b for b in md.index if b in bcs and b in pdf.index and pdf.loc[b, "in_tissue"] == 1]
    lab = md.loc[common, col].astype(str).str.strip()
    for s, n in lab.value_counts().items():
        rows.append(dict(patient=sid, annotation=s, n_spots=int(n), mapB=mapB(s),
                         mapB_kept=mapB(s) != "Drop" and not DROP.search(mapB(s)), raw_dropped_by_regex=bool(DROP.search(s)),
                         flagged_term=bool(FLAG.search(s))))
    P(f"{sid}: 注释列 {col}; 组织内且有计数的点 {len(common)}")
A = pd.DataFrame(rows); A.to_csv(F1, index=False)
G = A.groupby(["annotation", "mapB"]).agg(n_spots=("n_spots", "sum"), patients=("patient", "nunique"),
                                          flagged=("flagged_term", "first")).reset_index().sort_values("n_spots", ascending=False)
P("\n全部词条 (按点数):"); P(G.to_string(index=False))
f = A[A.flagged_term]
P(f"\n含坏死/伪影/不确定等词的词条: {f.annotation.nunique()} 个, 共 {f.n_spots.sum()} 点; 其中被 mapB 归入三大类的 {f[f.mapB != 'Drop'].n_spots.sum()} 点:")
P(f[f.mapB != "Drop"].groupby(["annotation", "mapB"]).n_spots.sum().to_string() if (f.mapB != "Drop").any() else "  (无)")
mix = A[A.annotation.str.contains(r"cancer|dcis|carcinoma", case=False) & A.annotation.str.contains(r"lymphocyte|tls", case=False)]
P(f"\n同时含肿瘤词与淋巴细胞/TLS 词 (归 Tumor) 的词条: {mix.annotation.nunique()} 个, 共 {mix.n_spots.sum()} 点")
open(F2, "w", encoding="utf-8").write("\n".join(L) + "\n")
