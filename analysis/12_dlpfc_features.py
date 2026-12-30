# -*- coding: utf-8 -*-
"""
12_dlpfc_features.py — per-spot image features for the 12 DLPFC sections
(UNI2-h CLS features and RGB colour histograms), consolidated for the code release.

Provenance. The feature files used in the manuscript (outputs/dlpfc_uni/) were written by
the extraction functions of four working scripts (15, 16, 24 copied unchanged to analysis/provenance/;
the load_rgb() of 42 is identical in analysis/15_dlpfc_supervised_baselines.py, original 42b):
    15_dlpfc_uni_feasibility.py   build_uni / patch loop   -> 151507 (2026-06-12)
    16_dlpfc_loocv.py             extract_slice()          -> 151508-151510 (2026-06-12)
    24_dlpfc_allsubj_multimodal.py extract()               -> 151669-151676 (2026-06-13)
    42_baselines_supervised.py    load_rgb()               -> <section>_rgbhist.npy, all 12 (2026-06-16)
The patch loop, model settings and normalisation below are copied from those functions
(identical in 15, 16 and 24); only paths, the section list and the VERIFY mode were added.
15_dlpfc_supervised_baselines.py (original 42b) contains the same load_rgb() and recreates a
missing rgbhist file on its own.

Per section:
  * spots: tissue_positions_list.csv joined with metadata.tsv; in_tissue == 1 and
    layer_guess_reordered not missing;
  * patch: 128 x 128 px of spatial/full_image.tif centred on (pxl_row, pxl_col); spots whose
    patch crosses the image border are dropped (they are absent from <section>_meta.csv);
  * UNI2-h: cv2.resize to 224 x 224 (INTER_AREA), /255, ImageNet mean/std, timm
    vit_giant_patch14_224 with the UNI2-h settings, weights MahmoodLab/UNI2-h
    (strict=True), batch 64, float32 -> 1536-d;
  * RGB histogram: 8 bins x 3 channels of the same 128-px window (clipped at the border),
    normalised to sum 1 -> 24-d.
Writes <section>_meta.csv, <section>_uni.npy, <section>_rgbhist.npy.

Differences from the original files: the 151507 meta file written by 15 also carries the
spatialLIBD columns imagerow / imagecol, which no later script reads; this script writes the
columns of 16 and 24 only.

Note: analysis/uni_extract.py (used by 14_dlpfc_multimodal_fusion.py and 31_breast_external.py)
is a separate implementation (PIL crops, white padding at the border, float16 autocast); it was
not used for the DLPFC feature files.

Environment variables:
  DLPFC_DIR   spatialLIBD sections   (default /mnt/e/spatial_diff/dataset/DLPFC)
  OUT_DIR     project outputs        (default /mnt/e/whole_body/outputs)
  FEAT_DIR    feature folder         (default $OUT_DIR/dlpfc_uni)
  UNI_DIR     local copy of UNI2-h   (default /mnt/e/whole_body/data/uni_weights/UNI2-h;
              downloaded from the gated Hugging Face repo MahmoodLab/UNI2-h if absent)
  SAMPLES     comma-separated subset (default: all 12)
  VERIFY=1    write to $OUT_DIR/dlpfc_uni_verify instead and compare with $FEAT_DIR
              and write a summary table to $OUT_DIR/dlpfc_features_verify.csv
              (barcodes, labels and coordinates must match exactly; UNI features are
              compared by max |diff| and cosine similarity, since GPU inference is not
              bit-for-bit deterministic; RGB histograms should match exactly)
Existing files are never overwritten: a section whose files exist is skipped (loaded).
Environment: spatial_diff (needs torch, timm, tifffile, opencv-python, huggingface_hub).
"""
import os, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)

DLPFC=os.environ.get("DLPFC_DIR","/mnt/e/spatial_diff/dataset/DLPFC")
OUT=os.environ.get("OUT_DIR","/mnt/e/whole_body/outputs")
REF=os.environ.get("FEAT_DIR",os.path.join(OUT,"dlpfc_uni"))
UNI_DIR=os.environ.get("UNI_DIR","/mnt/e/whole_body/data/uni_weights/UNI2-h")
VERIFY=os.environ.get("VERIFY","0")=="1"
FEAT=os.path.join(OUT,"dlpfc_uni_verify") if VERIFY else REF
os.makedirs(FEAT,exist_ok=True)
SUBJECTS={"subj1":["151507","151508","151509","151510"],
          "subj2":["151669","151670","151671","151672"],
          "subj3":["151673","151674","151675","151676"]}
ALL=[s for v in SUBJECTS.values() for s in v]
if os.environ.get("SAMPLES"): ALL=[s.strip() for s in os.environ["SAMPLES"].split(",") if s.strip()]
PATCH=128
import torch, timm, tifffile, cv2
from huggingface_hub import hf_hub_download
DEV="cuda" if torch.cuda.is_available() else "cpu"; half=PATCH//2
log("device",DEV,"| output",FEAT,"| VERIFY" if VERIFY else "")

# ---------------- UNI (as in 15 / 16 / 24) ----------------
_M=[None]
def uni():
    if _M[0] is None:
        cfg=dict(img_size=224,patch_size=14,depth=24,num_heads=24,init_values=1e-5,
                 embed_dim=1536,mlp_ratio=2.66667*2,num_classes=0,no_embed_class=True,
                 mlp_layer=timm.layers.SwiGLUPacked,act_layer=torch.nn.SiLU,reg_tokens=8,dynamic_img_size=True)
        m=timm.create_model("vit_giant_patch14_224",pretrained=False,**cfg)
        fp=hf_hub_download("MahmoodLab/UNI2-h",filename="pytorch_model.bin",local_dir=UNI_DIR)
        m.load_state_dict(torch.load(fp,map_location="cpu"),strict=True); m.eval().to(DEV); _M[0]=m
    return _M[0]
mean=(0.485,0.456,0.406); std=(0.229,0.224,0.225)
def to_t(p):
    x=torch.from_numpy(p).float().permute(2,0,1)/255.0
    for c in range(3): x[c]=(x[c]-mean[c])/std[c]
    return x

# ---------------- UNI features (extract() of 24) ----------------
def extract(sample):
    fc=os.path.join(FEAT,f"{sample}_uni.npy"); mc=os.path.join(FEAT,f"{sample}_meta.csv")
    if os.path.exists(fc) and os.path.exists(mc):
        log(f"  [{sample}] exists, loaded"); return pd.read_csv(mc), np.load(fc)
    sdir=os.path.join(DLPFC,sample)
    need=["metadata.tsv",os.path.join("spatial","tissue_positions_list.csv"),
          os.path.join("spatial","full_image.tif")]
    if not all(os.path.exists(os.path.join(sdir,n)) for n in need):
        log(f"  [{sample}] input files missing, skipped"); return None,None
    md=pd.read_csv(os.path.join(sdir,"metadata.tsv"),sep="\t")
    if "layer_guess_reordered" not in md.columns:
        log(f"  [{sample}] no layer_guess_reordered column, skipped"); return None,None
    mk=md["barcode"] if "barcode" in md.columns else md.iloc[:,0]
    md=md.assign(barcode=mk.astype(str))
    pos=pd.read_csv(os.path.join(sdir,"spatial","tissue_positions_list.csv"),header=None)
    pos.columns=["barcode","in_tissue","array_row","array_col","pxl_row","pxl_col"]; pos["barcode"]=pos["barcode"].astype(str)
    df=pos.merge(md[["barcode","layer_guess_reordered"]],on="barcode",how="inner")
    df=df[(df["in_tissue"]==1)&df["layer_guess_reordered"].notna()].reset_index(drop=True)
    img=tifffile.imread(os.path.join(sdir,"spatial","full_image.tif")); H,W=img.shape[:2]
    model=uni(); rows=df[["pxl_row","pxl_col"]].values.astype(int); keep=np.zeros(len(rows),bool); tens=[]
    for i,(r,c) in enumerate(rows):
        if r-half<0 or c-half<0 or r+half>=H or c+half>=W: continue
        p=cv2.resize(img[r-half:r+half,c-half:c+half,:3],(224,224),interpolation=cv2.INTER_AREA)
        tens.append(to_t(p)); keep[i]=True
    feats=[]; bs=64
    for s in range(0,len(tens),bs):
        with torch.no_grad(): feats.append(model(torch.stack(tens[s:s+bs]).to(DEV)).cpu().numpy())
    U=np.concatenate(feats,0).astype(np.float32); df=df[keep].reset_index(drop=True)
    np.save(fc,U); df.to_csv(mc,index=False); del img
    log(f"  [{sample}] UNI {U.shape} saved ({int((~keep).sum())} border spots dropped)"); return df,U

# ---------------- RGB histogram (load_rgb() of 42 / 42b) ----------------
def load_rgb(sample):
    rc=os.path.join(FEAT,f"{sample}_rgbhist.npy")
    if os.path.exists(rc): return np.load(rc)
    meta=pd.read_csv(os.path.join(FEAT,f"{sample}_meta.csv"))
    img=tifffile.imread(os.path.join(DLPFC,sample,"spatial","full_image.tif")); H,W=img.shape[:2]
    coo=meta[["pxl_row","pxl_col"]].values.astype(int); feats=[]
    for r,c in coo:
        r,c=int(r),int(c)
        r0,r1=max(0,r-half),min(H,r+half); c0,c1=max(0,c-half),min(W,c+half)
        p=img[r0:r1,c0:c1,:3]
        h=np.concatenate([np.histogram(p[:,:,k],bins=8,range=(0,256),density=False)[0] for k in range(3)]).astype(np.float32)
        h=h/(h.sum()+1e-8); feats.append(h)
    R=np.stack(feats).astype(np.float32); np.save(rc,R); del img
    log(f"  [{sample}] RGB histogram {R.shape} saved"); return R

# ---------------- run ----------------
rows=[]
for s in ALL:
    df,U=extract(s)
    if df is None: continue
    R=load_rgb(s)
    row=dict(section=s,spots=len(df),uni_dim=U.shape[1],rgb_dim=R.shape[1])
    if VERIFY:
        rm=pd.read_csv(os.path.join(REF,f"{s}_meta.csv")); ru=np.load(os.path.join(REF,f"{s}_uni.npy"))
        rr=np.load(os.path.join(REF,f"{s}_rgbhist.npy"))
        cols=["barcode","in_tissue","array_row","array_col","pxl_row","pxl_col","layer_guess_reordered"]
        same_meta=len(rm)==len(df) and all((rm[c].astype(str).values==df[c].astype(str).values).all() for c in cols)
        row.update(ref_spots=len(rm),meta_identical=bool(same_meta))
        if same_meta:
            cos=(U*ru).sum(1)/(np.linalg.norm(U,axis=1)*np.linalg.norm(ru,axis=1)+1e-12)
            row.update(uni_max_abs_diff=float(np.abs(U-ru).max()),uni_cos_min=float(cos.min()),
                       uni_cos_mean=float(cos.mean()),rgb_max_abs_diff=float(np.abs(R-rr).max()))
    rows.append(row); log(row)
tab=pd.DataFrame(rows); print(tab.to_string(index=False))
if VERIFY:
    fo=os.path.join(OUT,"dlpfc_features_verify.csv")
    if os.path.exists(fo): fo=fo.replace(".csv",f"_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    tab.to_csv(fo,index=False); log("written",fo)
