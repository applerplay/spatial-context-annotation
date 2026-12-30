import os, json, glob, tarfile, time, urllib.request, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]",*a,flush=True)
def hr(n):
    n=float(n)
    for u in ["B","KB","MB","GB","TB"]:
        if n<1024: return f"{n:.1f}{u}"
        n/=1024
    return f"{n:.1f}PB"
DST="/mnt/e/spatial_diff/dataset/Wu2021_BreastCancer"; os.makedirs(DST,exist_ok=True)

# ---------- 拉清单 ----------
log("拉取 Zenodo record 4739739 清单 ...")
req=urllib.request.Request("https://zenodo.org/api/records/4739739",headers={"User-Agent":"curl/8.0"})
meta=json.load(urllib.request.urlopen(req,timeout=60))
files={f["key"]:f for f in meta["files"]}
for k,v in files.items(): print(f"   {hr(v['size']):>10}  {k}")

# ---------- 下载(跳过已存在; images.pdf 可选跳过省时) ----------
WANT=["metadata.tar.gz","spatial.tar.gz","filtered_count_matrices.tar.gz"]  # 先下核心三件; raw/pdf 暂不需要
for k in WANT:
    if k not in files: log(f"  !! 清单无 {k}"); continue
    out=os.path.join(DST,k)
    if os.path.exists(out) and os.path.getsize(out)==files[k]["size"]:
        log(f"  已存在 {k}"); continue
    url=files[k]["links"]["self"]; log(f"  下载 {k} ({hr(files[k]['size'])}) ...")
    urllib.request.urlretrieve(url,out)
    log(f"  完成 {k}")

# ---------- 解压 ----------
for k in WANT:
    out=os.path.join(DST,k)
    if not os.path.exists(out): continue
    exdir=os.path.join(DST,k.replace(".tar.gz",""))
    if os.path.exists(exdir): continue
    log(f"  解压 {k} ...")
    with tarfile.open(out) as t: t.extractall(DST)

print("\n"+"="*66); print("[1] 解压后目录结构"); print("="*66)
for root,dirs,fs in os.walk(DST):
    d=root[len(DST):].count(os.sep)
    if d>2: continue
    for f in sorted(fs)[:40]:
        if f.endswith(".tar.gz"): continue
        p=os.path.join(root,f)
        try: print(f"   {hr(os.path.getsize(p)):>10}  {p[len(DST)+1:]}")
        except: pass

print("\n"+"="*66); print("[2] 病理标注体系 (metadata)"); print("="*66)
metas=glob.glob(os.path.join(DST,"**","*.csv"),recursive=True)+glob.glob(os.path.join(DST,"**","metadata","*"),recursive=True)
metas=[m for m in metas if os.path.isfile(m)]
log("metadata 文件数:",len(metas))
anncol_found=False
for m in metas[:12]:
    try:
        df=pd.read_csv(m,sep=None,engine="python",nrows=5)
        cols=list(df.columns)
        anncols=[c for c in cols if any(k in c.lower() for k in ["class","region","annot","patho","label","type"])]
        if anncols:
            full=pd.read_csv(m,sep=None,engine="python")
            print(f"\n   {os.path.basename(m)}  ({len(full)} spots)")
            print(f"     列:",cols[:15])
            for c in anncols:
                vc=full[c].value_counts()
                print(f"     [{c}] {full[c].nunique()}类: {dict(list(vc.items())[:10])}")
            anncol_found=True
    except Exception as e:
        pass
if not anncol_found: log("  未自动识别标注列, 列出所有 metadata 文件名供判断:"); [print("   ",os.path.basename(m)) for m in metas[:20]]

print("\n"+"="*66); print("[3] H&E 图像分辨率 + 样本清单"); print("="*66)
imgs=[]
for ext in ["tif","tiff","png","jpg","jpeg"]:
    imgs+=glob.glob(os.path.join(DST,"**",f"*.{ext}"),recursive=True)
imgs=[i for i in imgs if os.path.isfile(i)]
log(f"图像文件 {len(imgs)} 个")
try:
    from PIL import Image; Image.MAX_IMAGE_PIXELS=None
    for i in sorted(imgs)[:12]:
        try:
            with Image.open(i) as im: print(f"   {str(im.size):>16}  {hr(os.path.getsize(i)):>8}  {i[len(DST)+1:]}")
        except Exception as e: print(f"   (读尺寸失败) {i[len(DST)+1:]}: {repr(e)[:50]}")
except Exception as e: log("PIL 不可用:",e)

print("\n"+"="*66); print("[4] spatial: 坐标文件格式"); print("="*66)
poss=glob.glob(os.path.join(DST,"**","*tissue_positions*"),recursive=True)+glob.glob(os.path.join(DST,"**","*position*"),recursive=True)
for p in poss[:6]:
    if os.path.isfile(p):
        try:
            d=pd.read_csv(p,header=None,nrows=3); print(f"   {os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}:"); print("     ",d.values.tolist())
        except: pass
sfs=glob.glob(os.path.join(DST,"**","scalefactors*.json"),recursive=True)
for s in sfs[:3]: print(f"   scalefactors {os.path.basename(os.path.dirname(s))}:",json.load(open(s)))
print("\n[完成] 把 [1]~[4] 贴回。重点: 标注几类/几个病人, H&E分辨率够不够, 坐标能否映射")
