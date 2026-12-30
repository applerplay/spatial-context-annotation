# -*- coding: utf-8 -*-
"""
106. 外部输入的文件校验值 (2026-12-02; 只读文件)
记录论文所用的两类外部文件 (预训练权重与 HEST-1k 肾脏切片) 的文件名、大小、修改时间 (约等于下载日期) 与 SHA-256,
便于他人确认取得的是同一份文件。输出: 106_external_input_checksums.csv (OUT_DIR; 已存在则追加缺失项, 已有项不重算)
用法: OUT_DIR=<outputs> WB_ROOT=<whole_body> SD_DIR=<spatial_diff/dataset> python 106_external_input_checksums.py
"""
import os, hashlib, time
import pandas as pd
OUT = os.environ.get("OUT_DIR", "/mnt/e/whole_body/outputs"); WB = os.environ.get("WB_ROOT", "/mnt/e/whole_body")
SD = os.environ.get("SD_DIR", "/mnt/e/spatial_diff/dataset")
SECS = ["NCBI568", "NCBI599", "NCBI709", "NCBI710", "NCBI711", "NCBI712", "NCBI713", "NCBI714"]
FILES = [("Nicheformer weights", os.path.join(WB, "third_party/nicheformer/checkpoints/nicheformer.ckpt"))]
FILES += [(f"HEST-1k {s} expression", os.path.join(SD, f"HEST_kidney/st/{s}.h5ad")) for s in SECS]
FILES += [(f"HEST-1k {s} whole-slide image", os.path.join(SD, f"HEST_kidney/wsis/{s}.tif")) for s in SECS]
fp = os.path.join(OUT, "106_external_input_checksums.csv")
done = pd.read_csv(fp) if os.path.exists(fp) else pd.DataFrame(columns=["item", "file", "bytes", "modified", "sha256"])
rows = done.to_dict("records"); have = set(done.file)
t0 = time.time()
for item, f in FILES:
    name = os.path.relpath(f, WB) if f.startswith(WB) else os.path.relpath(f, SD)
    if name in have: continue
    if time.time() - t0 > float(os.environ.get("TIME_BUDGET", "1e9")): break       # 分批运行时用
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""): h.update(b)
    rows.append(dict(item=item, file=name, bytes=os.path.getsize(f), modified=time.strftime("%Y-%m-%d", time.gmtime(os.path.getmtime(f))), sha256=h.hexdigest()))
    pd.DataFrame(rows).to_csv(fp, index=False); print(item, rows[-1]["sha256"][:16], flush=True)
print(f"{len(rows)}/{len(FILES)} 项")
