# -*- coding: utf-8 -*-
"""下载 SEA-AD 人类颞中回 MERFISH (Allen Institute, AWS 公开数据, 不需要账号)。只用标准库, 支持断点续传。
先在公开存储桶里按文件名查到地址和大小, 显示出来, 磁盘空间够才下载; 下载后核对大小并记录 sha256。"""
import os, sys, re, json, time, shutil, hashlib, urllib.request, urllib.parse, xml.etree.ElementTree as ET
B = os.environ.get("SEAAD_URL", "https://sea-ad-spatial-transcriptomics.s3.amazonaws.com"); NAME = "SEAAD_MTG_MERFISH.2024-12-11.h5ad"
D = os.path.join(os.environ.get("SD_DIR", "/mnt/e/spatial_diff/dataset"), "seaad_merfish"); os.makedirs(D, exist_ok=True); out = f"{D}/{NAME}"
def ls(prefix):
    keys, pre, tok = [], [], None
    while True:
        q = {"list-type": "2", "delimiter": "/", "prefix": prefix}
        if tok: q["continuation-token"] = tok
        r = ET.fromstring(urllib.request.urlopen(f"{B}/?{urllib.parse.urlencode(q)}", timeout=60).read()); ns = re.match(r"\{.*\}", r.tag); ns = ns.group(0) if ns else ""
        keys += [(c.findtext(ns + "Key"), int(c.findtext(ns + "Size")), c.findtext(ns + "ETag")) for c in r.iter(ns + "Contents")]
        pre += [p.findtext(ns + "Prefix") for p in r.iter(ns + "CommonPrefixes")]; tok = r.findtext(ns + "NextContinuationToken")
        if not tok: return keys, pre
def find():
    todo, seen = [("", 0)], 0                                            # 逐层找; 名字像整合文件的目录优先, 单个供体的目录 (H20.33...) 跳过
    while todo and seen < 300:
        todo.sort(key=lambda t: (not re.search("all|h5ad|combined", t[0], re.I), "temporal" not in t[0].lower(), t[1])); p, d = todo.pop(0); seen += 1; ks, ps = ls(p)
        for k in ks:
            if k[0].endswith(NAME): return k
        if d < 3: todo += [(x, d + 1) for x in ps if not re.search(r"/?H\d\d\.\d\d", x)]
    sys.exit(f"Could not locate {NAME}. Check SEAAD_URL and the file name in docs/DATA.md.")
key, size, etag = find(); print(f"文件: {B}/{key}\n大小: {size / 2**30:.2f} GB", flush=True)
have = os.path.getsize(out) if os.path.exists(out) else 0; part = out + ".part"; got = os.path.getsize(part) if os.path.exists(part) else 0
if have != size:
    free = shutil.disk_usage(D).free
    if free < size - got + 5 * 2**30: sys.exit(f"目标磁盘剩余 {free / 2**30:.0f} GB, 不够 (需要文件大小再加 5 GB 余量)")
    for a in range(20):
        got = os.path.getsize(part) if os.path.exists(part) else 0
        if got >= size: break
        try:
            r = urllib.request.urlopen(urllib.request.Request(f"{B}/{urllib.parse.quote(key)}", headers={"Range": f"bytes={got}-"}), timeout=120)
            if got and r.status != 206: os.truncate(part, 0); got = 0
            t = time.time()
            with open(part, "ab") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b: break
                    f.write(b); got += len(b)
                    if time.time() - t > 15: t = time.time(); print(f"  {got / size:6.1%}", flush=True)
        except Exception as e: print("  中断, 续传:", e, flush=True); time.sleep(5)
    if os.path.getsize(part) != size: sys.exit("没有下完, 重跑本命令即可续传")
    os.replace(part, out)
h = hashlib.sha256()
with open(out, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
json.dump(dict(url=f"{B}/{key}", size=size, etag=etag, sha256=h.hexdigest(), finished=time.strftime("%Y-%m-%d %H:%M:%S %z")), open(out + ".source.json", "w"), indent=1); print("下载完成", h.hexdigest(), flush=True)
