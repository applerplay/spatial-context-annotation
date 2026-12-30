# -*- coding: utf-8 -*-
"""对一个队列运行预检并锁定预测:  python run_precheck.py <heart|breast|wholebody|her2|crc> [n_jobs]
输出 results/precheck_blind/<队列>_precheck.json 与同名 .sha256 (含时间)。已存在则拒绝覆盖。"""
import sys, os, json, time, hashlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import spatial_precheck as P, cohorts as CH
from hvg import hvg_seurat
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
name = sys.argv[1]; nj = int(sys.argv[2]) if len(sys.argv) > 2 else 1
R = os.environ.get("PC_OUT", os.path.join(H, "..", "..", "results", "precheck_blind")); os.makedirs(R, exist_ok=True); out = f"{R}/{name}_precheck.json"
if os.path.exists(out): sys.exit(f"{out} 已存在, 不覆盖")
t0 = time.time(); log = lambda *a: print(f"[{time.strftime('%m-%d %H:%M:%S')}]", *a, flush=True)
S, k, usable = CH.load(name, log)
if usable: r = P.precheck(S, k, hvg_fn=hvg_seurat, outer=10, inner=3, log=log, n_jobs=nj)
else: r = dict(call="not evaluable")
r.update(cohort=name, k=k, n_sections=len(S), n_spots=int(sum(len(s["y"]) for s in S)), seconds=time.time() - t0, finished=time.strftime("%Y-%m-%d %H:%M:%S %z"),
         code={f: sha(f"{H}/{f}") for f in ("spatial_precheck.py", "cohorts.py", "blind_loaders.py", "hvg.py") if os.path.exists(f"{H}/{f}")})
json.dump(r, open(out, "w"), indent=1, ensure_ascii=False); open(out + ".sha256", "w").write(f"{sha(out)}  {os.path.basename(out)}  {r['finished']}\n")
log({x: r.get(x) for x in ("cohort", "n", "call", "head", "means", "g_info", "g_use", "g_smooth", "g_nbr", "seconds")}); log("预测已锁定:", sha(out))
