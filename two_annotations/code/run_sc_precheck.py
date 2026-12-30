# -*- coding: utf-8 -*-
"""python run_sc_precheck.py <layer|subclass> [n_jobs]   用冻结的 v1.0 预检 (../precheck/spatial_precheck.py, 不改), 写出预测并锁定哈希。"""
import sys, os, json, time, hashlib
H = os.path.dirname(os.path.abspath(__file__)); PC = os.path.join(H, "..", "precheck"); sys.path[:0] = [H, PC]
import spatial_precheck as P, sc_cohort as S0
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); task = sys.argv[1]; nj = int(sys.argv[2]) if len(sys.argv) > 2 else 1
R = os.environ.get("SC_OUT", os.path.join(H, "..", "..", "results", "precheck_sc")); os.makedirs(R, exist_ok=True); out = f"{R}/{task}_precheck.json"
if os.path.exists(out): sys.exit(f"{out} 已存在, 不覆盖")
t0 = time.time(); log = lambda *a: print(f"[{time.strftime('%m-%d %H:%M:%S')}]", *a, flush=True); S, k, usable = S0.load(task, log)
r = P.precheck(S, k, hvg_fn=S0.all_genes, npc=S0.NPC, outer=10, inner=3, log=log, n_jobs=nj) if usable else dict(call="not evaluable")
r.update(task=task, k=k, n_sections=len(S), n_cells=int(sum(len(s["y"]) for s in S)), seconds=time.time() - t0, finished=time.strftime("%Y-%m-%d %H:%M:%S %z"),
         code={f: sha(p) for f, p in (("spatial_precheck.py", f"{PC}/spatial_precheck.py"), ("sc_cohort.py", f"{H}/sc_cohort.py"), ("sc_columns.json", os.environ.get("SC_COLUMNS", f"{H}/sc_columns.json")))})
json.dump(r, open(out, "w"), indent=1, ensure_ascii=False); open(out + ".sha256", "w").write(f"{sha(out)}  {os.path.basename(out)}  {r['finished']}\n")
log({x: r.get(x) for x in ("task", "n", "call", "head", "means", "g_info", "g_use", "g_smooth", "g_nbr", "seconds")}); log("预测已锁定:", sha(out))
