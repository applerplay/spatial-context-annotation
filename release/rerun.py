# -*- coding: utf-8 -*-
"""Rerun the pre-check and the graph controls of gain_precheck/ and two_annotations/ from raw data, in a NEW run directory, with the frozen scripts unchanged.

  python release/rerun.py list                                          tasks, inputs and what each needs
  python release/rerun.py check    TASK RUN_DIR --sd SD_DIR [--wb WB_DIR] [--h5ad FILE]                 inputs, checksums, loading and class rules only; nothing is fitted
  python release/rerun.py precheck TASK RUN_DIR --sd SD_DIR [--wb WB_DIR] [--h5ad FILE] [--jobs N]     CPU
  python release/rerun.py graph    TASK RUN_DIR --sd SD_DIR [--h5ad FILE]                              GPU advised; both checks of the locked calls stay in force
  python release/rerun.py score    blind|labels RUN_DIR
  python release/rerun.py compare  TASK RUN_DIR                         compare a rerun pre-check with the archived call
TASK: heart breast wholebody her2 crc (gain_precheck/), layer subclass (two_annotations/)

The run directory reproduces the authors' folder layout (docs/, code/precheck, code/precheck_sc, results/ below method_research/, and scripts/), because the
frozen scripts and checksum lists use relative paths. Files are copied from this release; before each step the frozen checksum lists are checked in that layout.
One entry, the Chinese original of protocol 16, is not included in this repository (WITHHELD in PATH_MAP.csv): it is reported as unchecked, and all
other entries must exist and match. Nothing is written to this repository. run_20b_main.sh also works in the run directory unchanged (conda environment
spatial_diff, GPU); run_18a_halfblind.sh and run_19_blind.sh stop there, because their own check asks for the file that is not included."""
import argparse, csv, glob, hashlib, json, os, platform, shutil, subprocess, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); r_ = lambda *a: os.path.join(ROOT, *a)
SEA = "seaad_merfish/SEAAD_MTG_MERFISH.2024-12-11.h5ad"
NEED = {"her2": ["{sd}/her2st/data/ST-pat/lbl/*_labeled_coordinates.tsv", "{sd}/her2st/data/ST-cnts/*.tsv.gz"],
        "crc": ["{sd}/crc_valdeolivas/Pathology_SpotAnnotations/Pathology_SpotAnnotations/*.csv", "{sd}/crc_valdeolivas/*/*/filtered_feature_bc_matrix/matrix.mtx.gz", "{sd}/crc_valdeolivas/*/*/spatial/tissue_positions_list.csv"],
        "heart": ["{sd}/kuppe_heart/*.h5ad"], "breast": ["{sd}/wu2021_breast/filtered_count_matrices/*/matrix.mtx.gz", "{sd}/wu2021_breast/metadata/*_metadata.csv", "{sd}/wu2021_breast/spatial/*/tissue_positions_list.csv"],
        "wholebody": ["{wb}/data/GSE248904_All_Samples.h5ad", "{wb}/outputs/preds/meta_Subregion_CTRL_1.npz", "{wb}/outputs/preds/meta_Subregion_CTRL_2.npz", "{wb}/outputs/preds/meta_Subregion_LPS_1.npz", "{wb}/outputs/preds/meta_Subregion_LPS_2.npz"],
        "layer": ["{h5}"], "subclass": ["{h5}"]}
NOTE = {"wholebody": "the preds/ files are intermediates written by analysis/03_wb_models.py; they are not in this repository"}
LISTS = {"gain_precheck/docs/frozen_protocol.sha256": "16_冻结记录.sha256", "gain_precheck/docs/frozen_appendix.sha256": "16_附录A_冻结记录.sha256", "two_annotations/docs/frozen.sha256": "20_冻结记录.sha256"}
ENV = {"python": "3.10.12", "numpy": "1.26.4", "scipy": "1.15.3", "sklearn": "1.2.0", "pandas": "1.5.2", "anndata": "0.8.0"}
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest(); six = lambda t: t in ("layer", "subclass")
def die(*a): print(*a, file=sys.stderr); sys.exit(1)
def inputs(t, a):
    if t == "wholebody" and not a.wb: die("wholebody needs --wb (folder with data/ and outputs/preds/)")
    if t != "wholebody" and not (a.sd or (six(t) and a.h5ad)): die(f"{t} needs --sd" + (" or --h5ad" if six(t) else ""))
    h5 = a.h5ad or f"{a.sd}/{SEA}"; miss = [p for p in (q.format(sd=a.sd, wb=a.wb, h5=h5) for q in NEED[t]) if not glob.glob(p)]
    if miss: die(f"Missing input for {t}:\n  " + "\n  ".join(miss) + (f"\nNote: {NOTE[t]}" if t in NOTE else "") + "\nSources: docs/DATA.md and the README of each round. Nothing was run.")
    return h5
def layout(run, t):
    """copy the release into the original relative layout (once per run directory)"""
    if os.path.exists(run):
        if not os.path.exists(f"{run}/RUN_LAYOUT.json"): die(f"{run} exists and was not made by this script; choose a new directory")
    else:
        M = f"{run}/method_research"; [os.makedirs(d) for d in (f"{M}/docs", f"{M}/results/precheck_blind", f"{M}/results/precheck_sc", f"{run}/scripts", f"{run}/outputs")]
        shutil.copytree(r_("gain_precheck/code"), f"{M}/code/precheck", ignore=shutil.ignore_patterns("__pycache__")); shutil.copytree(r_("two_annotations/code"), f"{M}/code/precheck_sc", ignore=shutil.ignore_patterns("__pycache__")); shutil.copy2(r_("analysis/dlpfc_common.py"), f"{run}/scripts/")
        for f in glob.glob(r_("gain_precheck/docs/original_zh/*.md")) + glob.glob(r_("two_annotations/docs/original_zh/*.md")): shutil.copy2(f, f"{M}/docs/")
        for a, b in LISTS.items(): shutil.copy2(r_(a), f"{M}/docs/{b}")
        for f in ("96_heart_paired.csv", "95_wb_paired.csv", "78_breast_persample_mapB.csv"): shutil.copy2(r_("results", f), f"{run}/outputs/")
        json.dump(dict(source=ROOT, half_blind="rerun" if t in ("heart", "breast", "wholebody") else "archived"), open(f"{run}/RUN_LAYOUT.json", "w"), indent=1)
        if t not in ("heart", "breast", "wholebody"):               # frozen_appendix.sha256 covers these three archived calls
            for c in ("heart", "breast", "wholebody"): [shutil.copy2(r_(f"gain_precheck/results/{c}_precheck.json{e}"), f"{M}/results/precheck_blind/") for e in ("", ".sha256")]
    return f"{run}/method_research"
def locks(M, t):
    """the checks of the original shell scripts: every entry must exist and match, except files that PATH_MAP.csv marks as WITHHELD, which are reported"""
    held = {r["original_path"] for r in csv.DictReader(open(r_("release/PATH_MAP.csv"), encoding="utf8")) if r["release_path"] == "WITHHELD"}
    use = ["20_冻结记录.sha256"] if six(t) or t == "labels" else ["16_冻结记录.sha256"] + (["16_附录A_冻结记录.sha256"] if t in ("her2", "crc", "blind") else [])
    for l in use:
        for line in open(f"{M}/docs/{l}", encoding="utf8"):
            h, p = line.rstrip("\n").split("  ", 1); f = os.path.normpath(f"{M}/docs/{p}")
            if p in held and not os.path.exists(f): print(f"NOT CHECKED: {p} is not included in this repository (recorded SHA-256 {h})"); continue
            if not os.path.exists(f): die(f"Frozen file missing: {p} ({l}). Stopped.")
            if sha(f) != h: die(f"Frozen file changed: {p} ({l}). Stopped.")
        print(f"checksums ok: {l}")
def environment(run):
    v = {"python": platform.python_version()}
    for m in list(ENV)[1:] + ["torch", "torch_geometric"]:
        try: v[m] = __import__(m).__version__
        except Exception as e: v[m] = f"not available ({type(e).__name__})"
    try: import threadpoolctl; b = [{k: i.get(k) for k in ("internal_api", "version", "architecture", "num_threads")} for i in threadpoolctl.threadpool_info()]
    except Exception: b = "threadpoolctl not available"
    d = {k: (v[k], x) for k, x in ENV.items() if v[k] != x}; json.dump(dict(versions=v, blas=b, platform=platform.platform(), differs_from_record=d), open(f"{run}/environment.json", "w"), indent=1)
    if d: print("NOTE: versions differ from environment/spatial_diff.yml (here, recorded):", d, "- selected C values and later decimals can differ (see release/README.md, section 3).")
def go(run, cwd, cmd, log, **env):
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", **{k: str(x) for k, x in env.items()}); print("run:", " ".join(cmd), "in", cwd, flush=True)
    with open(log, "a", encoding="utf8") as f:
        p = subprocess.Popen([sys.executable] + cmd, cwd=cwd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8")
        for line in p.stdout: print(line, end="", flush=True); f.write(line)
    if p.wait(): die(f"{cmd[0]} stopped with code {p.returncode}; see {log}")
def main():
    A = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A.add_argument("mode", choices=["list", "check", "precheck", "graph", "score", "compare"]); A.add_argument("rest", nargs="*")
    for k in ("--sd", "--wb", "--h5ad"): A.add_argument(k)
    A.add_argument("--jobs", type=int, default=8); a = A.parse_args(); [setattr(a, k, os.path.abspath(getattr(a, k))) for k in ("sd", "wb", "h5ad") if getattr(a, k)]
    if a.mode == "list":
        for t, q in NEED.items(): print(f"{t}:"); [print("   ", x.format(sd="SD_DIR", wb="WB_DIR", h5="SD_DIR/" + SEA + " (or --h5ad)")) for x in q]; t in NOTE and print("    note:", NOTE[t])
        return
    if len(a.rest) != 2: die(f"usage: rerun.py {a.mode} " + ("blind|labels" if a.mode == "score" else "TASK") + " RUN_DIR")
    t, run = a.rest[0], os.path.abspath(a.rest[1]); t in NEED or (a.mode == "score" and t in ("blind", "labels")) or die("unknown task:", t); M_ = f"{run}/method_research"; s6 = six(t) or t == "labels"
    out = f"{M_}/results/" + ("precheck_sc" if s6 else "precheck_blind"); code = f"{M_}/code/" + ("precheck_sc" if s6 else "precheck"); env = dict(SCRIPTS=f"{run}/scripts", PC_OUT=f"{M_}/results/precheck_blind", SC_OUT=f"{M_}/results/precheck_sc")
    if a.mode in ("check", "precheck", "graph"):
        if a.mode == "graph" and t in ("heart", "breast", "wholebody"): die(f"{t}: the graph gain comes from archived runs (analysis/10, 31 and 08), not from this step")
        h5 = inputs(t, a); layout(run, t); locks(M_, t); environment(run); env.update({k: x for k, x in dict(SD_DIR=a.sd, WB_DIR=a.wb, SEAAD_H5AD=h5 if six(t) else None).items() if x})
        if a.mode == "check": go(run, code, ["-c", f"import {'sc_cohort' if six(t) else 'cohorts'} as c; S, k, ok = c.load('{t}'); print('evaluable', ok, '| sections', len(S), '| individuals', len({{s['unit'] for s in S}}), '| cells or spots', sum(len(s['y']) for s in S), '| k', k)"], f"{out}/{t}_check.txt", **env)
        elif a.mode == "precheck": env.update({k: 2 for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}); go(run, code, ["run_sc_precheck.py" if six(t) else "run_precheck.py", t, str(a.jobs)], f"{out}/{t}_log.txt", **env)
        else: go(run, code, ["sc_graph.py" if six(t) else "graph_gain.py", t], f"{out}/{t}_graph_log.txt", **env)
    elif a.mode == "score":
        os.path.exists(M_) or die(f"{run} has no reruns"); locks(M_, t); go(run, code, ["sc_score.py" if s6 else "score_blind.py"], f"{out}/score_log.txt", WB_DIR=run, **env)
    else:
        N, L = (json.load(open(f, encoding="utf8")) for f in (f"{out}/{t}_precheck.json", r_("two_annotations" if six(t) else "gain_precheck", "results", f"{t}_precheck.json")))
        dc = [(i + 1, h, L["C"][i][h], N["C"][i][h]) for i in range(len(L["C"])) for h in L["C"][i] if L["C"][i][h] != N["C"][i][h]]; du = max((abs(N["per_unit"][u][h] - L["per_unit"][u][h]), u, h) for u in L["per_unit"] for h in L["per_unit"][u])
        print("call: archived", L["call"], "| rerun", N["call"], "| same" if L["call"] == N["call"] else "| DIFFERENT"); print("selected C that differ (fold, input, archived, rerun):", dc or "none"); print("largest difference in an individual's balanced accuracy:", du)
        for k in ("g_info", "g_use", "g_smooth", "g_nbr"): print(f"{k}: archived {L[k][0]:+.6f} (SE {L[k][1]:.6f}) | rerun {N[k][0]:+.6f} (SE {N[k][1]:.6f})")
if __name__ == "__main__": main()
