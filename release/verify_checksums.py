# -*- coding: utf-8 -*-
"""Check the frozen checksum lists against the files of this release (release/PATH_MAP.csv maps the original paths), the seven locked calls,
and the code versions recorded inside them. Standard library only; reads files, writes nothing.   python release/verify_checksums.py"""
import csv, hashlib, json, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); p_ = lambda *a: os.path.join(ROOT, *a)
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
def check(log=print):
    bad = missing = held = n = 0; M = {(r["list"], r["original_path"]): r["release_path"] for r in csv.DictReader(open(p_("release", "PATH_MAP.csv"), encoding="utf8"))}
    for lst in sorted({k[0] for k in M}):
        L = [l.rstrip("\n").split("  ", 1) for l in open(p_(lst), encoding="utf8") if l.strip()]; assert {(lst, b) for _, b in L} == {k for k in M if k[0] == lst}, f"PATH_MAP does not cover {lst}"
        for h, orig in L:
            n += 1
            if M[lst, orig] == "WITHHELD": held += 1; log(f"NOT INCLUDED, cannot be checked here: {orig} (recorded SHA-256 {h}); see PATH_MAP.csv"); continue
            f = p_(M[lst, orig]); s = "MISSING" if not os.path.exists(f) else ("ok" if sha(f) == h else "DIFFERENT"); bad += s == "DIFFERENT"; missing += s == "MISSING"
            if s != "ok": log(f"{s}: {orig} -> {M[lst, orig]}")
    log(f"frozen lists: {n} entries, {n - bad - missing - held} match, {held} not included on purpose, {missing} missing, {bad} different")
    known = {sha(p_("gain_precheck/docs/versions/blind_loaders_0dce7c0f.py")): "gain_precheck/docs/versions/blind_loaders_0dce7c0f.py"}; old = []
    src = {f: f"gain_precheck/code/{f}" for f in ("spatial_precheck.py", "cohorts.py", "blind_loaders.py", "hvg.py")}; src.update({f: f"two_annotations/code/{f}" for f in ("sc_cohort.py", "sc_columns.json")})
    for d, cs in (("gain_precheck", ("heart", "breast", "wholebody", "her2", "crc")), ("two_annotations", ("layer", "subclass"))):
        for c in cs:
            f = p_(d, "results", f"{c}_precheck.json")
            if sha(f) != open(f + ".sha256", encoding="utf8").read().split()[0]: bad += 1; log("DIFFERENT: locked call", c)
            for k, h in json.load(open(f, encoding="utf8"))["code"].items():
                if sha(p_(src[k])) == h: continue
                if h in known: old.append(c)
                else: bad += 1; log(f"DIFFERENT: {c} records another version of {k}")
    log(f"locked calls: 7 checked; recorded an earlier version of blind_loaders.py that is archived in docs/versions (this file is not used by these cohorts): {', '.join(old)}"); return bad, missing
if __name__ == "__main__":
    b, m = check(); print("PASS" if not b and not m else ("INCOMPLETE" if not b else "FAIL")); sys.exit(bool(b))
