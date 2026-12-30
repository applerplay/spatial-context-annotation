"""Rebuild the calls, observed graph gains and tallies of S18 Table (panels B and C) from archived outputs.
Run from the repository root:  python gain_precheck/replay_s18.py   (needs only the Python standard library)"""
import csv, hashlib, json, os
from collections import defaultdict
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, "results"); M = os.path.join(H, "..", "results")
rows = lambda f: list(csv.DictReader(open(f, encoding="utf8")))
def ms(d): m = sum(d) / len(d); return m, (sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d)) ** .5
def gain(c):
    if c == "heart": return [float(r["delta"]) for r in rows(f"{M}/96_heart_paired.csv")]
    if c == "wholebody": return [float(x.split(":")[1]) for x in next(r for r in rows(f"{M}/95_wb_paired.csv") if "Fig 5 rule" in r["comparison"])["per_section"].split(";")]
    if c == "breast":
        d = defaultdict(list); [d[r["patient"], r["model"]].append(float(r["bAcc"])) for r in rows(f"{M}/78_breast_persample_mapB.csv") if r["variant"] == "raw"]
        a = lambda p, m: sum(d[p, m]) / len(d[p, m]); return [a(p, "expr-SAGE[real]") - a(p, "expr-SAGE[strict]") for p in sorted({k[0] for k in d})]
    d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows(f"{R}/{c}_graph_runs.csv"): d[r["unit"]][r["section"]][r["graph"]].append(float(r["bAcc"]))
    f = lambda u, g: sum(sum(s[g]) / len(s[g]) for s in d[u].values()) / len(d[u]); return [f(u, "real") - f(u, "strict") for u in sorted(d)]
tally = [0, 0, 0]
for c in ("wholebody", "breast", "heart", "her2", "crc"):
    f = f"{R}/{c}_precheck.json"; assert hashlib.sha256(open(f, "rb").read()).hexdigest() == open(f + ".sha256", encoding="utf8").read().split()[0], f"checksum mismatch: {c}"
    p = json.load(open(f, encoding="utf8")); m, se = ms(gain(c)); t = m > se; ok = [(p["call"] == "spatial") == t] + [(p[k][0] > p[k][1]) == t for k in ("g_smooth", "g_nbr")]; tally = [a + b for a, b in zip(tally, ok)]
    print(f"{c:10s} predicted {p['g_info'][0]:+.4f} (SE {p['g_info'][1]:.4f})  call {p['call']:12s} observed {m:+.4f} (SE {se:.4f})  gain {t!s:5s} correct: pre-check {ok[0]}, smoothing {ok[1]}, neighbors only {ok[2]}")
print("correct calls:", tally); assert tally == [4, 4, 3]; print("PASS")
