"""Rebuild the main numbers of S19 Table from archived outputs and check the locked calls.
Run from the repository root:  python two_annotations/replay_s19.py   (needs only the Python standard library)"""
import csv, hashlib, json, os
from collections import defaultdict
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
def ms(d): m = sum(d) / len(d); return m, (sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d)) ** .5
def per_donor(task, col="bAcc"):
    d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in csv.DictReader(open(f"{R}/{task}_graph_runs.csv", encoding="utf8")):
        if r[col] not in ("", "nan"): d[r["unit"]][r["section"]][r["graph"]].append(float(r[col]))
    f = lambda u, g: sum(sum(s[g]) / len(s[g]) for s in d[u].values()) / len(d[u])
    return {u: {g: f(u, g) for g in ("real", "strict", "rand", "mlp")} for u in sorted(d)}
G = {}
for t in ("layer", "subclass"):
    f = f"{R}/{t}_precheck.json"; assert hashlib.sha256(open(f, "rb").read()).hexdigest() == open(f + ".sha256", encoding="utf8").read().split()[0], f"checksum mismatch: {t}"
    p = json.load(open(f, encoding="utf8")); D = per_donor(t); G[t] = {u: v["real"] - v["strict"] for u, v in D.items()}; m, se = ms(list(G[t].values()))
    print(f"{t:9s} call {p['call']:12s} predicted {p['g_info'][0]:+.4f}   " + "  ".join(f"{g} {ms([v[g] for v in D.values()])[0]:.4f}" for g in ("real", "strict", "rand", "mlp")) + f"   gain {m:+.4f} (SE {se:.4f}), positive {sum(x > 0 for x in G[t].values())}/{len(G[t])}")
for c in ("bAcc_exc", "bAcc_nonexc"): D = per_donor("layer", c); print(f"layer, {c}: gain {ms([v['real'] - v['strict'] for v in D.values()])[0]:+.4f}")
d = [G["layer"][u] - G["subclass"][u] for u in G["layer"]]; print(f"layer gain - subclass gain: {ms(d)[0]:+.4f} (SE {ms(d)[1]:.4f}), positive {sum(x > 0 for x in d)}/{len(d)}")
S = json.load(open(f"{R}/score.json", encoding="utf8")); assert abs(S["contrast"]["mean"] - ms(d)[0]) < 1e-9 and S["H1"] and S["H2"] and S["H3"]; print("PASS")
