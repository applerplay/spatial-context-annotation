"""Rebuild the seven-cohort rank correlations (label statistics and graph gain; Results, tumor cohorts).
Usage: python release/seven_cohorts.py --repo . --data SD_DIR --out NEW_DIRECTORY
The archived output is in gain_precheck/results/seven_cohorts/; release/replay_all.py recomputes the correlations from it without raw data.
SD_DIR contains her2st/ and crc_valdeolivas/ as described in run_18b_download.sh.
Consumes the existing graph scores, not per-cell predictions. No training.
"""
import argparse
from pathlib import Path
import os
import sys
import pandas as pd
import numpy as np

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "data", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    args = ap.parse_args()
    root = args.repo.resolve()
    os.environ["SD_DIR"] = str(args.data.resolve())
    sys.path[:0] = [str(root / "gain_precheck/code"), str(root / "two_annotations/code")]
    import cohorts
    from label_stats import metrics
    cols = ["gain", "homophily", "adjusted", "LI"]
    five = pd.read_csv(root / "results/105_fig5_tissue_summary.csv")
    table = five.pivot(index="dataset", columns="quantity", values="mean")[cols]
    if table.shape != (5, 4):
        raise ValueError("Expected five complete cohorts")
    records = []
    for cohort, k0, nsec, npt, npat in [("her2", 8, 8, 3153, 8), ("crc", 15, 12, 14255, 6)]:
        secs, k, usable = cohorts.load(cohort, log=lambda *args: None)
        if not usable or len(secs) != nsec or k != k0 or sum(len(s["y"]) for s in secs) != npt:
            raise ValueError("Check input and inclusion rules for " + cohort)
        runs = pd.read_csv(root / f"gain_precheck/results/{cohort}_graph_runs.csv")
        if runs.duplicated(["section", "graph", "seed"]).any() or len(runs) != nsec*12:
            raise ValueError("Incomplete or duplicated runs")
        if set(runs.seed) != {0, 1, 2} or set(runs.graph) != {"real", "rand", "strict", "mlp"}:
            raise ValueError("Unexpected grid of conditions")
        if set(runs.section) != {s["name"] for s in secs} or runs.unit.nunique() != npat:
            raise ValueError("Mismatched patient or section identifiers")
        for s in secs:
            sub = runs.loc[runs.section == s["name"]]
            if len(sub) != 12 or not sub.n.eq(len(s["y"])).all() or not sub.unit.eq(s["unit"]).all():
                raise ValueError("Mismatched section " + str(s["name"]))
            estimates = sub.groupby("graph").bAcc.mean()
            records.append(dict(dataset=cohort, unit=s["unit"], section=s["name"],
                                gain=estimates.real-estimates["rand"], **metrics(s["y"],s["xy"], k)))
    sections = pd.DataFrame(records)
    # Each patient contributes equally regardless of the number of sections.
    tumors = sections.groupby(["dataset", "unit"])[cols].mean().groupby("dataset").mean()
    table = pd.concat([table, tumors])
    if table.shape != (7,4) or not np.isfinite(table.to_numpy()).all():
        raise ValueError("Invalid cohort table")
    rows = []
    for name, z in [("all", table), ("without_spinal", table.drop(index="Spinal cord"))]:
        row = z.corr(method="spearman").loc["gain", cols[1:]].to_dict()
        rows.append(dict(subset=name, n=len(z), **row))
    print(table.to_string())
    print(pd.DataFrame(rows).to_string(index=False))
    args.out.mkdir(parents=True, exist_ok=False)
    sections.to_csv(args.out / "tumor_sections.csv", index=False)
    table.to_csv(args.out / "cohort_means.csv")
    pd.DataFrame(rows).to_csv(args.out / "spearman.csv", index=False)

if __name__ == "__main__":
    main()
