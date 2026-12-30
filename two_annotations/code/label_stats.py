# -*- coding: utf-8 -*-
"""Label statistics of the two tasks (computed after the test; k = 10, directed neighbor lists; same definitions as analysis/38_label_informativeness.py).
python label_stats.py   writes label_stats_posthoc.csv to SC_OUT"""
import os, numpy as np, pandas as pd, sc_cohort as S
from sklearn.neighbors import NearestNeighbors
def metrics(y, xy, k):
    y = np.asarray(y).astype(str); idx = NearestNeighbors(n_neighbors=min(k + 1, len(xy))).fit(xy).kneighbors(xy)[1][:, 1:]; a, b = np.repeat(np.arange(len(xy)), idx.shape[1]), idx.reshape(-1)
    h = float((y[idx] == y[:, None]).mean()); p = pd.Series(y).value_counts(normalize=True).values; hr = float((p ** 2).sum()); cls, yi = np.unique(y, return_inverse=True); n = len(cls)
    J = np.zeros((n, n)); np.add.at(J, (yi[a], yi[b]), 1); np.add.at(J, (yi[b], yi[a]), 1); J /= J.sum(); pb = J.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"): num = np.nansum(np.where(J > 0, J * np.log(J), 0)); den = np.nansum(np.where(pb > 0, pb * np.log(pb), 0))
    return dict(homophily=h, adjusted=(h - hr) / (1 - hr), LI=float(2 - num / den) if den != 0 else np.nan, n_classes=n, n_spots=len(y), k=k)
if __name__ == "__main__":
    d, _ = S.rule(S.read(lambda *a: 0), lambda *a: 0); rows = []
    for s in np.unique(d["section"]):
        i = np.where(d["section"] == s)[0]
        for t in ("layer", "subclass"): rows.append(dict(task=t, section=s, donor=d["donor"][i[0]], **metrics(d[t][i], d["xy"][i], 10)))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(os.environ.get("SC_OUT", "."), "label_stats_posthoc.csv"), index=False); print(T.groupby(["task", "donor"])[["homophily", "adjusted", "LI"]].mean().groupby("task").mean().round(3))
