"""Cluster-robust paired comparisons (review items 4, 12).

Per-sample along-track Winkler differences (comparator - DI-CP) are averaged within clusters; the cluster is the
ISO week of the forecast epoch (all objects/satellites in a week share the same space weather, so they are one
cluster). Reports: number of clusters with storm windows, mean difference, two-sided sign-flip p over clusters
(1e5 draws, Phipson-Smyth) and a 95% cluster-bootstrap CI of the relative gain.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def iso_week(t_k):
    wk = pd.to_datetime(np.asarray(t_k) - 2440587.5, unit="D").isocalendar()
    return (wk.year.astype(str) + "-W" + wk.week.astype(str).str.zfill(2)).to_numpy()


def cluster_compare(samp, ours, other, storm_only=True, n_draws=100_000, n_boot=5000, seed=0):
    d = samp.copy()
    if storm_only:
        d = d[d.kp_win >= 5.0]
    d["cl"] = iso_week(d.t_k)
    g = d.groupby("cl").agg(a=(f"wS|{ours}", "mean"), b=(f"wS|{other}", "mean"), n=("t_k", "size"))
    diff = (g.b - g.a).to_numpy()
    rng = np.random.default_rng(seed)
    obs = abs(diff.mean())
    flips = rng.choice([-1.0, 1.0], size=(n_draws, len(diff)))
    p = (1 + np.sum(np.abs((flips * diff).mean(1)) >= obs - 1e-12)) / (n_draws + 1)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    w = g.n.to_numpy()
    A, B = g.a.to_numpy(), g.b.to_numpy()
    gains = [(np.average(B[i], weights=w[i]) - np.average(A[i], weights=w[i])) / np.average(B[i], weights=w[i])
             for i in idx]
    gain = (np.average(B, weights=w) - np.average(A, weights=w)) / np.average(B, weights=w)
    return {"clusters": int(len(g)), "gain_pct": 100 * gain, "ci_lo": 100 * np.quantile(gains, 0.025),
            "ci_hi": 100 * np.quantile(gains, 0.975), "p_signflip": float(p)}
