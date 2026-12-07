"""Causal per-object error scale (amendment A2).

For a forecast issued at t_k for object o, the scale uses only o's own past forecasts whose labels had
arrived (t_k' + tau' <= t_k). We take the median log normalised score of the last K such forecasts and
shrink it toward the development-set median with a prior weight of n0 pseudo-observations:

    log kappa = w * (median(log r_recent) - m_dev),   w = n / (n + n0),   n = min(#available, K)

so an object with no history gets kappa = 1 (pure physics normaliser). K and n0 are fixed priors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def causal_log_kappa(hist_norad, hist_tlabel, hist_logr, q_norad, q_tpred, m_dev, K=30, n0=10):
    """Return log kappa for every query row. Inputs are 1-D numpy arrays."""
    out = np.zeros(len(q_norad))
    h = pd.DataFrame({"o": hist_norad, "t": hist_tlabel, "l": hist_logr}).sort_values(["o", "t"], kind="stable")
    q = pd.DataFrame({"o": q_norad, "t": q_tpred, "i": np.arange(len(q_norad))})
    hg = {o: (g.t.to_numpy(), g.l.to_numpy()) for o, g in h.groupby("o", sort=False)}
    for o, g in q.groupby("o", sort=False):
        if o not in hg:
            continue
        ht, hl = hg[o]
        idx = np.searchsorted(ht, g.t.to_numpy(), side="right")  # labels with t_label <= t_pred
        res = np.zeros(len(g))
        for j, k in enumerate(idx):
            if k == 0:
                continue
            win = hl[max(0, k - K):k]
            n = len(win)
            res[j] = (n / (n + n0)) * (np.median(win) - m_dev)
        out[g.i.to_numpy()] = res
    return out
