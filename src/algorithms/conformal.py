"""Shared conformal machinery: finite-sample quantiles, Mondrian keys, causal ACI event loop."""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    if n == 0:
        return np.inf
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else s[k - 1]


def group_keys(df: pd.DataFrame, cfg, use_alt=True) -> np.ndarray:
    h = np.digitize(df.tau.to_numpy(), cfg["groups"]["horizon_edges_days"][1:-1])
    if not use_alt:
        return h
    a = np.digitize(df.alt_km.to_numpy(), cfg["groups"]["altitude_edges_km"][1:-1])
    return h * 10 + a


def mondrian_quantiles(cal_scores, cal_keys, alpha, min_n, fallback_keys=None):
    """Per-group conformal quantile with fallback to a coarser key (or global) when a group is small."""
    q = {}
    glob = conformal_quantile(cal_scores, alpha)
    fb = {}
    if fallback_keys is not None:
        for g in np.unique(fallback_keys):
            fb[g] = conformal_quantile(cal_scores[fallback_keys == g], alpha)
    for g in np.unique(cal_keys):
        m = cal_keys == g
        if m.sum() >= min_n:
            q[g] = conformal_quantile(cal_scores[m], alpha)
        elif fallback_keys is not None:
            q[g] = fb[fallback_keys[m][0]]
        else:
            q[g] = glob
    return q, glob


def lookup(qdict, keys, default):
    return np.array([qdict.get(k, default) for k in keys])


def aci_online(test_scores, test_keys, t_pred, t_label, cal_scores, cal_keys, alpha, gamma, window,
               min_n=50, state_clip=False, floor_frac=None):
    """Causal adaptive conformal inference (Gibbs & Candes 2021) per Mondrian group.

    At each prediction time only labels with t_label <= t_pred are used. Returns the threshold q used
    for every test point. Score buffers start from the calibration scores of the group.
    """
    n = len(test_scores)
    q_out = np.empty(n)
    # amendment A2: with delayed labels, bursts of misses drive alpha_t below 0 (integrator wind-up) and the
    # set becomes unbounded. a_lo = floor_frac * alpha bounds the threshold by the (1 - a_lo) buffer quantile.
    a_lo = floor_frac * alpha if floor_frac else 1e-4
    glob_buf = np.sort(cal_scores)[-window:] if len(cal_scores) else np.array([np.inf])
    bufs, alph = {}, {}
    for g in np.unique(np.r_[cal_keys, test_keys]):
        s = cal_scores[cal_keys == g]
        if len(s) < min_n:
            s = cal_scores
        rng = np.random.default_rng(0)
        if len(s) > window:
            s = rng.choice(s, window, replace=False)
        bufs[g] = deque(s.tolist(), maxlen=window)
        alph[g] = alpha
    # events: 0 = predict (processed after labels at same time), label = 1 processed first
    order_pred = np.argsort(t_pred, kind="stable")
    order_lab = np.argsort(t_label, kind="stable")
    i_l = 0
    for i in order_pred:
        tp = t_pred[i]
        while i_l < n and t_label[order_lab[i_l]] <= tp:
            j = order_lab[i_l]
            g = test_keys[j]
            err = float(test_scores[j] > q_out[j])
            alph[g] = alph[g] + gamma * (alpha - err)
            if state_clip:  # amendment A2: anti-windup, the state never leaves [a_lo, 1]
                alph[g] = min(max(alph[g], a_lo), 1.0)
            bufs[g].append(test_scores[j])
            i_l += 1
        g = test_keys[i]
        a = min(max(alph[g], a_lo), 0.999)
        b = np.fromiter(bufs[g], float)
        q = conformal_quantile(b, a)
        # ACI's set is unbounded when alpha_t < 1/(n+1); we report a finite region capped at the largest
        # buffered score (same rule for every ACI-based method) and count how often this happens.
        if not np.isfinite(q):
            q = b.max()
            aci_online.n_capped += 1
        q_out[i] = q
    return q_out


aci_online.n_capped = 0
