"""Metrics and paired statistics. Unit of inference: the object (NORAD id) or a time block for gold data."""
from __future__ import annotations

import numpy as np
import pandas as pd


def winkler(lo, hi, y, alpha):
    return (hi - lo) + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def regime(df, cfg):
    kw = df.kp_win.to_numpy() if "kp_win" in df else np.full(len(df), np.nan)
    out = np.where(kw >= cfg["data"]["storm_kp"], "storm",
                   np.where(kw >= cfg["data"]["active_kp"], "active", "quiet"))
    out[np.isnan(kw)] = "unknown"
    return out


def summarize(test: pd.DataFrame, res: dict, alpha: float, cfg) -> dict:
    """Coverage (marginal, worst-group, per regime), along-track Winkler, log-volume."""
    cov = res["covered"]
    w = winkler(res["lo_S"], res["hi_S"], test.e_S.to_numpy(), alpha)
    h = np.digitize(test.tau.to_numpy(), cfg["groups"]["horizon_edges_days"][1:-1])
    a = np.digitize(test.alt_km.to_numpy(), cfg["groups"]["altitude_edges_km"][1:-1])
    reg = regime(test, cfg)
    out = {"n": int(len(test)), "coverage": float(cov.mean()), "coverage_S": float(res["covered_S"].mean()),
           "winkler_S_km": float(np.mean(w) / 1e3), "median_width_S_km": float(np.median(res["width_S"]) / 1e3),
           "mean_log10_volume": float(np.mean(res["log_volume"]) / np.log(10))}
    worst = 1.0
    for name, key in (("horizon", h), ("altitude", a), ("regime", reg)):
        for g in np.unique(key):
            m = key == g
            if m.sum() >= 100:
                c = float(cov[m].mean())
                out[f"cov_{name}_{g}"] = c
                worst = min(worst, c)
    out["worst_group_coverage"] = worst
    if "chi2_consistent" in res:
        out["chi2_consistency"] = float(np.mean(res["chi2_consistent"]))
    return out


def per_unit(test, res, alpha, unit_col="norad"):
    w = winkler(res["lo_S"], res["hi_S"], test.e_S.to_numpy(), alpha)
    storm = (test.kp_win.to_numpy() >= 5.0) if "kp_win" in test else np.zeros(len(test), bool)
    d = pd.DataFrame({"u": test[unit_col].to_numpy(), "w": w, "c": res["covered"], "lv": res["log_volume"],
                      "w_storm": np.where(storm, w, np.nan), "c_storm": np.where(storm, res["covered"], np.nan)})
    return d.groupby("u").agg(w=("w", "mean"), c=("c", "mean"), lv=("lv", "mean"),
                              w_storm=("w_storm", "mean"), c_storm=("c_storm", "mean"))


def sign_flip_test(diff: np.ndarray, n_draws: int = 100_000, seed: int = 0) -> float:
    """Two-sided paired sign-flip test on per-unit differences; p >= 1/(B+1) (Phipson & Smyth 2010)."""
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0:
        return np.nan
    rng = np.random.default_rng(seed)
    obs = abs(diff.mean())
    cnt = 0
    for i in range(0, n_draws, 10_000):
        b = min(10_000, n_draws - i)
        signs = rng.choice([-1.0, 1.0], size=(b, len(diff)))
        cnt += np.sum(np.abs((signs * diff).mean(1)) >= obs - 1e-15)
    return (cnt + 1) / (n_draws + 1)


def wilcoxon_p(diff):
    from scipy.stats import wilcoxon
    diff = np.asarray(diff)[np.isfinite(diff)]
    if len(diff) < 6 or np.allclose(diff, 0):
        return np.nan
    return float(wilcoxon(diff).pvalue)


def holm(pvals: dict) -> dict:
    items = sorted(((p, k) for k, p in pvals.items() if np.isfinite(p)))
    m = len(items)
    adj, run = {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        adj[k] = run
    for k, p in pvals.items():
        adj.setdefault(k, np.nan)
    return adj
