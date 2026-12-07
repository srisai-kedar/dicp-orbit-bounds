"""Operational proxy (review 13, 14, 27): 3-D screening volume at a matched miss rate.

For each method, the box is rescaled by the factor k that makes exactly (1 - level) of the chosen windows covered
(k = level-quantile of the per-sample required multiplier m). With secondaries spread uniformly through space the
conjunction-alert rate is proportional to the keep-out volume, so exp(mean log volume) ratios are false-alert ratios
at equal miss rate. CIs: bootstrap over ISO-week clusters.
"""
import numpy as np, pandas as pd
from evaluation.cluster_stats import iso_week


def matched_logvol(m, lv, level=0.90):
    k = np.quantile(m, level)
    return float(np.mean(lv) + 3.0 * np.log(k))


def compare(samp, methods, ref, storm_only=True, level=0.90, n_boot=2000, seed=0):
    d = samp[samp.kp_win >= 5.0] if storm_only else samp
    wk = iso_week(d.t_k.to_numpy()); weeks = np.unique(wk)
    idx_by_week = {w: np.where(wk == w)[0] for w in weeks}
    base = {mm: matched_logvol(d[f"m|{mm}"].to_numpy(), d[f"lv|{mm}"].to_numpy(), level) for mm in methods}
    rng = np.random.default_rng(seed); boots = {mm: [] for mm in methods}
    for _ in range(n_boot):
        ii = np.concatenate([idx_by_week[w] for w in rng.choice(weeks, len(weeks))])
        for mm in methods:
            boots[mm].append(matched_logvol(d[f"m|{mm}"].to_numpy()[ii], d[f"lv|{mm}"].to_numpy()[ii], level) -
                             matched_logvol(d[f"m|{ref}"].to_numpy()[ii], d[f"lv|{ref}"].to_numpy()[ii], level))
    rows = []
    for mm in methods:
        delta = base[mm] - base[ref]
        lo, hi = np.quantile(boots[mm], [0.025, 0.975])
        rows.append({"method": mm, "volume_ratio_vs_ref": np.exp(delta), "ci_lo": np.exp(lo), "ci_hi": np.exp(hi),
                     "weeks": len(weeks)})
    return pd.DataFrame(rows)
