"""Shared confirmatory statistics (Holm, ISO-week bootstrap of matched-miss screening volume)."""
import numpy as np
from evaluation.cluster_stats import iso_week
from evaluation.screening import matched_logvol


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def boot_ratio(d, ours, ref, n_boot=2000, level=0.90, seed=0):
    wk = iso_week(d.t_k.to_numpy()); weeks = np.unique(wk); ib = {w: np.where(wk == w)[0] for w in weeks}
    f = lambda i, m: matched_logvol(d[f"m|{m}"].to_numpy()[i], d[f"lv|{m}"].to_numpy()[i], level)  # noqa: E731
    obs = f(slice(None), ours) - f(slice(None), ref)
    rng = np.random.default_rng(seed); b = []
    for _ in range(n_boot):
        i = np.concatenate([ib[w] for w in rng.choice(weeks, len(weeks))]); b.append(f(i, ours) - f(i, ref))
    b = np.array(b)
    return dict(ratio=float(np.exp(obs)), lo=float(np.exp(np.quantile(b, .025))), hi=float(np.exp(np.quantile(b, .975))),
                p_one_sided=float((1 + np.sum(b >= 0)) / (n_boot + 1)), weeks=len(weeks))
