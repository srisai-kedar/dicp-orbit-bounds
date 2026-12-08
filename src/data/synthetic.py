"""SYNTHETIC smoke-test data. Used only to check that the pipeline runs end to end.

Numbers produced from this generator are NEVER reported as results. Its error model deliberately
differs from the DI-CP normaliser (heavy tails, B* fit error, storm onset after the prediction epoch,
manoeuvre-free) but it is not a physical simulation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MU = 3.986004418e14
R_E = 6378.137e3
DAY = 86400.0


def make_synthetic(n_obj=120, days=400, seed=0, storms=((150, 3.0, 8.3), (300, 2.0, 7.0))):
    rng = np.random.default_rng(seed)
    t0 = 2460000.5
    hours = np.arange(0, days * 8) / 8.0
    kp = np.clip(2.0 + 0.8 * rng.standard_normal(len(hours)), 0, 9)
    for d0, dur, peak in storms:
        m = (hours >= d0) & (hours < d0 + dur)
        kp[m] = np.maximum(kp[m], peak - 1.5 * np.abs(hours[m] - d0 - dur / 3))
    rows = []
    for o in range(n_obj):
        alt = rng.uniform(350, 900) * 1e3
        a = R_E + alt
        n = np.sqrt(MU / a ** 3)
        B = 10 ** rng.uniform(-2.5, -1.3)        # m^2/kg
        epochs = np.sort(rng.uniform(0, days - 8, size=int(days * rng.uniform(1.0, 3.0))))
        for tk in epochs:
            i = int(tk * 8)
            kp_now = kp[max(i - 8, 0): i + 1].max()
            rho = 3e-12 * np.exp(-(alt - 400e3) / 60e3)
            storm_now = 1 + 0.25 * max(kp_now - 3, 0)
            adot_true_now = B * rho * np.sqrt(MU * a) * storm_now
            adot_hat = adot_true_now * np.exp(0.2 * rng.standard_normal())   # estimated from past TLEs
            taus = np.exp(rng.uniform(np.log(0.05), np.log(7.0), size=6))
            for tau in taus:
                j = int((tk + tau) * 8)
                kp_win = kp[i: j + 1].max()
                future = 1 + 0.25 * max(kp[i: j + 1].mean() - 3, 0) + 0.15 * max(kp_win - 5, 0)
                eta = rng.standard_t(4) * 0.12 + 0.1 * rng.standard_normal()
                ts = tau * DAY
                adot_win = adot_true_now / storm_now * future * (1 + eta)
                e_S = (0.75 * n * (adot_win - adot_hat) * ts ** 2
                       + 400 * rng.standard_t(5) + 3e-3 * ts * rng.standard_normal())
                e_R = (-(adot_win - adot_hat) * ts * (0.5 + 0.5 * rng.random())
                       + 80 * rng.standard_normal())
                e_W = 150 * rng.standard_normal() + 5e-4 * ts * rng.standard_normal()
                rows.append(dict(norad=o, t_k=t0 + tk, tau=tau, e_R=e_R, e_S=e_S, e_W=e_W, alt_km=alt / 1e3,
                                 n=n, ecc=0.001, inc=1.0, bstar=B * 0.1, adot_hat=-adot_hat,
                                 tle_gap_prev=1.0 / rng.uniform(1, 3), kp_now=kp_now,
                                 f107_now=150.0, kp_win=kp_win, truth="synthetic"))
    return pd.DataFrame(rows)
