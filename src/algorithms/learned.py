"""Learned and ellipsoidal comparators for the v2 framework (added 2026-12-08, after the confirmatory study).

LearnedScale  per-axis scale from gradient-boosted trees fitted on DEV only
    kind="mlvar"  regress log(|e_c|+1) (heteroscedastic variance model in the spirit of Peng & Bai / Moody et al.)
    kind="cqr"    regress the 0.90 quantile of |e_c| (conformalised quantile regression with a max-normalised box)
    phys=True     additionally feed the DI-CP physics scales log z_c as features (physics-informed learned normaliser)
EllipMethod   conformal Mahalanobis ellipsoid: u = e / z (z from any scale model, or 1), per-cell covariance of u on DEV,
              score sqrt(u' S^-1 u), split-conformal threshold per Mondrian group, region = ellipsoid.
Features never include kp_win (an evaluation label) or anything after t_k.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .dicp import AXES
from .online_cp import run_online
from .v2 import TRACKERS, _strata, group_keys

FEATS = ["tau", "alt_km", "n", "ecc", "inc", "bstar", "tle_gap_prev", "kp_now", "f107_now"]


def _X(df, phys=None):
    X = df[FEATS].to_numpy(float)
    la = np.log10(np.abs(df.adot_hat.to_numpy(float)) + 1e-12)[:, None]
    X = np.hstack([X, la])
    if phys is not None:
        X = np.hstack([X, np.log(phys.z(df))])
    return X


class LearnedScale:
    def __init__(self, kind="mlvar", phys=None, max_rows=300_000, seed=0):
        self.kind, self.phys, self.max_rows, self.seed = kind, phys, max_rows, seed

    def fit(self, dev):
        if self.phys is not None:
            self.phys.fit(dev)
        d = dev.sample(min(len(dev), self.max_rows), random_state=self.seed) if len(dev) > self.max_rows else dev
        X = _X(d, self.phys)
        self.models = []
        for c in AXES:
            y = np.abs(d[c].to_numpy(float))
            if self.kind == "cqr":
                m = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, max_iter=200, learning_rate=0.1,
                                                  max_leaf_nodes=31, min_samples_leaf=100, random_state=self.seed)
                m.fit(X, y)
            else:
                m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                                  min_samples_leaf=100, random_state=self.seed)
                m.fit(X, np.log(y + 1.0))
            self.models.append(m)
        self.floor = np.array([np.quantile(np.abs(d[c]), 0.05) + 1.0 for c in AXES])
        return self

    def z(self, df):
        X = _X(df, self.phys)
        p = np.stack([m.predict(X) for m in self.models], 1)
        z = p if self.kind == "cqr" else np.exp(p)
        return np.maximum(z, self.floor)


class _Unit:
    def fit(self, dev):
        return self

    def z(self, df):
        return np.ones((len(df), 3))


class EllipMethod:
    """Conformal Mahalanobis ellipsoid on (optionally) normalised errors."""

    objscale = False

    def __init__(self, name, scale=None, groups="h", tracker="static", min_cell=300, min_group=200):
        self.name, self.scale = name, scale if scale is not None else _Unit()
        self.groups, self.tracker, self.min_cell, self.min_group = groups, tracker, min_cell, min_group
        self.history = None

    def _u(self, df):
        z = self.scale.z(df)
        return df[list(AXES)].to_numpy(float) / z, z

    def _P(self, df):
        k = _strata(df, False)
        return np.stack([self.prec.get(kk, self.prec_glob) for kk in k]), \
            np.array([self.ldet.get(kk, self.ldet_glob) for kk in k]), \
            np.stack([self.sd.get(kk, self.sd_glob) for kk in k])

    def _score(self, df):
        u, z = self._u(df)
        P, ld, sd = self._P(df)
        s = np.sqrt(np.einsum("ni,nij,nj->n", u, P, u))
        return s, z, ld, sd

    def fit(self, dev, cal, alpha):
        self.alpha = alpha
        self.scale.fit(dev)
        u, _ = self._u(dev)
        k = _strata(dev, False)
        S = np.cov(u.T)
        self.prec_glob, self.ldet_glob, self.sd_glob = np.linalg.inv(S), np.linalg.slogdet(S)[1], np.sqrt(np.diag(S))
        self.prec, self.ldet, self.sd = {}, {}, {}
        for kk in np.unique(k):
            m = k == kk
            if m.sum() >= self.min_cell:
                Sk = np.cov(u[m].T)
                self.prec[kk], self.ldet[kk], self.sd[kk] = np.linalg.inv(Sk), np.linalg.slogdet(Sk)[1], np.sqrt(np.diag(Sk))
        self.decay_edges = np.quantile(np.log10(np.abs(dev.adot_hat.to_numpy()) + 1e-12), [1 / 3, 2 / 3])
        self.cal_s = self._score(cal)[0]
        kc = group_keys(cal, self.groups, self.decay_edges)
        import pandas as pd
        cnt = pd.Series(kc).value_counts()
        self.small = set(cnt.index[cnt < self.min_group])
        self.cal_k = np.where(np.isin(kc, list(self.small)), -1 - (group_keys(cal, "h0") // 10), kc)
        return self

    def predict(self, test):
        s, z, ld, sd = self._score(test)
        kt = group_keys(test, self.groups, self.decay_edges)
        kt = np.where(np.isin(kt, list(self.small)), -1 - (group_keys(test, "h0") // 10), kt)
        q = run_online(TRACKERS[self.tracker](self.alpha), s, kt, test.t_k.to_numpy(),
                       (test.t_k + test.tau).to_numpy(), self.cal_s, self.cal_k)
        e = test[list(AXES)].to_numpy(float)
        half = q[:, None] * sd * z          # axis projections of the ellipsoid (used for per-axis Winkler)
        logvol = np.log(4 * np.pi / 3) + 3 * np.log(q) + 0.5 * ld + np.log(z).sum(1)
        covered = s <= q
        return {"half": half, "covered": covered, "cov_ax": np.abs(e) <= half, "log_volume": logvol,
                "width_S": 2 * half[:, 1], "lo_S": -half[:, 1], "hi_S": half[:, 1], "mult": s / q}
