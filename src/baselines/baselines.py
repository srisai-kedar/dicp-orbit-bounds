"""Baselines, all sharing the SGP4 point prediction and the same calibration/test splits.

FlohrerLookup  : static per-(altitude, horizon) empirical sigma table, Gaussian box (Flohrer et al. 2008 style
                 TLE accuracy tables; operational covariance-realism practice). Not conformal.
GPVariance     : ML heteroscedastic variance model on (tau, altitude, decay rate, Kp), Gaussian box
                 (in the spirit of Moody, Axelrad & Russell 2026 GP/ML covariance correction). Not conformal.
CGKF           : conformalised Gaussian region (Weisman, Shlezinger & Laufer-Goldshtein 2026): Mahalanobis score
                 under the lookup covariance, ellipsoid radius calibrated per horizon band ("sample-wise").
CQR            : per-axis conformalised quantile regression (Romano et al. 2019), gradient boosting,
                 joint calibration through the max of per-axis CQR scores.
SCP / GroupSCP : split conformal on a globally standardised max-score; GroupSCP uses DI-CP's Mondrian groups.
ACIRaw         : SCP score + causal ACI per horizon band (Gibbs & Candes 2021).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from src.algorithms.conformal import aci_online, conformal_quantile, group_keys, lookup, mondrian_quantiles
from src.algorithms.dicp import AXES, box_result

H_STRATA = [0.05, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.01]


def _fine_key(df, cfg):
    h = np.digitize(df.tau.to_numpy(), H_STRATA[1:-1])
    a = np.digitize(df.alt_km.to_numpy(), cfg["groups"]["altitude_edges_km"][1:-1])
    return h * 10 + a


def features(df):
    X = np.column_stack([
        np.log(df.tau.to_numpy()),
        df.alt_km.to_numpy(),
        np.log(np.abs(df.adot_hat.to_numpy()) + 1e-9),
        df.bstar.to_numpy(),
        df.ecc.to_numpy(),
        df.kp_now.fillna(3.0).to_numpy(),
        df.f107_now.fillna(df.f107_now.median() if df.f107_now.notna().any() else 150.0).to_numpy(),
        df.tle_gap_prev.fillna(1.0).to_numpy(),
    ])
    return X


class FlohrerLookup:
    name = "Lookup-Cov"

    def __init__(self, cfg):
        self.cfg = cfg

    def fit(self, dev, cal, alpha):
        self.alpha = alpha
        k = _fine_key(cal, self.cfg)
        e = cal[list(AXES)].to_numpy()
        self.sig = {g: np.sqrt(np.mean(e[k == g] ** 2, axis=0)) for g in np.unique(k) if (k == g).sum() >= 30}
        self.sig_glob = np.sqrt(np.mean(e ** 2, axis=0))
        return self

    def sigma(self, df):
        k = _fine_key(df, self.cfg)
        return np.array([self.sig.get(g, self.sig_glob) for g in k])

    def predict(self, test):
        kfac = norm.ppf(1 - self.alpha / 6)            # Bonferroni over 3 axes, two-sided
        half = kfac * self.sigma(test)
        r = box_result(test, half)
        r["chi2_consistent"] = self._chi2(test)
        return r

    def _chi2(self, test):
        e = test[list(AXES)].to_numpy()
        d2 = np.sum((e / self.sigma(test)) ** 2, 1)
        return d2 <= chi2.ppf(1 - self.alpha, 3)


class GPVariance:
    name = "ML-Var (GP)"

    def __init__(self, cfg, seed=0):
        self.cfg, self.seed = cfg, seed

    _cache: dict = {}

    def fit(self, dev, cal, alpha):
        self.alpha = alpha
        key = (self.seed, len(cal), tuple(cal.index[:10]))      # variance model does not depend on alpha
        if key in GPVariance._cache:
            self.mu, self.sd, self.models = GPVariance._cache[key]
            return self
        rng = np.random.default_rng(self.seed)
        n = min(self.cfg["gp_variance"]["n_train"], len(cal))
        idx = rng.choice(len(cal), n, replace=False)
        X = features(cal.iloc[idx])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Xs = (X - self.mu) / self.sd
        self.models = []
        for col in AXES:
            y = np.log(np.abs(cal[col].to_numpy()[idx]) + 1.0)
            kern = ConstantKernel(1.0) * RBF(length_scale=np.ones(X.shape[1])) + WhiteKernel(1.0)
            gp = GaussianProcessRegressor(kern, normalize_y=True, random_state=self.seed)
            gp.fit(Xs, y)
            self.models.append(gp)
        GPVariance._cache = {key: (self.mu, self.sd, self.models)}
        return self

    def sigma(self, df):
        Xs = (features(df) - self.mu) / self.sd
        out = []
        for gp in self.models:
            m = np.concatenate([gp.predict(Xs[i:i + 20000]) for i in range(0, len(Xs), 20000)])
            out.append(np.exp(m + 0.6352))
        return np.stack(out, 1)

    def predict(self, test):
        half = norm.ppf(1 - self.alpha / 6) * self.sigma(test)
        return box_result(test, half)


class CGKF:
    """Conformal Gaussian region with lookup-table moments; ellipsoid radius per horizon band."""
    name = "CGKF"

    def __init__(self, cfg):
        self.cfg = cfg
        self.lk = FlohrerLookup(cfg)

    def fit(self, dev, cal, alpha):
        self.alpha = alpha
        self.lk.fit(dev, cal, alpha)
        s = self._score(cal)
        keys = np.digitize(cal.tau.to_numpy(), H_STRATA[1:-1])
        self.q, self.qg = mondrian_quantiles(s, keys, alpha, 50)
        return self

    def _score(self, df):
        e = df[list(AXES)].to_numpy()
        return np.sum((e / self.lk.sigma(df)) ** 2, 1) - chi2.ppf(1 - self.alpha, 3)

    def predict(self, test):
        s = self._score(test)
        keys = np.digitize(test.tau.to_numpy(), H_STRATA[1:-1])
        q = lookup(self.q, keys, self.qg)
        rad2 = np.maximum(q + chi2.ppf(1 - self.alpha, 3), 1e-12)
        sig = self.lk.sigma(test)
        e = test[list(AXES)].to_numpy()
        covered = s <= q
        log_vol = np.log(4 / 3 * np.pi) + np.sum(np.log(sig), 1) + 1.5 * np.log(rad2)
        hS = np.sqrt(rad2) * sig[:, 1]                  # along-track extent of the ellipsoid
        return {"covered": covered, "covered_S": np.abs(e[:, 1]) <= hS, "width_S": 2 * hS,
                "lo_S": -hS, "hi_S": hS, "log_volume": log_vol, "region": "ellipsoid"}


class CQR:
    name = "CQR"

    def __init__(self, cfg, seed=0):
        self.cfg, self.seed = cfg, seed

    def fit(self, dev, cal, alpha):
        self.alpha = alpha
        rng = np.random.default_rng(self.seed)
        # amendment A3 (bug fix): split the calibration set by OBJECT, not by row. A row split puts the same
        # objects (and the same TLEs) in both halves, so the conformal half is not exchangeable with new objects.
        objs = rng.permutation(np.unique(cal.norad.to_numpy()))
        tr_o = set(objs[: len(objs) // 2].tolist())
        in_tr = cal.norad.isin(tr_o).to_numpy()
        tr, ca = cal[in_tr], cal[~in_tr]
        X = features(tr)
        c = self.cfg["cqr"]
        self.models = []
        for col in AXES:
            pair = []
            for qlev in (alpha / 6, 1 - alpha / 6):
                m = HistGradientBoostingRegressor(loss="quantile", quantile=qlev, max_iter=c["max_iter"],
                                                  learning_rate=c["learning_rate"],
                                                  max_leaf_nodes=c["max_leaf_nodes"], random_state=self.seed)
                m.fit(X, tr[col].to_numpy())
                pair.append(m)
            self.models.append(pair)
        lo, hi = self._bounds(ca)
        e = ca[list(AXES)].to_numpy()
        s = np.max(np.maximum(lo - e, e - hi), axis=1)
        self.q = conformal_quantile(s, alpha)
        return self

    def _bounds(self, df):
        X = features(df)
        lo = np.stack([m[0].predict(X) for m in self.models], 1)
        hi = np.stack([m[1].predict(X) for m in self.models], 1)
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def predict(self, test):
        lo, hi = self._bounds(test)
        lo, hi = lo - self.q, hi + self.q
        hi = np.maximum(hi, lo + 1e-6)
        return box_result(test, None, lo, hi)


class SCP:
    name = "SCP"

    def __init__(self, cfg, groups=False, aci=False, name=None, rolling=False):
        self.cfg, self.groups, self.aci, self.rolling = cfg, groups, aci or rolling, rolling
        if name:
            self.name = name

    def _keys(self, df):
        if self.aci and not self.groups:
            return group_keys(df, self.cfg, use_alt=False)
        return group_keys(df, self.cfg) if self.groups else np.zeros(len(df), int)

    def fit(self, dev, cal, alpha):
        self.alpha = alpha
        self.scale = np.sqrt(np.mean(cal[list(AXES)].to_numpy() ** 2, axis=0))
        s = self._score(cal)
        self.cal_s, self.cal_k = s, self._keys(cal)
        fb = group_keys(cal, self.cfg, use_alt=False) if self.groups else None
        self.q, self.qg = mondrian_quantiles(s, self.cal_k, alpha, self.cfg["groups"]["min_group_cal"], fb)
        return self

    def _score(self, df):
        return np.max(np.abs(df[list(AXES)].to_numpy()) / self.scale, axis=1)

    def predict(self, test):
        s = self._score(test)
        keys = self._keys(test)
        if self.aci:
            q = aci_online(s, keys, test.t_k.to_numpy(), (test.t_k + test.tau).to_numpy(), self.cal_s,
                           self.cal_k, self.alpha, 0.0 if self.rolling else self.cfg["aci"]["gamma"],
                           self.cfg["aci"]["window"],
                           state_clip=self.cfg["aci"].get("state_clip", False),
                           floor_frac=self.cfg["aci"].get("alpha_floor_frac"))
        else:
            q = lookup(self.q, keys, self.qg)
        return box_result(test, q[:, None] * self.scale[None, :])
