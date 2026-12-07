"""DI-CP: drag-invariant conformal prediction for TLE/SGP4 orbit-prediction errors.

Normalised score  r = max_c |e_c| / z_c(tau, x),  c in {R, S, W}
  z_S = s0_S + s1_S tau + (3/4) n eps(Kp) |adot_hat| tau^2
  z_R = s0_R + s1_R tau + eps(Kp) |adot_hat| tau
  z_W = s0_W + s1_W tau
eps(Kp) = eps0 (1 + beta max(Kp - 3, 0)).  Region: box  e_c in [-q z_c, q z_c].

Derivation of the drag terms (near-circular orbit): adot = -B rho sqrt(mu a); a fractional error eps in the
drag rate gives delta_a(tau) = eps |adot| tau and delta_n = -(3/2)(n/a) delta_a, hence an along-track
error a * integral(delta_n) = (3/4) n eps |adot| tau^2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .objscale import causal_log_kappa
from .conformal import aci_online, conformal_quantile, group_keys, lookup, mondrian_quantiles

DAY = 86400.0
AXES = ("e_R", "e_S", "e_W")


class DragNormalizer:
    def __init__(self, eps0=0.15, beta=0.30, use_drag=True, use_kp=True, floor=50.0):
        self.eps0, self.beta = eps0, beta
        self.use_drag, self.use_kp, self.floor = use_drag, use_kp, floor
        self.s = {"R": (100.0, 0.0), "S": (500.0, 0.0), "W": (100.0, 0.0)}
        self.lam = {"R": 1.0, "S": 1.0}   # v2: per-axis strength of the physics term (1 = fixed prior)
        self.p = 1.0                       # v2: exponent on |a_dot| (1 = first-order derivation)
        self.adot_ref = 1.0                # reference |a_dot| (median on DEV) so that p does not change units

    def eps(self, df):
        if not self.use_kp or "kp_now" not in df or df.kp_now.isna().all():
            return np.full(len(df), self.eps0)
        kp = df.kp_now.fillna(3.0).to_numpy()
        return self.eps0 * (1.0 + self.beta * np.maximum(kp - 3.0, 0.0))

    def drag_terms(self, df):
        tau = df.tau.to_numpy() * DAY
        if not self.use_drag:
            return np.zeros(len(df)), np.zeros(len(df))
        ad = np.abs(df.adot_hat.to_numpy())
        if self.p != 1.0:
            ad = self.adot_ref * (ad / self.adot_ref) ** self.p
        e = self.eps(df)
        return e * ad * tau, 0.75 * df.n.to_numpy() * e * ad * tau ** 2

    def z(self, df):
        tau = df.tau.to_numpy() * DAY
        dR, dS = self.drag_terms(df)
        zR = self.s["R"][0] + self.s["R"][1] * tau + dR
        zS = self.s["S"][0] + self.s["S"][1] * tau + dS
        zW = self.s["W"][0] + self.s["W"][1] * tau
        return np.maximum(np.stack([zR, zS, zW], 1), self.floor)

    def fit_floors(self, dev: pd.DataFrame, fit_lambda: bool = False, fit_p: bool = False):
        if fit_p and self.use_drag:
            # exponent on |a_dot| chosen on DEV from a coarse grid by the same log-space loss (p = 1 is the derivation)
            self.adot_ref = float(np.median(np.abs(dev.adot_hat.to_numpy())))
            best = None
            for p in (0.25, 0.4, 0.55, 0.7, 0.85, 1.0):
                self.p = p
                self._fit_floors(dev, fit_lambda)
                L = self._loss_total(dev)
                if best is None or L < best[0]:
                    best = (L, p)
            self.p = best[1]
        return self._fit_floors(dev, fit_lambda)

    def _loss_total(self, dev):
        z = self.z(dev)
        y = np.log(np.abs(dev[list(AXES)].to_numpy()) + 1.0) + 0.6352
        return float(np.mean((y - np.log(z)) ** 2))

    def _fit_floors(self, dev: pd.DataFrame, fit_lambda: bool = False):
        """Fit s0, s1 per axis on DEVELOPMENT data only (least squares in log space).

        fit_lambda=False: the physics term enters with its prior strength (eps0, beta).
        fit_lambda=True (v2): a per-axis multiplier lambda on the physics term is fitted jointly, so the data
        decide how much of the first-order drag error SGP4 actually leaves in each axis; the term's shape
        (tau for radial, tau^2 for along-track, its dependence on |a_dot| and Kp) is kept from the derivation.
        """
        tau = dev.tau.to_numpy() * DAY
        lam0 = dict(self.lam); self.lam = {"R": 1.0, "S": 1.0}
        dR, dS = self.drag_terms(dev)
        drag = {"R": dR, "S": dS, "W": np.zeros(len(dev))}
        for ax, col in zip("RSW", AXES):
            y = np.log(np.abs(dev[col].to_numpy()) + 1.0) + 0.6352   # E log|Z| = -0.6352 for Z~N(0,1)
            fl = fit_lambda and ax in ("R", "S") and self.use_drag

            def loss(p):
                lam = np.exp(p[2]) if fl else lam0.get(ax, 1.0)
                z = np.exp(p[0]) + np.exp(p[1]) * tau + lam * drag[ax]
                return np.mean((y - np.log(z)) ** 2)

            x0 = [np.log(300.0), np.log(1e-3)] + ([0.0] if fl else [])
            res = minimize(loss, x0=x0, method="Nelder-Mead",
                           options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-8})
            self.s[ax] = (float(np.exp(res.x[0])), float(np.exp(res.x[1])))
            if ax in ("R", "S"):
                self.lam[ax] = float(np.exp(res.x[2])) if fl else lam0.get(ax, 1.0)
        return self


class DICP:
    """Full method: physics normaliser + Mondrian groups + causal ACI (each switchable for ablation)."""

    name = "DI-CP"

    def __init__(self, cfg, use_drag=True, use_kp=True, use_groups=True, use_aci=True, name=None,
                 use_objscale=False, recal=None):
        n = cfg["normalizer"]
        self.cfg = cfg
        self.use_objscale = use_objscale
        self.history = None  # full dataset (all splits); only labels observed before each forecast are used
        self.norm = DragNormalizer(n["eps0"], n["beta"] if use_kp else 0.0, use_drag, use_kp, n["c_floor_m"])
        self.use_groups = use_groups
        # recalibration: "static" (split conformal), "aci" (Gibbs-Candes), "rolling" (amendment A2: fixed level,
        # quantile over the most recent causally observed scores of the group = ACI with gamma = 0)
        self.recal = recal or ("aci" if use_aci else "static")
        self.use_aci = self.recal != "static"
        if name:
            self.name = name

    def scores(self, df):
        z = self.norm.z(df)
        if self.use_objscale:
            z = z * np.exp(self._log_kappa(df))[:, None]
        e = np.abs(df[list(AXES)].to_numpy())
        return (e / z).max(1), z

    def _raw_logr(self, df):
        z = self.norm.z(df)
        return np.log((np.abs(df[list(AXES)].to_numpy()) / z).max(1) + 1e-9)

    def _log_kappa(self, df):
        o = self.cfg.get("objscale", {})
        h = self.history
        if not hasattr(self, "_hist_logr"):
            self._hist_logr = self._raw_logr(h)
        return causal_log_kappa(h.norad.to_numpy(), (h.t_k + h.tau).to_numpy(), self._hist_logr,
                                df.norad.to_numpy(), df.t_k.to_numpy(), self.m_dev,
                                o.get("K", 30), o.get("n0", 10))

    def fit(self, dev, cal, alpha):
        self.norm.fit_floors(dev)
        self.alpha = alpha
        if self.use_objscale:
            if self.history is None:
                raise ValueError("object scale needs .history (the full dataset)")
            self.__dict__.pop("_hist_logr", None)
            self.m_dev = float(np.median(self._raw_logr(dev)))
        s, _ = self.scores(cal)
        self.cal_s = s
        self.cal_k = group_keys(cal, self.cfg) if self.use_groups else np.zeros(len(cal), int)
        fb = group_keys(cal, self.cfg, use_alt=False) if self.use_groups else None
        self.q, self.qglob = mondrian_quantiles(s, self.cal_k, alpha, self.cfg["groups"]["min_group_cal"], fb)
        return self

    def predict(self, test):
        s, z = self.scores(test)
        keys = group_keys(test, self.cfg) if self.use_groups else np.zeros(len(test), int)
        if self.use_aci:
            q = aci_online(s, keys, test.t_k.to_numpy(), (test.t_k + test.tau).to_numpy(),
                           self.cal_s, self.cal_k, self.alpha,
                           0.0 if self.recal == "rolling" else self.cfg["aci"]["gamma"], self.cfg["aci"]["window"],
                           state_clip=self.cfg["aci"].get("state_clip", False),
                           floor_frac=self.cfg["aci"].get("alpha_floor_frac"))
        else:
            q = lookup(self.q, keys, self.qglob)
        half = q[:, None] * z
        return box_result(test, half)


def box_result(test, half, lo=None, hi=None):
    e = test[list(AXES)].to_numpy()
    if lo is None:
        lo, hi = -half, half
    covered = np.all((e >= lo) & (e <= hi), axis=1)
    width = hi - lo
    return {"covered": covered, "covered_S": (e[:, 1] >= lo[:, 1]) & (e[:, 1] <= hi[:, 1]),
            "width_S": width[:, 1], "lo_S": lo[:, 1], "hi_S": hi[:, 1],
            "log_volume": np.sum(np.log(np.maximum(width, 1e-9)), axis=1), "region": "box"}
