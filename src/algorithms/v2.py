"""v2 method family: (normalizer) x (Mondrian grouping) x (online tracker).

Normalizers give per-axis scales z (n x 3, metres); the score is r = max_c |e_c| / z_c and the region is the box
+/- q z. Every method, ours and the baselines, uses the same score definition, groups and event loop, so the only
thing that differs is the scale model and the tracker.

  Lookup      RMS of each axis per (horizon stratum x altitude band) on DEV       (Flohrer-style table)
  KpLookup    same table additionally split by Kp regime at issue (quiet <4, active 4-5, storm >=5)
  Drag        DI-CP physics normaliser (Eq. 1); eps0, beta either fixed priors or fitted on DEV
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import ks_2samp

from .dicp import AXES, DragNormalizer
from .objscale import causal_log_kappa
from .online_cp import AgACI, ACI, NexCP, PID, Rolling, Static, run_online, run_online_sg

H_STRATA = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.01]
ALT = [0.0, 450.0, 600.0, 2000.0]
KP_EDGES = [-1.0, 4.0, 5.0, 10.0]


def _strata(df, kp=False, dec_edges=None):
    h = np.clip(np.searchsorted(H_STRATA, df.tau.to_numpy(), side="right") - 1, 0, len(H_STRATA) - 2)
    a = np.clip(np.searchsorted(ALT, df.alt_km.to_numpy(), side="right") - 1, 0, len(ALT) - 2)
    k = h * 10 + a
    if kp:
        r = np.clip(np.searchsorted(KP_EDGES, df.kp_now.fillna(3.0).to_numpy(), side="right") - 1, 0, 2)
        k = k * 10 + r
    if dec_edges is not None:   # post-hoc control: also stratify by tertile of the fitted decay rate |adot_hat|
        d = np.digitize(np.log10(np.abs(df.adot_hat.to_numpy()) + 1e-12), dec_edges)
        k = k * 10 + d
    return k


class LookupScale:
    def __init__(self, kp=False, min_n=30, decay=False, robust=False):
        self.kp, self.min_n, self.decay, self.robust = kp, min_n, decay, robust
        self.dec_edges = None

    def fit(self, dev):
        if self.decay:
            self.dec_edges = np.quantile(np.log10(np.abs(dev.adot_hat.to_numpy()) + 1e-12), [1 / 3, 2 / 3])
        k = _strata(dev, self.kp, self.dec_edges)
        if self.robust:   # robust scale: median |e| / 0.6745 (post hoc control, 2026-12-09)
            ea = np.abs(dev[list(AXES)].to_numpy()) / 0.6745
            self.glob = np.median(ea, 0)
            df = pd.DataFrame(ea, columns=AXES); df["k"] = k
            g = df.groupby("k"); rms = g.median()
        else:
            e2 = dev[list(AXES)].to_numpy() ** 2
            self.glob = np.sqrt(e2.mean(0))
            df = pd.DataFrame(e2, columns=AXES); df["k"] = k
            g = df.groupby("k")
            rms = np.sqrt(g.mean())
        n = g.size()
        self.tab = {kk: rms.loc[kk].to_numpy() for kk in rms.index if n.loc[kk] >= self.min_n}
        if self.kp:   # fallback to the Kp-free table
            self.base = LookupScale(False, self.min_n, self.decay, self.robust).fit(dev)
        return self

    def z(self, df):
        k = _strata(df, self.kp, self.dec_edges)
        out = np.empty((len(df), 3))
        fb = self.base.z(df) if self.kp else np.tile(self.glob, (len(df), 1))
        for i, kk in enumerate(k):
            out[i] = self.tab.get(kk, fb[i])
        return out


class DragScale:
    def __init__(self, cfg, fit_eps=False, use_drag=True, use_kp=True, fit_lambda=False, fit_p=False):
        n = cfg["normalizer"]
        self.norm = DragNormalizer(n["eps0"], n["beta"] if use_kp else 0.0, use_drag, use_kp, n["c_floor_m"])
        self.fit_eps = fit_eps and use_drag
        self.fit_lambda, self.fit_p = fit_lambda, fit_p

    def fit(self, dev):
        self.norm.fit_floors(dev, fit_lambda=self.fit_lambda, fit_p=self.fit_p)
        if self.fit_eps:
            # choose eps0, beta on DEV so that normalised scores look alike in quiet and storm windows (Prop. 1);
            # evaluated with the windows' realised Kp, which is available for DEV data only in hindsight
            quiet = dev.kp_win.to_numpy() < 4.0
            storm = dev.kp_win.to_numpy() >= 5.0
            e = np.abs(dev[list(AXES)].to_numpy())

            def ks(p):
                self.norm.eps0, self.norm.beta = float(np.exp(p[0])), float(np.exp(p[1]))
                r = (e / self.norm.z(dev)).max(1)
                return ks_2samp(r[quiet], r[storm]).statistic
            best = min(((ks([np.log(e0), np.log(b)]), e0, b) for e0 in (0.05, 0.1, 0.15, 0.25, 0.4)
                        for b in (0.05, 0.15, 0.3, 0.6, 1.0)))
            self.norm.eps0, self.norm.beta = best[1], best[2]
            self.norm.fit_floors(dev, fit_lambda=self.fit_lambda, fit_p=self.fit_p)
        return self

    def z(self, df):
        return self.norm.z(df)


class CappedScale:
    """Plan v9 candidate (chosen on already-seen test-7 data, experiments/v9_selection): the frozen DI-CP scale with the
    decay-rate estimate |adot_hat| capped at its q-quantile on DEV, to curb the heavy tail of very large regions."""
    def __init__(self, base, q):
        self.base, self.q = base, q

    def _clip(self, df):
        d = df.copy(); a = d.adot_hat.to_numpy()
        d["adot_hat"] = np.sign(a) * np.minimum(np.abs(a), self.cap)
        return d

    def fit(self, dev):
        self.cap = float(np.quantile(np.abs(dev.adot_hat.to_numpy()), self.q))
        self.base.fit(self._clip(dev))
        return self

    def z(self, df):
        return self.base.z(self._clip(df))


def group_keys(df, mode, decay_edges=None):
    h = np.digitize(df.tau.to_numpy(), [1.0, 3.0])
    if mode == "honly":   # plan v7 storm-guard candidate C
        return h
    a = np.digitize(df.alt_km.to_numpy(), [450.0, 600.0])
    k = h * 10 + a
    if mode in ("hd", "hdk") and decay_edges is not None:
        d = np.digitize(np.log10(np.abs(df.adot_hat.to_numpy()) + 1e-12), decay_edges)
        k = k * 10 + d
    if mode == "ho":   # per object x horizon (plan v4 candidate)
        return df.norad.to_numpy().astype(np.int64) * 10 + h
    if mode in ("hk", "hdk"):
        r = np.digitize(df.kp_now.fillna(3.0).to_numpy(), [4.0, 5.0])
        k = k * 10 + r
    return k


TRACKERS = {
    "static": lambda a: Static(a), "rolling": lambda a: Rolling(a), "nexcp": lambda a: NexCP(a, rho=0.999),
    "aci": lambda a: ACI(a, gamma=0.005), "agaci": lambda a: AgACI(a), "pid": lambda a: PID(a),
    "pid_lr001": lambda a: PID(a, lr=0.001), "pid_lr003": lambda a: PID(a, lr=0.003), "pid_lr03": lambda a: PID(a, lr=0.03),
    "aci_g0005": lambda a: ACI(a, gamma=0.0005), "rolling500": lambda a: Rolling(a, window=500), "aci_g002": lambda a: ACI(a, gamma=0.002),
}


class V2Method:
    """name, scale model, grouping mode, tracker; optional causal per-object scale."""

    def __init__(self, name, scale, groups="h", tracker="rolling", objscale=False, min_group=200,
                 ks_n0=(30, 10), balance=False, storm_guard=False, sg_dev_seed=False, sg_coarse="h0", sg_mode="abs", sg_trig_kp=None):
        self.name, self.scale, self.groups, self.tracker = name, scale, groups, tracker
        self.sg_mode, self.sg_trig_kp = sg_mode, sg_trig_kp
        self.storm_guard, self.sg_dev_seed, self.sg_coarse = storm_guard, sg_dev_seed, sg_coarse
        self.balance = balance
        self.objscale, self.min_group, self.ks_n0 = objscale, min_group, ks_n0
        self.history = None

    def _bal_keys(self, df):
        return group_keys(df, "hd", self.decay_edges)

    def _z(self, df):
        z = self.scale.z(df)
        if self.balance:
            k = self._bal_keys(df)
            z = z * np.stack([self.bal.get(kk, self.bal_glob) for kk in k])
        if self.objscale:
            h = self.history
            lk = causal_log_kappa(h.norad.to_numpy(), (h.t_k + h.tau).to_numpy(), self._hlogr,
                                  df.norad.to_numpy(), df.t_k.to_numpy(), self.m_dev, *self.ks_n0)
            z = z * np.exp(lk)[:, None]
        return z

    def fit(self, dev, cal, alpha):
        self.alpha = alpha
        self.scale.fit(dev)
        if self.objscale:
            h = self.history
            r = (np.abs(h[list(AXES)].to_numpy()) / self.scale.z(h)).max(1)
            self._hlogr = np.log(r + 1e-9)
            rd = (np.abs(dev[list(AXES)].to_numpy()) / self.scale.z(dev)).max(1)
            self.m_dev = float(np.median(np.log(rd + 1e-9)))
        self.decay_edges = np.quantile(np.log10(np.abs(dev.adot_hat.to_numpy()) + 1e-12), [1 / 3, 2 / 3])
        if self.balance:
            # axis balancing on DEV: per (horizon x altitude x decay class) cell, scale each axis so that its
            # normalised error has the same 90th percentile; the joint conformal step on CAL is unchanged
            self.bal = {}
            zr = np.abs(dev[list(AXES)].to_numpy()) / self.scale.z(dev)
            q = np.quantile(zr, 0.9, axis=0)
            self.bal_glob = q / q.max()
            kd = self._bal_keys(dev)
            for kk in np.unique(kd):
                m_ = kd == kk
                if m_.sum() >= 300:
                    qq = np.quantile(zr[m_], 0.9, axis=0)
                    self.bal[kk] = qq / qq.max()
        z = self._z(cal)
        self.cal_s = (np.abs(cal[list(AXES)].to_numpy()) / z).max(1)
        k = group_keys(cal, self.groups, self.decay_edges)
        kh = group_keys(cal, "h0")
        # groups with too few calibration scores fall back to horizon-only groups
        cnt = pd.Series(k).value_counts()
        self.small = set(cnt.index[cnt < self.min_group])
        self.cal_k = self._fallback(k, kh)
        self.cal_storm = cal.kp_win.to_numpy() >= 5.0
        self.cal_ck = group_keys(cal, self.sg_coarse)
        self.sg_extra = None
        if self.storm_guard and self.sg_dev_seed:
            dst = dev[dev.kp_win.to_numpy() >= 5.0]
            if len(dst):
                self.sg_extra = ((np.abs(dst[list(AXES)].to_numpy()) / self._z(dst)).max(1), group_keys(dst, self.sg_coarse))
        return self

    def _fallback(self, k, kh):
        return np.where(np.isin(k, list(self.small)), -1 - (kh // 10), k)

    def predict(self, test):
        z = self._z(test)
        s = (np.abs(test[list(AXES)].to_numpy()) / z).max(1)
        k = self._fallback(group_keys(test, self.groups, self.decay_edges), group_keys(test, "h0"))
        if self.storm_guard:
            q = run_online_sg(TRACKERS[self.tracker](self.alpha), s, k, test.t_k.to_numpy(),
                              (test.t_k + test.tau).to_numpy(), self.cal_s, self.cal_k,
                              test.kp_win.to_numpy() >= 5.0, self.cal_storm, group_keys(test, self.sg_coarse), self.cal_ck,
                              extra=self.sg_extra, mode=self.sg_mode,
                              trig=None if self.sg_trig_kp is None else (test.kp_now.fillna(0).to_numpy() >= self.sg_trig_kp))
        else:
            q = run_online(TRACKERS[self.tracker](self.alpha), s, k, test.t_k.to_numpy(),
                           (test.t_k + test.tau).to_numpy(), self.cal_s, self.cal_k)
        half = q[:, None] * z
        return regions(test, half)


def regions(test, half):
    e = test[list(AXES)].to_numpy()
    cov_ax = np.abs(e) <= half
    return {"half": half, "covered": cov_ax.all(1), "cov_ax": cov_ax,
            "log_volume": np.log(2 * half).sum(1), "width_S": 2 * half[:, 1],
            "lo_S": -half[:, 1], "hi_S": half[:, 1]}


def winkler_axes(test, res, alpha):
    e = test[list(AXES)].to_numpy()
    h = res["half"]
    w = 2 * h + (2 / alpha) * np.maximum(np.abs(e) - h, 0.0)
    return w   # n x 3 (R, S, W)


class MSISLookupScale(LookupScale):
    """Post hoc (2026-12-11) physics-density comparator: RMS lookup per horizon x altitude x tertile of the NRLMSIS
    density anomaly (log density at issue time minus its development median in the same altitude band)."""
    def __init__(self, min_n=30):
        super().__init__(False, min_n)

    def _anom(self, df):
        from .msis_feature import log_density
        lr = log_density(df.t_k.to_numpy(), df.alt_km.to_numpy())
        a = np.clip(np.searchsorted(ALT, df.alt_km.to_numpy(), side="right") - 1, 0, len(ALT) - 2)
        return lr - np.array([self.med.get(x, np.nan) for x in a]), a, lr

    def fit(self, dev):
        from .msis_feature import log_density
        lr = log_density(dev.t_k.to_numpy(), dev.alt_km.to_numpy())
        a = np.clip(np.searchsorted(ALT, dev.alt_km.to_numpy(), side="right") - 1, 0, len(ALT) - 2)
        self.med = pd.Series(lr).groupby(a).median().to_dict()
        an = lr - np.array([self.med[x] for x in a])
        self.edges = np.quantile(an, [1 / 3, 2 / 3])
        k = _strata(dev) * 10 + np.digitize(an, self.edges)
        e2 = dev[list(AXES)].to_numpy() ** 2
        self.glob = np.sqrt(e2.mean(0))
        d = pd.DataFrame(e2, columns=AXES); d["k"] = k; g = d.groupby("k"); rms = np.sqrt(g.mean()); n = g.size()
        self.tab = {kk: rms.loc[kk].to_numpy() for kk in rms.index if n.loc[kk] >= self.min_n}
        self.base = LookupScale(False, self.min_n).fit(dev)
        return self

    def z(self, df):
        an, a, lr = self._anom(df)
        an = np.nan_to_num(an, nan=0.0)
        k = _strata(df) * 10 + np.digitize(an, self.edges)
        fb = self.base.z(df); out = np.empty((len(df), 3))
        for i, kk in enumerate(k):
            out[i] = self.tab.get(kk, fb[i])
        return out
