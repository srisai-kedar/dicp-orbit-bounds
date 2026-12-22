"""Online conformal recalibration with delayed labels (v2 engine).

Every method shares one causal event loop: before a forecast issued at t_pred is answered, all scores whose
label time is <= t_pred are fed back (in label-time order). Trackers keep per-group state.

Trackers
  Static        split conformal quantile of the calibration scores (no updating)
  Rolling       conformal quantile of the last W causally observed scores (weights 1 on the last W)
  NexCP         Barber et al. (2023) non-exchangeable CP with exponential weights rho^age on the buffer
  ACI           Gibbs & Candes (2021), alpha_t += gamma (alpha - err), optional anti-windup clip
  AgACI         Zaffran et al. (2022): ACI experts over a gamma grid, aggregated by exponentially weighted
                pinball loss (EWA on threshold experts; weights updated as labels arrive)
  PID           Angelopoulos, Candes & Tibshirani (2023) quantile tracking (P) + saturating integrator (I),
                learning rate scaled by the largest recent score (no scorecaster)
"""
from __future__ import annotations

from collections import deque

import numpy as np


def _cq(sorted_b, a):
    n = len(sorted_b)
    k = int(np.ceil((n + 1) * (1 - a)))
    return sorted_b[min(max(k, 1), n) - 1] if n else np.inf


def _wq(vals, w, level):
    """Weighted quantile with the +inf point mass of weight 1 (Barber et al. 2023)."""
    o = np.argsort(vals)
    v, ww = vals[o], w[o]
    c = np.cumsum(ww) / (ww.sum() + 1.0)
    i = np.searchsorted(c, level, side="left")
    return v[i] if i < len(v) else v[-1]


class _Base:
    def __init__(self, alpha, window=2000):
        self.alpha, self.window = alpha, window
        self.buf = {}

    def seed(self, g, scores):
        self.buf[g] = deque(np.asarray(scores, float)[-self.window:].tolist(), maxlen=self.window)

    def observe(self, g, s, q_used):
        self.buf[g].append(s)

    def threshold(self, g):
        raise NotImplementedError


class Static(_Base):
    def seed(self, g, scores):
        super().seed(g, scores)
        self.q0 = getattr(self, "q0", {})
        self.q0[g] = _cq(np.sort(np.asarray(scores, float)), self.alpha)

    def observe(self, g, s, q_used):
        pass

    def threshold(self, g):
        return self.q0[g]


class Rolling(_Base):
    def threshold(self, g):
        return _cq(np.sort(np.fromiter(self.buf[g], float)), self.alpha)


class NexCP(_Base):
    def __init__(self, alpha, window=2000, rho=0.999):
        super().__init__(alpha, window)
        self.rho = rho

    def threshold(self, g):
        b = np.fromiter(self.buf[g], float)
        w = self.rho ** np.arange(len(b))[::-1]
        return _wq(b, w, 1 - self.alpha)


class ACI(_Base):
    def __init__(self, alpha, window=2000, gamma=0.005, clip=True):
        super().__init__(alpha, window)
        self.gamma, self.clip, self.a = gamma, clip, {}

    def seed(self, g, scores):
        super().seed(g, scores)
        self.a[g] = self.alpha

    def observe(self, g, s, q_used):
        self.a[g] += self.gamma * (self.alpha - float(s > q_used))
        if self.clip:
            self.a[g] = min(max(self.a[g], 0.1 * self.alpha), 1.0)
        super().observe(g, s, q_used)

    def threshold(self, g):
        b = np.sort(np.fromiter(self.buf[g], float))
        q = _cq(b, min(max(self.a[g], 1e-4), 0.999))
        return q if np.isfinite(q) else b[-1]


class AgACI(_Base):
    GAMMAS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)

    def __init__(self, alpha, window=2000, eta=None):
        super().__init__(alpha, window)
        self.experts = [ACI(alpha, window, gam, clip=True) for gam in self.GAMMAS]
        self.logw, self.eta = {}, eta
        self.qexp = {}

    def seed(self, g, scores):
        super().seed(g, scores)
        for e in self.experts:
            e.seed(g, scores)
        self.logw[g] = np.zeros(len(self.experts))

    def threshold(self, g):
        qs = np.array([e.threshold(g) for e in self.experts])
        w = np.exp(self.logw[g] - self.logw[g].max())
        w /= w.sum()
        self._last = (g, qs)
        return float(np.dot(w, qs))

    def observe_with(self, g, s, q_used, q_experts):
        # pinball loss of each expert's threshold at level 1 - alpha; eta scaled by the score spread
        lev = 1 - self.alpha
        loss = np.where(s >= q_experts, lev * (s - q_experts), (1 - lev) * (q_experts - s))
        scale = np.median(np.fromiter(self.buf[g], float)) + 1e-9
        eta = self.eta if self.eta else 1.0 / scale
        self.logw[g] -= eta * loss
        for e, qe in zip(self.experts, q_experts):
            e.observe(g, s, qe)
        super().observe(g, s, q_used)


class PID(_Base):
    """Quantile tracking (P) plus a saturating integrator (I), Angelopoulos et al. (2023), no scorecaster.

    q_t = p_t + KI * B * tanh(I_t / csat), with p_{t+1} = p_t + lr * B * (err_t - alpha) and I_t = sum(err - alpha).
    B is the 90th percentile of the group's recent scores, which makes lr and KI scale-free.
    """

    def __init__(self, alpha, window=2000, lr=0.01, KI=0.1, csat=50.0):
        super().__init__(alpha, window)
        self.lr, self.KI, self.csat = lr, KI, csat
        self.p, self.I, self.B = {}, {}, {}

    def seed(self, g, scores):
        super().seed(g, scores)
        sc = np.asarray(scores, float)
        self.p[g] = _cq(np.sort(sc), self.alpha)
        self.I[g] = 0.0
        self.B[g] = float(np.quantile(sc, 0.9)) if len(sc) else 1.0

    def observe(self, g, s, q_used):
        err = float(s > q_used) - self.alpha
        self.p[g] = max(self.p[g] + self.lr * self.B[g] * err, 0.0)
        self.I[g] += err
        super().observe(g, s, q_used)
        if len(self.buf[g]) % 200 == 0:
            self.B[g] = float(np.quantile(np.fromiter(self.buf[g], float), 0.9))

    def threshold(self, g):
        # never below the 10th percentile of recent scores: a zero-width box is never a sensible forecast region
        floor = 0.1 * self.B[g]
        return max(self.p[g] + self.KI * self.B[g] * np.tanh(self.I[g] / self.csat), floor)


def run_online(tracker, test_scores, test_keys, t_pred, t_label, cal_scores, cal_keys, min_n=50):
    """Causal event loop. Returns the threshold used for each test point."""
    n = len(test_scores)
    q_out = np.empty(n)
    qexp_out = [None] * n if isinstance(tracker, AgACI) else None
    for g in np.unique(np.r_[cal_keys, test_keys]):
        s = cal_scores[cal_keys == g]
        if len(s) < min_n:
            s = cal_scores
        if len(s) > tracker.window:
            s = np.random.default_rng(0).choice(s, tracker.window, replace=False)
        tracker.seed(g, s)
    order_pred = np.argsort(t_pred, kind="stable")
    order_lab = np.argsort(t_label, kind="stable")
    i_l = 0
    for i in order_pred:
        tp = t_pred[i]
        while i_l < n and t_label[order_lab[i_l]] <= tp:
            j = order_lab[i_l]
            if qexp_out is not None:
                tracker.observe_with(test_keys[j], test_scores[j], q_out[j], qexp_out[j])
            else:
                tracker.observe(test_keys[j], test_scores[j], q_out[j])
            i_l += 1
        q_out[i] = tracker.threshold(test_keys[i])
        if qexp_out is not None:
            qexp_out[i] = tracker._last[1]
    return q_out


def run_online_sg(tracker, test_scores, test_keys, t_pred, t_label, cal_scores, cal_keys, test_storm, cal_storm,
                  test_ckeys, cal_ckeys, min_storm=30, window_storm=2000, min_n=50, extra=None, mode="abs", trig=None):
    """Storm guard (plan v7, chosen on already-seen data only): the base tracker's threshold, raised where needed to the
    conformal quantile of past storm-window scores (Kp_win >= 5) of the same coarse group (horizon x altitude band).
    A window's storm status is used only after its label has arrived, so the rule is causal. Groups with fewer than
    min_storm storm scores use the pooled storm scores of all groups; with fewer than min_storm pooled, no guard."""
    n = len(test_scores)
    q_out = np.empty(n)
    for g in np.unique(np.r_[cal_keys, test_keys]):
        s = cal_scores[cal_keys == g]
        if len(s) < min_n:
            s = cal_scores
        if len(s) > tracker.window:
            s = np.random.default_rng(0).choice(s, tracker.window, replace=False)
        tracker.seed(g, s)
    if mode in ("mult", "fixed"):   # 2026-12-22: ratio guard; "fixed" = inflation factor from calibration storms only, never updated
        return _run_online_sg_mult(tracker, test_scores, test_keys, t_pred, t_label, cal_scores, cal_keys, test_storm,
                                   cal_storm, test_ckeys, cal_ckeys, min_storm, window_storm, trig, fixed=(mode == "fixed"))
    sbuf, sall = {}, deque(maxlen=window_storm)
    if extra is not None:   # earlier (DEV) storm scores first, so CAL and test scores are the most recent
        for s_, c_ in zip(*extra):
            sbuf.setdefault(c_, deque(maxlen=window_storm)).append(float(s_)); sall.append(float(s_))
    for s_, c_ in zip(cal_scores[cal_storm], cal_ckeys[cal_storm]):
        sbuf.setdefault(c_, deque(maxlen=window_storm)).append(float(s_)); sall.append(float(s_))
    order_pred = np.argsort(t_pred, kind="stable")
    order_lab = np.argsort(t_label, kind="stable")
    i_l = 0
    a = tracker.alpha
    for i in order_pred:
        tp = t_pred[i]
        while i_l < n and t_label[order_lab[i_l]] <= tp:
            j = order_lab[i_l]
            tracker.observe(test_keys[j], test_scores[j], q_out[j])
            if test_storm[j]:
                sbuf.setdefault(test_ckeys[j], deque(maxlen=window_storm)).append(float(test_scores[j]))
                sall.append(float(test_scores[j]))
            i_l += 1
        q = tracker.threshold(test_keys[i])
        b = sbuf.get(test_ckeys[i])
        if trig is not None and not trig[i]:
            pass
        elif b is not None and len(b) >= min_storm:
            q = max(q, _cq(np.sort(np.fromiter(b, float)), a))
        elif len(sall) >= min_storm:
            q = max(q, _cq(np.sort(np.fromiter(sall, float)), a))
        q_out[i] = q
    return q_out


def _run_online_sg_mult(tracker, test_scores, test_keys, t_pred, t_label, cal_scores, cal_keys, test_storm, cal_storm,
                        test_ckeys, cal_ckeys, min_storm, window_storm, trig, fixed=False):
    """Multiplicative storm guard (candidate, 2026-12-22): keeps past storm-window ratios m = score / q0, where q0 is the
    base threshold in force when that forecast was issued, per coarse group, and issues q = q0 * max(1, CQ(m)).
    If m of a new storm window is exchangeable with the buffer, storm coverage >= 1 - alpha. trig (optional bool array):
    the guard is applied only to forecasts with trig True."""
    n = len(test_scores)
    q_out = np.empty(n); q0_out = np.empty(n)
    for g in np.unique(np.r_[cal_keys, test_keys]):
        s = cal_scores[cal_keys == g]
        if len(s) < 50:
            s = cal_scores
        if len(s) > tracker.window:
            s = np.random.default_rng(0).choice(s, tracker.window, replace=False)
        tracker.seed(g, s)
    sbuf, sall = {}, deque(maxlen=window_storm)
    for s_, g_, c_ in zip(cal_scores[cal_storm], cal_keys[cal_storm], cal_ckeys[cal_storm]):
        m_ = float(s_) / max(tracker.threshold(g_), 1e-12)
        sbuf.setdefault(c_, deque(maxlen=window_storm)).append(m_); sall.append(m_)
    order_pred = np.argsort(t_pred, kind="stable"); order_lab = np.argsort(t_label, kind="stable")
    i_l = 0; a = tracker.alpha
    for i in order_pred:
        tp = t_pred[i]
        while i_l < n and t_label[order_lab[i_l]] <= tp:
            j = order_lab[i_l]
            tracker.observe(test_keys[j], test_scores[j], q_out[j])
            if test_storm[j] and not fixed:
                m_ = float(test_scores[j]) / max(q0_out[j], 1e-12)
                sbuf.setdefault(test_ckeys[j], deque(maxlen=window_storm)).append(m_); sall.append(m_)
            i_l += 1
        q0 = tracker.threshold(test_keys[i]); q0_out[i] = q0; c = 1.0
        if trig is None or trig[i]:
            b = sbuf.get(test_ckeys[i])
            if b is not None and len(b) >= min_storm:
                c = max(1.0, _cq(np.sort(np.fromiter(b, float)), a))
            elif len(sall) >= min_storm:
                c = max(1.0, _cq(np.sort(np.fromiter(sall, float)), a))
        q_out[i] = q0 * c
    return q_out
