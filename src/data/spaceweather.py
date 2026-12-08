"""CelesTrak SW-All.csv loader (3-hourly Kp, daily F10.7)."""
from __future__ import annotations

import numpy as np
import pandas as pd


class SpaceWeather:
    def __init__(self, t3h_jd: np.ndarray, kp3h: np.ndarray, day_jd: np.ndarray, f107: np.ndarray, ap_avg: np.ndarray):
        self.t = t3h_jd          # start of each 3-h interval (JD, UTC)
        self.kp = kp3h
        self.day = day_jd
        self.f107 = f107
        self.ap = ap_avg
        self._cummax_ready = False

    @classmethod
    def from_celestrak_csv(cls, path):
        df = pd.read_csv(path)
        df = df[df["DATA_TYPE"].isin(["OBS", "PRD", "PRM"]) if "DATA_TYPE" in df else slice(None)]
        dates = pd.to_datetime(df["DATE"])
        day_jd = dates.map(lambda d: d.to_julian_date()).to_numpy() - 0.0  # 00:00 UTC
        kp = df[[f"KP{i}" for i in range(1, 9)]].to_numpy(float) / 10.0
        t3 = (day_jd[:, None] + np.arange(8)[None, :] / 8.0).ravel()
        kp3 = kp.ravel()
        f107 = df["F10.7_OBS"].to_numpy(float) if "F10.7_OBS" in df else df["F10.7_ADJ"].to_numpy(float)
        ap = df["AP_AVG"].to_numpy(float)
        ok = np.isfinite(kp3)
        return cls(t3[ok], kp3[ok], day_jd, f107, ap)

    def kp_max(self, t0: np.ndarray, t1: np.ndarray) -> np.ndarray:
        """Max 3-hourly Kp over intervals overlapping [t0, t1] (vectorised via sparse table)."""
        t0 = np.asarray(t0, float); t1 = np.asarray(t1, float)
        i0 = np.clip(np.searchsorted(self.t, t0, side="right") - 1, 0, len(self.t) - 1)
        i1 = np.clip(np.searchsorted(self.t, t1, side="right") - 1, 0, len(self.t) - 1)
        if not self._cummax_ready:
            self._build_sparse()
        L = i1 - i0 + 1
        k = np.floor(np.log2(np.maximum(L, 1))).astype(int)
        out = np.empty(len(t0))
        for kk in np.unique(k):
            m = k == kk
            out[m] = np.maximum(self._sp[kk][i0[m]], self._sp[kk][i1[m] - (1 << kk) + 1])
        return out

    def _build_sparse(self):
        sp = [self.kp.copy()]
        j = 1
        while (1 << j) <= len(self.kp):
            prev = sp[-1]
            half = 1 << (j - 1)
            sp.append(np.maximum(prev[:-half], prev[half:]))
            # pad to keep indexing simple
            sp[-1] = np.concatenate([sp[-1], np.full(len(self.kp) - len(sp[-1]), -np.inf)])
            j += 1
        self._sp = sp
        self._cummax_ready = True

    def f107_at(self, t: np.ndarray) -> np.ndarray:
        i = np.clip(np.searchsorted(self.day, np.asarray(t), side="right") - 2, 0, len(self.day) - 1)
        return self.f107[i]   # previous day's observed flux (known at time t)
