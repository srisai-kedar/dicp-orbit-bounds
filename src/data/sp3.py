"""Minimal SP3-c/d reader and ITRF -> TEME conversion for precise-orbit truth (e.g. Swarm)."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

GPS_UTC_LEAP = 18.0  # seconds, valid 2017-01-01 onward


def _open(path):
    path = Path(path)
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path)


def read_sp3(paths, sat_id: str | None = None):
    """Return (jd_utc, pos_itrf_m) for one satellite id (e.g. 'L47'); first id in file if None."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    T, P = [], []
    for p in paths:
        time_sys = "GPS"
        cur = None
        with _open(p) as f:
            for line in f:
                if line.startswith("%c") and time_sys == "GPS":
                    ts = line[9:12].strip()
                    if ts in ("UTC", "GPS", "TAI"):
                        time_sys = ts
                if line.startswith("*  "):
                    y, mo, d, h, mi = (int(x) for x in line[3:].split()[:5])
                    s = float(line[3:].split()[5])
                    cur = _jd(y, mo, d, h, mi, s)
                    if time_sys == "GPS":
                        cur -= GPS_UTC_LEAP / 86400.0
                    elif time_sys == "TAI":
                        cur -= (GPS_UTC_LEAP + 19.0) / 86400.0
                elif line.startswith("P") and cur is not None:
                    sid = line[1:4]
                    if sat_id is None:
                        sat_id = sid
                    if sid != sat_id:
                        continue
                    x, y_, z = (float(v) for v in line[4:46].split()[:3])
                    if abs(x) < 1e-6 and abs(y_) < 1e-6:
                        continue
                    T.append(cur)
                    P.append((x * 1e3, y_ * 1e3, z * 1e3))
    T = np.asarray(T); P = np.asarray(P)
    o = np.argsort(T)
    T, idx = np.unique(T[o], return_index=True)
    return T, P[o][idx]


def _jd(y, mo, d, h, mi, s):
    a = (14 - mo) // 12
    yy = y + 4800 - a
    mm = mo + 12 * a - 3
    jdn = d + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045
    return jdn - 0.5 + (h + mi / 60 + s / 3600) / 24


import os as _os
_LOCAL_GAP = bool(_os.environ.get("INTERP_LOCAL_GAP"))


def interp_positions(T, P, t, order: int = 8):
    """Lagrange interpolation of SP3 positions at times t (JD). NaN where t is outside data or in a gap."""
    t = np.asarray(t, float)
    out = np.full((len(t), 3), np.nan)
    if len(T) < order + 1:
        return out
    dt_nom = np.median(np.diff(T))
    i = np.searchsorted(T, t)
    h = order // 2
    for k, (tk, ik) in enumerate(zip(t, i)):
        lo = ik - h
        hi = lo + order + 1
        if lo < 0 or hi > len(T):
            continue
        tt = T[lo:hi]
        if _LOCAL_GAP:   # amendment F1 (COSMIC-2 only): gap test on local spacing, for series with mixed 10 s / 60 s sampling
            dd = np.diff(tt)
            if dd.max() > 2.5 * np.median(dd) or dd.max() > 180.0 / 86400:
                continue
        elif (tt[-1] - tt[0]) > (order + 0.5) * dt_nom:
            continue  # data gap
        x = (tt - tk) * 86400.0
        w = np.ones(len(tt))
        for a in range(len(tt)):
            for b in range(len(tt)):
                if a != b:
                    w[a] *= (0.0 - x[b]) / (x[a] - x[b])
        out[k] = w @ P[lo:hi]
    return out


def itrf_to_teme(jd_utc: np.ndarray, pos_itrf: np.ndarray) -> np.ndarray:
    from astropy import units as u
    from astropy.coordinates import ITRS, TEME, CartesianRepresentation
    from astropy.time import Time
    from astropy.utils import iers
    iers.conf.auto_download = False
    t = Time(jd_utc, format="jd", scale="utc")
    itrs = ITRS(CartesianRepresentation(pos_itrf.T * u.m), obstime=t)
    teme = itrs.transform_to(TEME(obstime=t))
    return teme.cartesian.xyz.to_value(u.m).T
