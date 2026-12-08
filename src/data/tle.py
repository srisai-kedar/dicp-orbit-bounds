"""TLE loading, SGP4 propagation and RSW error geometry.

All times are handled as Julian dates (UTC) split into whole + fraction as sgp4 expects.
Positions are in TEME, metres.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sgp4.api import Satrec, SatrecArray, WGS72

MU = 3.986004418e14          # m^3/s^2
R_E = 6378.137e3             # m
DAY = 86400.0


def _rows_from_text(text: str):
    lines = [l.rstrip() for l in text.splitlines() if l.strip()]
    i = 0
    while i < len(lines) - 1:
        if lines[i].startswith("1 ") and lines[i + 1].startswith("2 "):
            yield lines[i], lines[i + 1]
            i += 2
        else:
            i += 1


def load_tles(paths) -> pd.DataFrame:
    """Load TLEs from Space-Track exports (.json/.csv with TLE_LINE1/TLE_LINE2) or 2LE/3LE text.

    Returns one row per unique (norad, epoch) with parsed elements.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    pairs = []
    meta = []
    for p in paths:
        p = Path(p)
        if p.suffix.lower() == ".json":
            recs = json.loads(p.read_text())
            for r in recs:
                pairs.append((r["TLE_LINE1"], r["TLE_LINE2"]))
                meta.append({"object_type": r.get("OBJECT_TYPE"), "object_name": r.get("OBJECT_NAME"),
                             "rcs_size": r.get("RCS_SIZE")})
        elif p.suffix.lower() == ".csv":
            df = pd.read_csv(p)
            for _, r in df.iterrows():
                pairs.append((r["TLE_LINE1"], r["TLE_LINE2"]))
                meta.append({"object_type": r.get("OBJECT_TYPE"), "object_name": r.get("OBJECT_NAME"),
                             "rcs_size": r.get("RCS_SIZE")})
        else:
            for l1, l2 in _rows_from_text(p.read_text()):
                pairs.append((l1, l2))
                meta.append({"object_type": None, "object_name": None, "rcs_size": None})
    rows = []
    for (l1, l2), m in zip(pairs, meta):
        try:
            s = Satrec.twoline2rv(l1, l2, WGS72)
        except Exception:
            continue
        n_rad_s = s.no_kozai / 60.0
        a = (MU / n_rad_s ** 2) ** (1.0 / 3.0)
        rows.append(dict(norad=int(s.satnum), jd=s.jdsatepoch, fr=s.jdsatepochF,
                         epoch=s.jdsatepoch + s.jdsatepochF, line1=l1, line2=l2,
                         n=n_rad_s, a=a, alt_km=(a - R_E) / 1e3, perigee_km=(a * (1 - s.ecco) - R_E) / 1e3,
                         ecc=s.ecco, inc=s.inclo, bstar=s.bstar,
                         ndot_tle=s.ndot,  # rad/min^2 (TLE field = ndot/2)
                         **m))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["norad", "epoch"]).drop_duplicates(["norad", "epoch"], keep="last")
    return df.reset_index(drop=True)


def satrecs(df: pd.DataFrame):
    return [Satrec.twoline2rv(l1, l2, WGS72) for l1, l2 in zip(df.line1, df.line2)]


def propagate_matrix(sats, jd: np.ndarray, fr: np.ndarray):
    """Propagate every satrec to every time. Returns r (n_sat, n_t, 3) in metres and error codes."""
    arr = SatrecArray(sats)
    e, r, v = arr.sgp4(np.asarray(jd, float), np.asarray(fr, float))
    return r * 1e3, v * 1e3, e


def propagate_single(sat, jd, fr):
    e, r, v = sat.sgp4_array(np.asarray(jd, float), np.asarray(fr, float))
    return r * 1e3, v * 1e3, e


def rsw_components(dr: np.ndarray, r_ref: np.ndarray, v_ref: np.ndarray) -> np.ndarray:
    """Project error vectors dr (N,3) onto the radial / along-track / cross-track frame of (r_ref, v_ref)."""
    R = r_ref / np.linalg.norm(r_ref, axis=1, keepdims=True)
    W = np.cross(r_ref, v_ref)
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    S = np.cross(W, R)
    return np.stack([(dr * R).sum(1), (dr * S).sum(1), (dr * W).sum(1)], axis=1)


def split_jd(t: np.ndarray):
    t = np.asarray(t, float)
    jd = np.floor(t - 0.5) + 0.5
    return jd, t - jd


def decay_rate_history(epochs: np.ndarray, a: np.ndarray, ndot_tle: np.ndarray, n: np.ndarray,
                       window_days: float, min_tles: int) -> np.ndarray:
    """Semi-major-axis decay rate (m/s) at each TLE epoch using ONLY TLEs at or before that epoch.

    Robust linear fit of mean semi-major axis over [t_k - window, t_k]. Falls back to the TLE's own
    mean-motion derivative when too few past TLEs exist: adot = -(2/3) a ndot / n with ndot = 2*ndot_tle.
    """
    out = np.empty(len(epochs))
    j0 = 0
    for k in range(len(epochs)):
        while epochs[j0] < epochs[k] - window_days:
            j0 += 1
        t = epochs[j0:k + 1]
        if len(t) >= min_tles and (t[-1] - t[0]) > 0.3:
            x = (t - t[-1]) * DAY
            y = a[j0:k + 1]
            A = np.vstack([x, np.ones_like(x)]).T
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            out[k] = coef[0]
        else:
            ndot = 2.0 * ndot_tle[k] / 3600.0          # rad/min^2 -> rad/s^2 (per min^2 -> /60^2)
            out[k] = -(2.0 / 3.0) * a[k] * ndot / n[k]
    return out
