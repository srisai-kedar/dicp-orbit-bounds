"""Reader for TU Graz ITSG reduced-dynamic orbits (GROOPS ASCII, or the thinned CSV made by tools/fetch_data.py).

Positions are in the celestial (quasi-inertial, IERS2010/IAU2006) frame, time is GPS MJD. We treat the frame as
GCRS and convert interpolated truth positions to TEME with astropy; frame-realisation differences are at the
metre level, three orders of magnitude below the km-level TLE errors studied.
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

GPS_UTC = 18.0 / 86400.0   # valid from 2017-01-01 only; kept for reference

# GPS - UTC in seconds, by GPS MJD (IERS Bulletin C). Bug fix 2026-12-08 (amendment C1): the reader used a fixed 18 s,
# which is exact for every date from 2017-01-01 (all v1/v2 development and confirmatory data) but wrong before 2017.
_LEAP = [(51179, 13.0), (53736, 14.0), (54832, 15.0), (56109, 16.0), (57204, 17.0), (57754, 18.0)]


def gps_minus_utc(mjd_gps):
    mjd_gps = np.asarray(mjd_gps, float)
    out = np.full(mjd_gps.shape, 13.0)
    for m0, v in _LEAP:
        out[mjd_gps >= m0] = v
    return out / 86400.0


def read_orbit_dir(path) -> tuple[np.ndarray, np.ndarray]:
    files = sorted(Path(path).glob("*.gz"))
    T, P = [], []
    for f in files:
        with gzip.open(f, "rt") as fh:
            for line in fh:
                p = line.replace(",", " ").split()
                if len(p) < 4:
                    continue
                try:
                    T.append(float(p[0])); P.append((float(p[1]), float(p[2]), float(p[3])))
                except ValueError:
                    continue
    T = np.asarray(T); T = T + 2400000.5 - gps_minus_utc(T)        # JD UTC
    P = np.asarray(P)
    o = np.argsort(T)
    T, idx = np.unique(T[o], return_index=True)
    return T, P[o][idx]


def gcrs_to_teme(jd_utc: np.ndarray, pos: np.ndarray, chunk: int = 50_000) -> np.ndarray:
    from astropy import units as u
    from astropy.coordinates import GCRS, TEME, CartesianRepresentation
    from astropy.time import Time
    from astropy.utils import iers
    iers.conf.auto_download = False
    out = np.empty_like(pos)
    for i in range(0, len(pos), chunk):
        t = Time(jd_utc[i:i + chunk], format="jd", scale="utc")
        c = GCRS(CartesianRepresentation(pos[i:i + chunk].T * u.m), obstime=t)
        out[i:i + chunk] = c.transform_to(TEME(obstime=t)).cartesian.xyz.to_value(u.m).T
    return out
