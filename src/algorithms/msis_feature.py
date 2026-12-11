"""Post hoc (2026-12-11) physics-density comparator: NRLMSIS 2.0 total mass density at the object's altitude at forecast
issue time (pymsis; daily F10.7 of the previous day, 81-day centred mean, daily Ap from CelesTrak SW-All.csv;
latitude 0, longitude 0, local-time effects ignored). Cached on (3-hour bin, 5-km altitude bin)."""
import numpy as np, pandas as pd
_SW = None


def _sw():
    global _SW
    if _SW is None:
        s = pd.read_csv("data/raw/dicp_raw/spaceweather/SW-All.csv", usecols=["DATE", "AP_AVG", "F10.7_OBS", "F10.7_OBS_CENTER81"])
        s["DATE"] = pd.to_datetime(s.DATE); _SW = s.set_index("DATE").sort_index().ffill()
    return _SW


def log_density(t_jd, alt_km):
    import pymsis
    tb = np.floor(np.asarray(t_jd) * 8) / 8; ab = np.round(np.asarray(alt_km) / 5) * 5
    key = pd.DataFrame({"t": tb, "a": ab}); u = key.drop_duplicates().reset_index(drop=True)
    dates = pd.to_datetime(u.t - 2440587.5, unit="D")
    sw = _sw(); day = dates.dt.floor("D")
    f107 = sw["F10.7_OBS"].reindex(day - pd.Timedelta(days=1), method="ffill").to_numpy()
    f107a = sw["F10.7_OBS_CENTER81"].reindex(day, method="ffill").to_numpy()
    ap = sw["AP_AVG"].reindex(day, method="ffill").to_numpy()
    aps = np.tile(ap[:, None], (1, 7))
    out = pymsis.calculate(dates.to_numpy().astype("datetime64[s]"), np.zeros(len(u)), np.zeros(len(u)), u.a.to_numpy(),
                           f107s=f107, f107as=f107a, aps=aps, version=2.0)
    u["lr"] = np.log10(np.squeeze(out)[..., 0])
    return key.merge(u, on=["t", "a"], how="left").lr.to_numpy()
