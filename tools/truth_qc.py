"""Truth QC (amendment D1): for every TLE, compare the precise orbit with SGP4 at the TLE's own epoch (tau = 0).
A reference orbit that is correct must agree with a fresh TLE to within tens of km. Writes per-TLE residuals."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sgp4.api import Satrec, WGS72
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.groops import gcrs_to_teme, read_orbit_dir  # noqa: E402
tle = json.load(open(sys.argv[1])); orb = Path(sys.argv[2]); sats = json.loads(sys.argv[3]); out = []
by = {}
for r in tle:
    s = Satrec.twoline2rv(r["TLE_LINE1"], r["TLE_LINE2"], WGS72); by.setdefault(s.satnum, []).append(s)
for name, nid in sats.items():
    T, P = read_orbit_dir(orb / name); P = gcrs_to_teme(T, P) / 1e3
    for s in by.get(nid, []):
        jd = s.jdsatepoch + s.jdsatepochF
        i = np.searchsorted(T, jd)
        if i == 0 or i >= len(T) or T[i] - T[i - 1] > 2 / 1440:
            continue
        w = (jd - T[i - 1]) / (T[i] - T[i - 1]); pt = P[i - 1] * (1 - w) + P[i] * w
        e, p, v = s.sgp4(s.jdsatepoch, s.jdsatepochF)
        if e == 0:
            out.append((name, jd, float(np.linalg.norm(np.array(p) - pt))))
pd.DataFrame(out, columns=["sat", "jd", "d_km"]).to_csv(sys.argv[4], index=False)
