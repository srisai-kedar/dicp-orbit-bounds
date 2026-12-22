"""Post hoc (2026-12-23, review findings 5 and 11): illustrative screening case study, May 2024 storm.

For every test-9 forecast (plan v10 data, >= 300-forecast rule) issued 2024-05-06..2024-05-20, the spacecraft's box is
centred on its SGP4 prediction at the label time. Every catalogue object with mean motion 13.5-16.0 rev/day is
propagated with SGP4 from its latest element set issued at or before the forecast time (at most 3 days old), and we
count the objects whose predicted position lies inside the box (RSW frame of the prediction). These counts are
"alerts" in the sense of a box screen. The catalogue objects have no precise orbits, so nothing here says the box
would have contained the other object's true position: the study only counts alerts and checks the SATCAT-density
conversion used for the expected-alert endpoint (density x box volume).

python -I evaluation/screen_may2024.py <samples a10> <samples a01|-> <catalog csv.gz> <tle_gold json> <gold csv> <out txt>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sgp4.api import Satrec, SatrecArray, WGS72, jday  # noqa: E402
from src.data.tle import load_tles, satrecs, propagate_single, rsw_components, split_jd  # noqa: E402

S10, S01, CAT, TLEJ, GOLD, OUT = sys.argv[1:7]
RE, MU = 6378.137, 398600.4418
X = 2 * np.pi / 1440.0
T0 = 2460436.5            # 2024-05-06 00:00 UT
T1 = T0 + 14               # 2024-05-20 00:00 UT
out = []; P = lambda *a: (print(*a, flush=True), out.append(" ".join(map(str, a))))


def load_samples(p):
    s = pd.read_csv(p)
    n = s.gold_sat.value_counts(); s = s[s.gold_sat.isin(n[n >= 300].index)]          # plan v10 rule
    return s[(s.t_k >= T0) & (s.t_k < T1)].reset_index(drop=True)


s10 = load_samples(S10)
s01 = load_samples(S01) if S01 != "-" else None
MS = [c[3:] for c in s10.columns if c.startswith("hR|")]
P(f"forecasts issued 2024-05-06..19: {len(s10)}, storm (Kp_win>=5) {(s10.kp_win >= 5).sum()}, spacecraft {s10.gold_sat.nunique()}, issue times {s10.t_k.nunique()}")

# spacecraft predictions at label time
tl = load_tles([TLEJ]); tl = tl.sort_values(["norad", "epoch"]).reset_index(drop=True)
sat_of = {}
for nid, g in tl.groupby("norad"):
    sat_of[nid] = (g.epoch.to_numpy(), satrecs(g))
def predict(df):
    r = np.full((len(df), 3), np.nan); v = np.full((len(df), 3), np.nan)
    for (nid, tk), idx in df.groupby(["norad", "t_k"]).groups.items():
        ep, ss = sat_of[nid]; k = int(np.argmin(abs(ep - tk)))
        if abs(ep[k] - tk) > 1e-6: continue
        jd, fr = split_jd(tk + df.loc[idx, "tau"].to_numpy())
        rr, vv, e = propagate_single(ss[k], jd, fr); ok = e == 0
        r[np.asarray(idx)[ok]] = rr[ok] / 1e3; v[np.asarray(idx)[ok]] = vv[ok] / 1e3
    return r, v

# catalogue
c = pd.read_csv(CAT); c["ep"] = pd.to_datetime(c.epoch)
c["jd"] = c.ep.map(lambda t: sum(jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond * 1e-6)))
c = c.sort_values(["norad_id", "jd"]).reset_index(drop=True)
a = (MU / (c.mean_motion.to_numpy() * 2 * np.pi / 86400) ** 2) ** (1 / 3)
c["hp"] = a * (1 - c.eccentricity) - RE; c["ha"] = a * (1 + c.eccentricity) - RE
CS = []
for r in c.itertuples(index=False):
    s = Satrec(); jd, fr = r.jd // 1, r.jd % 1
    s.sgp4init(WGS72, "i", int(r.norad_id) % 100000, r.jd - 2433281.5, float(r.bstar), float(r.mean_motion_dot) * X / 1440.0,
               0.0, float(r.eccentricity), np.radians(r.arg_perigee), np.radians(r.inclination), np.radians(r.mean_anomaly),
               float(r.mean_motion) * X, np.radians(r.raan)); CS.append(s)
P(f"catalogue element sets {len(c)}, objects {c.norad_id.nunique()} (epochs 2024-05-05..19, 13.5-16.0 rev/day)")
c_norad = c.norad_id.to_numpy(); c_jd = c.jd.to_numpy(); c_hp = c.hp.to_numpy(); c_ha = c.ha.to_numpy()
c_des = c.intl_designator.astype(str).str[:5].to_numpy()   # launch year + number, e.g. "19037"
starts = np.r_[0, np.flatnonzero(np.diff(c_norad)) + 1]; ends = np.r_[starts[1:], len(c)]
PARTNER = {31698: [36605], 36605: [31698]}   # TerraSAR-X / TanDEM-X fly in close formation (a few hundred metres)
own_des = {}
for nid in s10.norad.unique():
    m = c_norad == nid; own_des[nid] = c_des[m][0] if m.any() else None


def latest_index(tk):
    """Index of each object's latest element set with epoch <= tk and age <= 3 d."""
    idx = []
    for s_, e_ in zip(starts, ends):
        j = s_ + np.searchsorted(c_jd[s_:e_], tk + 1e-9, side="right") - 1
        if j >= s_ and tk - c_jd[j] <= 3: idx.append(j)
    return np.array(idx, int)


def counts(df, r, v, methods, band=150.0):
    res = {m: np.zeros(len(df)) for m in methods}; comp = {m: np.zeros(len(df)) for m in methods}
    alt = np.linalg.norm(r, axis=1) - RE
    for tk, g in df.groupby("t_k").groups.items():
        g = np.asarray(g); g = g[np.isfinite(alt[g])]
        if not len(g): continue
        J = latest_index(tk)
        lo, hi = alt[g].min() - band, alt[g].max() + band
        J = J[(c_hp[J] <= hi) & (c_ha[J] >= lo)]
        nid = df.norad.iloc[g[0]]; J = J[c_norad[J] != nid]
        if not len(J): continue
        tt = tk + df.tau.to_numpy()[g]; jd, fr = split_jd(tt)
        e, ro, _ = SatrecArray([CS[j] for j in J]).sgp4(jd, fr)        # (nobj, ntimes, 3) km
        for col, i in enumerate(g):
            ok = e[:, col] == 0
            d = ro[ok, col, :] - r[i]
            near = np.linalg.norm(d, axis=1) < 3000
            if not near.any(): continue
            w = np.abs(rsw_components(d[near], np.repeat(r[i][None], near.sum(), 0), np.repeat(v[i][None], near.sum(), 0)))
            same = (c_des[J][ok][near] == own_des.get(nid)) | np.isin(c_norad[J][ok][near], PARTNER.get(nid, []))
            for m in methods:
                h = np.array([df[f"hR|{m}"].iat[i], df[f"hS|{m}"].iat[i], df[f"hW|{m}"].iat[i]]) / 1e3
                inside = (w <= h).all(1)
                res[m][i] = inside.sum(); comp[m][i] = (inside & same).sum()
    return res, comp


# SATCAT shell density, as in evaluation/v10_analysis.py
sc = pd.read_csv("data/raw/satcat.csv"); sc = sc[(sc.ORBIT_CENTER == "EA") & sc.PERIGEE.notna() & sc.APOGEE.notna()]
sc["L"] = pd.to_datetime(sc.LAUNCH_DATE, errors="coerce"); sc["D"] = pd.to_datetime(sc.DECAY_DATE, errors="coerce")
edges = np.arange(200, 1201, 5.0); shell = 4 / 3 * np.pi * ((RE + edges[1:]) ** 3 - (RE + edges[:-1]) ** 3)
ss = sc[(sc.L < "2024-12-31") & ((sc.D.isna()) | (sc.D > "2024-01-01"))]; n = np.zeros(len(shell))
for hp, ha in zip(ss.PERIGEE.to_numpy(float), ss.APOGEE.to_numpy(float)):
    lo, hi = max(hp, 200), min(ha, 1200)
    if hi < 200 or lo > 1200: continue
    if hi - lo < 5: n[min(int((lo - 200) // 5), len(n) - 1)] += 1; continue
    n += np.clip(np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo), 0, None) / (hi - lo)
rho = n / shell


def report(df, tag):
    r, v = predict(df); ok = np.isfinite(r[:, 0])
    P(f"\n== {tag}: forecasts with a spacecraft prediction {ok.sum()} of {len(df)}")
    res, comp = counts(df, r, v, MS)
    alt = np.linalg.norm(r, axis=1) - RE
    dens = rho[np.clip(np.searchsorted(edges, np.nan_to_num(alt, nan=500)) - 1, 0, len(rho) - 1)]
    rows = []
    for grp, sel in (("storm Kp_win>=5", (df.kp_win >= 5).to_numpy() & ok), ("quiet Kp_win<5", (df.kp_win < 5).to_numpy() & ok)):
        P(f"  {grp}: n={sel.sum()}, spacecraft {df.gold_sat[sel].nunique()}")
        for m in MS:
            vol = 8 * df[f"hR|{m}"].to_numpy() * df[f"hS|{m}"].to_numpy() * df[f"hW|{m}"].to_numpy() / 1e9
            exp_ = (dens * vol)[sel]; obs = res[m][sel]; cmp_ = comp[m][sel]
            cov = df[f"c|{m}"].to_numpy()[sel].mean()
            P(f"    {m:28s} cov {cov:.3f}  alerts/forecast observed {obs.mean():.4f} (formation/same-launch {cmp_.mean():.4f}, "
              f"others {(obs - cmp_).mean():.4f}, total others {int((obs - cmp_).sum())})  density-predicted {exp_.mean():.4f}  forecasts with >=1 alert {(obs > 0).mean():.4f}")
            rows.append(dict(tag=tag, grp=grp, method=m, n=int(sel.sum()), cov=cov, obs=obs.mean(), comp=cmp_.mean(), others=int((obs - cmp_).sum()), exp=exp_.mean()))
    # per spacecraft, storm, for the main pair
    for m in ("KpLookup+bal|rolling", "KpLookup+bal|rolling+sg"):
        if m not in MS: continue
        sel = (df.kp_win >= 5).to_numpy() & ok
        t = pd.DataFrame({"sat": df.gold_sat[sel], "obs": res[m][sel], "comp": comp[m][sel]}).groupby("sat").agg(n=("obs", "size"), obs=("obs", "mean"), comp=("comp", "mean"))
        P(f"  per spacecraft, storm, {m}:\n" + t.round(4).to_string())
    return rows


rows = report(s10, "alpha=0.10 (90% boxes)")
if s01 is not None:
    rows += report(s01, "alpha=0.01 (99% boxes)")
pd.DataFrame(rows).to_csv(Path(OUT).with_suffix(".csv"), index=False)
open(OUT, "w").write("\n".join(out) + "\n")
