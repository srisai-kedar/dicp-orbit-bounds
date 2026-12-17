"""Post hoc (2026-12-10, external review): expected number of catalogue objects inside each storm-window box, i.e. false
screening alerts per forecast, at a matched 10% miss rate and at each method's own calibrated quantile. Spatial density
rho(h, year) from the SATCAT: objects launched before the end of the year and not decayed before its start, each spread
uniformly over the shell between its (last catalogued) perigee and apogee. alerts_i = rho(alt_i) * V_i.
usage: python -I evaluation/false_alerts.py"""
import glob, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
RE = 6378.137
sc = pd.read_csv("data/raw/satcat.csv")
sc = sc[(sc.ORBIT_CENTER == "EA") & sc.PERIGEE.notna() & sc.APOGEE.notna()]
sc["L"] = pd.to_datetime(sc.LAUNCH_DATE, errors="coerce"); sc["D"] = pd.to_datetime(sc.DECAY_DATE, errors="coerce")
edges = np.arange(200, 1201, 5.0); mid = 0.5 * (edges[1:] + edges[:-1])
shell = 4 / 3 * np.pi * ((RE + edges[1:]) ** 3 - (RE + edges[:-1]) ** 3)
def rho(year):
    s = sc[(sc.L < f"{year}-12-31") & ((sc.D.isna()) | (sc.D > f"{year}-01-01"))]
    n = np.zeros(len(mid))
    for hp, ha in zip(s.PERIGEE.to_numpy(float), s.APOGEE.to_numpy(float)):
        lo, hi = max(hp, 200), min(ha, 1200)
        if hi < 200 or lo > 1200: continue
        if hi - lo < 5: n[min(int((lo - 200) // 5), len(n) - 1)] += 1; continue
        ov = np.clip(np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo), 0, None); n += ov / (hi - lo)
    return n / shell   # objects per km^3
alt = pd.read_csv("results/per_sat_all_tests.csv")
T = {"test6": ("results/v7_qc", "DICP+bal|r500hdk+sg", ["KpLookup+bal|rolling+sg", "Lookup+bal|static+sg", "KpLookup+bal|r500hdk+sg"], "Test 6"),
     "test7": ("results/v8_qc", "DICP+bal|r500hdk+sg", ["KpLookup+bal|rolling+sg", "Lookup+bal|static+sg", "KpLookup+bal|r500hdk+sg"], "SATALT"),
     "test8": ("results/v9_qc", "DICP+bal|r500hdk+sg", ["KpLookup+bal|rolling+sg", "Lookup+bal|static+sg", "KpLookup+bal|r500hdk+sg", "DICP+bal|r500hdk+sg+cap90"], "SATALT"),
     "test5": ("results/c2_qc", "DICP+bal|r500hdk", ["KpLookup+bal|rolling", "Lookup+bal|static", "KpLookup+bal|r500hdk"], "Test 5")}
out = []; P = lambda *x: (print(*x), out.append(" ".join(map(str, x))))
R_ = {}
for name, (R, O, C, tl) in T.items():
    D = []
    for f in sorted(glob.glob(R + "/20*/samples_seed0.csv.gz")):
        x = pd.read_csv(f); x["yr"] = int(f.split("/")[-2]); D.append(x)
    g = pd.concat(D, ignore_index=True); st = g[g.kp_win >= 5].reset_index(drop=True)
    if not glob.glob(R + "/20*/samples_seed0.csv.gz"):
        continue
    a = pd.read_csv(R + "/sat_alt.csv").set_index("sat").alt if tl == "SATALT" else alt[alt.test.str.startswith(tl)].set_index("sat").alt
    h = st.gold_sat.map(a).to_numpy()
    rr = {}
    for y in st.yr.unique():
        if y not in R_: R_[y] = rho(y)
    dens = np.array([R_[y][np.clip(np.searchsorted(edges, hh) - 1, 0, len(mid) - 1)] for y, hh in zip(st.yr, h)])
    st["cl"] = st.gold_sat.astype(str) + "-" + st.yr.astype(str); st["dens"] = dens
    units = sorted(st.cl.unique()); by = {u: st[st.cl == u] for u in units}; rng = np.random.default_rng(2027)
    def al(x, m, matched=True):
        lv = x[f"lv|{m}"].to_numpy() - 3 * np.log(1e3)
        k = np.quantile(x[f"m|{m}"], 0.9) if matched else 1.0
        return np.mean(x.dens.to_numpy() * np.exp(lv + 3 * np.log(k)))
    ci = {}
    for m in C:
        b = []
        for _ in range(1000):
            x = pd.concat([by[u] for u in rng.choice(units, len(units))]); b.append(al(x, O) / al(x, m))
        ci[m] = np.quantile(b, [.025, .975])
    res = {}
    for m in [O] + C:
        res[m] = (al(st, m), al(st, m, False), (st[f"m|{m}"] <= 1).mean())
    P(f"== {name}: storm forecasts {len(st)}; density at mean altitude {np.mean(dens):.2e} /km^3")
    for m in [O] + C:
        P(f"  {m:26s} alerts per 10^4 forecasts matched-miss={1e4*res[m][0]:.2f}  own-quantile={1e4*res[m][1]:.2f} (storm cov {res[m][2]:.3f})"
          + ("" if m == O else f"  ratio DI-CP/this: matched {res[O][0]/res[m][0]:.2f} [{ci[m][0]:.2f},{ci[m][1]:.2f}], own {res[O][1]/res[m][1]:.2f}"))
open("results/false_alerts.txt", "w").write("\n".join(out) + "\n")
