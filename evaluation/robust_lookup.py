"""Post hoc: DI-CP (each test's primary) vs robust (median-based) lookups, storm volume at matched 10% miss, all five tests,
with each test's cluster bootstrap; also low/high altitude split."""
import glob, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.screening import matched_logvol
k = lambda x, m: matched_logvol(x[f"m|{m}"].to_numpy(), x[f"lv|{m}"].to_numpy(), .9)  # noqa: E731
LOW = {"Swarm-1", "Swarm-2", "Swarm-3", "GRACEFO-1", "GRACEFO-2", "CHAMP", "GRACE-1", "GRACE-2", "TerraSAR-X", "TanDEM-X"}
G = {"Swarm-1": "SAC", "Swarm-3": "SAC", "GRACEFO-1": "GFO", "GRACEFO-2": "GFO", "GRACE-1": "GRACE", "GRACE-2": "GRACE", "TerraSAR-X": "TSX", "TanDEM-X": "TSX"}
T = [("1", "t1", "DICP+bal|static", "week"), ("2", "t2_", "DICP+bal|static", "gy"), ("3", "t3_", "DICP+bal|r500", "gy"),
     ("4", "t4_", "DICP+bal|r500", "gy"), ("5", "t5_", "DICP+bal|r500hdk", "gy")]
R = ["RKpLookup+bal|rolling", "RLookup+bal|static", "RKpLookup+bal|r500hdk"]
rows = []
for name, pre, O, cl in T:
    fs = sorted(glob.glob(f"results/rob/{pre}*/samples_seed0.csv.gz"))
    D = []
    for f in fs:
        x = pd.read_csv(f); x["y"] = pd.to_datetime(x.t_k - 2440587.5, unit="D").dt.year; D.append(x)
    g = pd.concat(D, ignore_index=True); st = g[g.kp_win >= 5].reset_index(drop=True)
    if name == "3":
        st11 = st[st.y != 2011]
    st["cl"] = (st.t_k // 7).astype(int).astype(str) if cl == "week" else st.gold_sat.map(lambda s: G.get(s, s)) + st.y.astype(str)
    units = sorted(st.cl.unique()); by = {u: st[st.cl == u] for u in units}; rng = np.random.default_rng(2027)
    out = {"test": name, "DI-CP": O, "storm n": len(st), "DI-CP storm cov": round(float((st[f"m|{O}"] <= 1).mean()), 3)}
    for c in R:
        b = [np.exp(k(z, O) - k(z, c)) for z in (pd.concat([by[u] for u in rng.choice(units, len(units))]) for _ in range(500))]
        out[c] = f"{np.exp(k(st, O) - k(st, c)):.2f} [{np.quantile(b,.025):.2f},{np.quantile(b,.975):.2f}]"
        out[c + " cov"] = round(float((st[f"m|{c}"] <= 1).mean()), 3)
    lo = st[st.gold_sat.isin(LOW) | st.gold_sat.str.startswith("FORMOSAT")]; hi = st[~(st.gold_sat.isin(LOW) | st.gold_sat.str.startswith("FORMOSAT"))]
    out["low vs RKp"] = round(float(np.exp(k(lo, O) - k(lo, R[0]))), 2) if len(lo) > 300 else None
    out["high vs RKp"] = round(float(np.exp(k(hi, O) - k(hi, R[0]))), 2) if len(hi) > 300 else None
    if name == "3":
        out["excl2011 vs RKp"] = round(float(np.exp(k(st11, O) - k(st11, R[0]))), 2)
    rows.append(out)
t = pd.DataFrame(rows); pd.set_option("display.width", 250); print(t.to_string(index=False)); t.to_csv("results/robust_lookup.csv", index=False)
