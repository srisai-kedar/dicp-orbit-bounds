"""Exploratory (post hoc): DI-CP vs Kp-lookup storm volume by orbit class across all four locked tests."""
import glob, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.screening import matched_logvol
LOW = {"Swarm-1", "Swarm-2", "Swarm-3", "GRACEFO-1", "GRACEFO-2", "CHAMP", "GRACE-1", "GRACE-2", "TerraSAR-X", "TanDEM-X"}
T = [("1: 2025-26 (static)", ["results/conf_gold/samples_seed0.csv.gz"], "DICP+bal|static"),
     ("2: 2003-17 (static)", sorted(glob.glob("results/hist/20*/samples_seed0.csv.gz")), "DICP+bal|static"),
     ("3: 2006-16 (v4, D1)", sorted(glob.glob("results/v4_qc/20*/samples_seed0.csv.gz")), "DICP+bal|r500"),
     ("4: 2018-23 (v4, clean)", sorted(glob.glob("results/v5_qc/20*/samples_seed0.csv.gz")), "DICP+bal|r500")]
R = ["KpLookup+bal|rolling", "Lookup+bal|static"]
k = lambda x, m: matched_logvol(x[f"m|{m}"].to_numpy(), x[f"lv|{m}"].to_numpy(), .9)  # noqa: E731
rows = []
for name, fs, O in T:
    g = pd.concat([pd.read_csv(f, usecols=lambda c: c in ["kp_win", "gold_sat", "t_k"] or c.split("|", 1)[-1] in [O] + R) for f in fs], ignore_index=True)
    st = g[g.kp_win >= 5]
    if name.startswith("3"):
        yr = pd.to_datetime(st.t_k - 2440587.5, unit="D").dt.year
        T.append(("3b: test 3 without 2011", None, None)) if False else None
        st11 = st[yr != 2011]
        for cls, msk in [("low, excl. 2011", st11.gold_sat.isin(LOW))]:
            x = st11[msk]
            print(name, cls, len(x), {c: round(float(np.exp(k(x, O) - k(x, c))), 2) for c in R})
    for cls, msk in [("low (<=520 km)", st.gold_sat.isin(LOW)), ("high (690-820 km)", ~st.gold_sat.isin(LOW))]:
        x = st[msk]
        if len(x) < 300:
            continue
        G = {"Swarm-1": "SAC", "Swarm-3": "SAC", "Swarm-2": "SB", "GRACEFO-1": "GFO", "GRACEFO-2": "GFO", "GRACE-1": "GRACE", "GRACE-2": "GRACE",
             "TerraSAR-X": "TSX", "TanDEM-X": "TSX", "CHAMP": "CHAMP"}
        grp = x.gold_sat.map(lambda z: G.get(z, z[:10])); sats = sorted(grp.unique()); by = {s: x[grp == s] for s in sats}; rng = np.random.default_rng(5)
        out = [name, cls, len(x), len(sats)]
        for c in R:
            b = [np.exp(k(z, O) - k(z, c)) for z in (pd.concat([by[s] for s in rng.choice(sats, len(sats))]) for _ in range(300))]
            out += [f"{np.exp(k(x, O) - k(x, c)):.2f} [{np.quantile(b,.025):.2f},{np.quantile(b,.975):.2f}]"]
        out += [f"{(x[f'm|{O}']<=1).mean():.3f}"]
        rows.append(out)
t = pd.DataFrame(rows, columns=["test", "class", "storm n", "indep. groups", "vs Kp-lookup [sat-boot]", "vs Lookup [sat-boot]", "DI-CP storm cov"])
print(t.to_string(index=False)); t.to_csv("results/altitude_all_tests.csv", index=False)
