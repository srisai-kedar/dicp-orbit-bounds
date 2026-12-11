"""Post hoc (2026-12-11): (a) maneuvers kept (results/man_v7, man_v8) vs filtered; (b) NRLMSIS density-stratified lookup
(results/msis_v7, msis_v8). Storm matched-miss ratios with satellite x year cluster bootstrap. usage: python -I ... """
import glob, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.screening import matched_logvol
out = []; P = lambda *x: (print(*x), out.append(" ".join(map(str, x))))
O = "DICP+bal|r500hdk+sg"
def load(R):
    D = []
    for f in sorted(glob.glob(R + "/20*/samples_seed0.csv.gz")):
        x = pd.read_csv(f); x["yr"] = f.split("/")[-2]; D.append(x)
    g = pd.concat(D, ignore_index=True); g["cl"] = g.gold_sat.astype(str) + "-" + g.yr; return g
def ratio(st, a, b):
    return float(np.exp(matched_logvol(st[f"m|{a}"].to_numpy(), st[f"lv|{a}"].to_numpy(), .9) - matched_logvol(st[f"m|{b}"].to_numpy(), st[f"lv|{b}"].to_numpy(), .9)))
def boot(st, a, b, n=1000):
    u = sorted(st.cl.unique()); by = {k: st[st.cl == k] for k in u}; rng = np.random.default_rng(2027)
    v = [ratio(pd.concat([by[k] for k in rng.choice(u, len(u))]), a, b) for _ in range(n)]
    return np.quantile(v, [.025, .975])
for name, R, C in [("test6 maneuvers kept", "results/man_v7", ["KpLookup+bal|rolling+sg", "Lookup+bal|static+sg", "KpLookup+bal|r500hdk+sg"]),
                   ("test7 maneuvers kept", "results/man_v8", ["KpLookup+bal|rolling+sg", "Lookup+bal|static+sg", "KpLookup+bal|r500hdk+sg"]),
                   ("test6 NRLMSIS lookup", "results/msis_v7", ["MSISLookup+bal|rolling+sg", "MSISLookup+bal|rolling", "KpLookup+bal|rolling+sg", "DecLookup+bal|rolling"]),
                   ("test7 NRLMSIS lookup", "results/msis_v8", ["MSISLookup+bal|rolling+sg", "MSISLookup+bal|rolling", "KpLookup+bal|rolling+sg", "DecLookup+bal|rolling"])]:
    if not glob.glob(R + "/20*/samples_seed0.csv.gz"):
        P(f"== {name}: no results"); continue
    g = load(R); st = g[g.kp_win >= 5]
    P(f"== {name}: forecasts {len(g)}, storm {len(st)}; DI-CP coverage {(g[f'm|{O}']<=1).mean():.3f}, storm {(st[f'm|{O}']<=1).mean():.3f}")
    for c in C:
        lo, hi = boot(st, O, c)
        P(f"  DI-CP / {c:28s} storm matched-miss ratio {ratio(st, O, c):.3f} [{lo:.2f},{hi:.2f}]  comp storm cov {(st[f'm|{c}']<=1).mean():.3f}")
open("results/posthoc_man_msis.txt", "w").write("\n".join(out) + "\n")
