"""Post hoc (2026-12-10, after the test-6 result; prompted by an external review): (a) deployable regions: storm coverage and
storm-window geometric-mean volume at each method's own calibrated quantile, DI-CP / comparator, with a satellite x year
cluster bootstrap; (b) few-cluster inference: exact sign-flip test over clusters on the per-cluster log matched-miss volume
ratio (clusters with >= 100 storm forecasts). usage: python -I evaluation/deploy_and_signflip.py"""
import glob, itertools, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.screening import matched_logvol
T = {"test6": ("results/v7_qc", "DICP+bal|r500hdk+sg", ["KpLookup+bal|rolling+sg", "Lookup+bal|static+sg", "KpLookup+bal|r500hdk+sg"], {"KOMPSAT-5": "K5", "PAZ": "PAZ"}),
     "test5": ("results/c2_qc", "DICP+bal|r500hdk", ["KpLookup+bal|rolling", "Lookup+bal|static", "KpLookup+bal|r500hdk"], None)}
out = []
P = lambda *x: (print(*x), out.append(" ".join(map(str, x))))
for name, (R, O, C, grp) in T.items():
    D = []
    for f in sorted(glob.glob(R + "/20*/samples_seed0.csv.gz")):
        x = pd.read_csv(f); x["yr"] = f.split("/")[-2]; D.append(x)
    g = pd.concat(D, ignore_index=True); g["cl"] = g.gold_sat.astype(str) + "-" + g.yr
    st = g[g.kp_win >= 5].reset_index(drop=True)
    units = sorted(st.cl.unique()); by = {u: st[st.cl == u] for u in units}; rng = np.random.default_rng(2027)
    P(f"== {name}: storm forecasts {len(st)}, clusters {len(units)}")
    for c in C:
        dep = lambda x: float(np.exp(x[f"lv|{O}"].mean() - x[f"lv|{c}"].mean()))
        b = [dep(pd.concat([by[u] for u in rng.choice(units, len(units))])) for _ in range(2000)]
        rc = [matched_logvol(by[u][f"m|{O}"].to_numpy(), by[u][f"lv|{O}"].to_numpy(), .9) -
              matched_logvol(by[u][f"m|{c}"].to_numpy(), by[u][f"lv|{c}"].to_numpy(), .9) for u in units if len(by[u]) >= 100]
        rc = np.array(rc); obs = rc.mean()
        flips = np.array(list(itertools.product([1, -1], repeat=len(rc))))
        null = (flips * rc).mean(1); p1 = (null <= obs).mean()
        P(f"  vs {c:26s} deployable storm vol ratio={dep(st):.3f} [{np.quantile(b,.025):.2f},{np.quantile(b,.975):.2f}] "
          f"storm cov DI-CP={(st[f'm|{O}']<=1).mean():.3f} comp={(st[f'm|{c}']<=1).mean():.3f} | sign-flip over {len(rc)} clusters: "
          f"mean log ratio={obs:.3f} (ratio {np.exp(obs):.2f}), one-sided exact p={p1:.4f}")
open("results/deploy_signflip.txt", "w").write("\n".join(out) + "\n")
