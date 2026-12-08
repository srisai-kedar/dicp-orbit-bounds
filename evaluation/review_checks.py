"""Checks requested by the external reviews of draft v2 (post hoc, gold confirmatory data)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.screening import matched_logvol
from evaluation.cluster_stats import cluster_compare
O, R = "DICP+bal|static", ["KpLookup+bal|rolling", "Lookup+bal|static"]
g = pd.read_csv("results/conf_gold/samples_seed0.csv.gz"); st = g[g.kp_win >= 5].reset_index(drop=True)
k = lambda x, m: matched_logvol(x[f"m|{m}"].to_numpy(), x[f"lv|{m}"].to_numpy(), .9)  # noqa: E731
r = lambda x, a, b: float(np.exp(k(x, a) - k(x, b)))  # noqa: E731
G10 = {"Swarm-1": "SwarmAC", "Swarm-3": "SwarmAC", "Swarm-2": "SwarmB", "GRACEFO-1": "GFO", "GRACEFO-2": "GFO"}
G6 = dict(G10, **{s: s[:10] for s in g.gold_sat.unique() if s.startswith("Sentinel")})
G6 = {s: (G6.get(s, s) if not s.startswith("Sentinel") else s[:10]) for s in g.gold_sat.unique()}
for nm, G in [("10 groups (tandem pairs merged)", {s: G10.get(s, s) for s in g.gold_sat.unique()}), ("6 groups (mission constellations)", G6)]:
    grp = st.gold_sat.map(G); units = sorted(grp.unique()); by = {u: st[grp == u] for u in units}; rng = np.random.default_rng(7)
    for c in R:
        b = [r(pd.concat([by[u] for u in rng.choice(units, len(units))]), O, c) for _ in range(1000)]
        print(f"{nm:34s} vs {c:22s} 95% [{np.quantile(b,.025):.2f},{np.quantile(b,.975):.2f}]  P(ratio<1)={np.mean(np.array(b)<1):.2f}")
for thr in [5, 6, 7]:
    x = g[g.kp_win >= thr]
    print(f"Kp>={thr}: n={len(x)} weeks={len(set((x.t_k//7).astype(int)))} sats={x.gold_sat.nunique()} cov DI-CP={(x[f'm|{O}']<=1).mean():.3f} "
          + " ".join(f"{c}: ratio={r(x,O,c):.2f} cov={(x[f'm|{c}']<=1).mean():.3f}" for c in R))
print("\nhorizon x method ratio vs Kp-lookup (storm):")
for lo, hi in [(0, 1), (1, 3), (3, 7.01)]:
    x = st[(st.tau >= lo) & (st.tau < hi)]
    print(f" tau {lo}-{hi}: n={len(x)}", {m: round(r(x, m, R[0]), 2) for m in [O, "DICP|static", "DICP+bal|rolling", "DICP-nodrag+bal|static", "Lookup+bal|static"]})
    for nmg, msk in [("Swarm+GRACE-FO", ~x.gold_sat.str.startswith("Sentinel")), ("Sentinels", x.gold_sat.str.startswith("Sentinel"))]:
        y = x[msk]; alt = nmg
        if len(y) > 300:
            print(f"    alt {alt}: n={len(y)} DI-CP/Kp={r(y,O,R[0]):.2f}  covDICP={(y[f'm|{O}']<=1).mean():.3f} covKp={(y[f'm|{R[0]}']<=1).mean():.3f}")
print("\nH3 raw p-values (sign-flip over ISO weeks):")
for c in R + ["DICP+bal|rolling"]:
    q = cluster_compare(g, O, c); print(f" {c:22s} gain={q['gain_pct']:+.1f}% CI[{q['ci_lo']:+.1f},{q['ci_hi']:+.1f}] raw p={q['p_signflip']:.5f} clusters={q['clusters']}")
