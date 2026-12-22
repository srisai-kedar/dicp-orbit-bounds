"""Post hoc (2026-12-23, review finding 11): the guard's volume cost as expected screening alerts.
Expected alerts for one box = SATCAT shell density at the spacecraft's mean altitude in that year x box volume
(8 hR hS hW). Assumptions: catalogue objects spread uniformly within each 5 km altitude shell; the box is taken at a
single instant (not swept along the orbit over a screening interval); every object inside counts as one alert.
Reported per 1000 forecasts, arithmetic mean, in storm and quiet windows; registered data (maneuver filter on).
python -I evaluation/alerts.py [reg|mk]
"""
import sys
import numpy as np, pandas as pd
sys.argv = [sys.argv[0], sys.argv[1] if len(sys.argv) > 1 else "reg"]
exec(open("evaluation/tab_main.py").read().split("\ng = load()")[0])
sys.path.insert(0, ".")
from evaluation.unified import rho, edges, mid, GOLD  # noqa: E402
GOLD = dict(GOLD, t9="data/processed_v10/gold_v10_qc.csv.gz", t10="data/processed_v11/gold_v11_qc.csv.gz")
g = load()
alt = {}
for t, f in GOLD.items():
    a = pd.read_csv(f, usecols=["gold_sat", "alt_km"]).groupby("gold_sat").alt_km.mean()
    for k, v in a.items(): alt[(t, str(k))] = v
g["alt"] = [alt.get((t, str(s)), np.nan) for t, s in zip(g.test, g.gold_sat)]
R_ = {y: rho(y) for y in g.yr.unique()}
g["dens"] = [R_[y][np.clip(np.searchsorted(edges, h) - 1, 0, len(mid) - 1)] for y, h in zip(g.yr, g.alt)]
out = []; P = lambda *a: (print(*a), out.append(" ".join(map(str, a))))
P("expected alerts per 1000 forecasts (arithmetic mean; SATCAT density x instantaneous box volume)")
for sc, d in (("tests 1-8 pooled", g[g.test.isin(TESTS[:8])]), ("test 9 (2024)", g[g.test == "t9"]), ("test 10", g[g.test == "t10"])):
    for w, x in (("storm", d[d.kp_win >= 5]), ("quiet", d[d.kp_win < 5]), ("all", d)):
        e = {m: 1000 * (x.dens * np.exp(x[f"lv|{m}"] - 3 * np.log(1e3))).mean() for m in (KU, KG, KF)}
        md = {m: 1000 * (x.dens * np.exp(x[f"lv|{m}"] - 3 * np.log(1e3))).median() for m in (KU, KG, KF)}
        P(f"  {sc:17s} {w:5s} n={len(x):7d}  unguarded {e[KU]:.3f} (median {md[KU]:.3f})  guard {e[KG]:.3f} (median {md[KG]:.3f})"
          f"  fixed {e[KF]:.3f}  extra with guard {e[KG]-e[KU]:+.3f}  ratio {e[KG]/e[KU]:.2f}")
P("Storm forecasts that the guard moved from miss to cover, per 1000 storm forecasts:")
for sc, d in (("tests 1-8 pooled", g[g.test.isin(TESTS[:8])]), ("test 9 (2024)", g[g.test == "t9"]), ("test 10", g[g.test == "t10"])):
    x = d[d.kp_win >= 5]; gain = 1000 * ((x[f"m|{KG}"] <= 1).mean() - (x[f"m|{KU}"] <= 1).mean())
    ex = 1000 * (x.dens * (np.exp(x[f"lv|{KG}"] - 9 * np.log(10)) - np.exp(x[f"lv|{KU}"] - 9 * np.log(10)))).mean()
    exall = 1000 * (d.dens * (np.exp(d[f"lv|{KG}"] - 9 * np.log(10)) - np.exp(d[f"lv|{KU}"] - 9 * np.log(10)))).mean()
    P(f"  {sc:17s} misses avoided {gain:.1f}; extra expected alerts {ex:.2f} per 1000 storm forecasts, {exall:.2f} per 1000 forecasts overall"
      f" -> {exall / (gain * len(x) / len(d)):.3f} extra alerts per avoided storm miss")
open(f"results/alerts_{sys.argv[1]}.txt", "w").write("\n".join(out) + "\n")
P("\nBy horizon band (arithmetic mean expected alerts per 1000 forecasts, unguarded -> guard; geometric volume ratio guard/unguarded):")
for sc, d in (("tests 1-8 pooled", g[g.test.isin(TESTS[:8])]), ("test 9 (2024)", g[g.test == "t9"]), ("test 10", g[g.test == "t10"])):
    for lo, hi in ((0, 1), (1, 3), (3, 7.01)):
        x = d[(d.tau >= lo) & (d.tau < hi)]
        a = {m: 1000 * (x.dens * np.exp(x[f"lv|{m}"] - 9 * np.log(10))).mean() for m in (KU, KG)}
        P(f"  {sc:17s} tau {lo}-{hi:.0f} d n={len(x):7d}  {a[KU]:.4f} -> {a[KG]:.4f}  geo x{np.exp((x[f'lv|{KG}'] - x[f'lv|{KU}']).mean()):.2f}"
          f"  top-1% boxes hold {100 * np.sort(np.exp(x[f'lv|{KU}']))[-len(x)//100:].sum() / np.exp(x[f'lv|{KU}']).sum():.0f}% of unguarded volume")
open(f"results/alerts_{sys.argv[1]}.txt", "w").write("\n".join(out) + "\n")
P("\nTypical box (geometric mean of density x volume), expected alerts per 1000 forecasts, storm windows:")
for sc, d in (("tests 1-8 pooled", g[g.test.isin(TESTS[:8])]), ("test 9 (2024)", g[g.test == "t9"]), ("test 10", g[g.test == "t10"])):
    x = d[(d.kp_win >= 5) & (d.dens > 0)]
    gm = {m: 1000 * np.exp((np.log(x.dens) + x[f"lv|{m}"] - 9 * np.log(10)).mean()) for m in (KU, KG, KF)}
    P(f"  {sc:17s} unguarded {gm[KU]:.2e}  guard {gm[KG]:.2e} (x{gm[KG]/gm[KU]:.2f})  fixed {gm[KF]:.2e} (x{gm[KF]/gm[KU]:.2f})")
open(f"results/alerts_{sys.argv[1]}.txt", "w").write("\n".join(out) + "\n")
