"""Applies SELECTION_RULE_v9.md. python -I experiments/v9_selection/select.py"""
import glob, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.screening import matched_logvol
C = "KpLookup+bal|rolling+sg"; O = "DICP+bal|r500hdk+sg"
cand = {"none": O, "q90": O + "+cap90", "q95": O + "+cap95", "q99": O + "+cap99"}
out = []; P = lambda *x: (print(*x), out.append(" ".join(map(str, x))))
res = {}
for t in ["v8", "v7"]:
    g = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"results/v9sel/{t}/20*/samples_seed0.csv.gz"))], ignore_index=True)
    st = g[g.kp_win >= 5]
    for k, m in cand.items():
        km, kc = np.quantile(st[f"m|{m}"], .9), np.quantile(st[f"m|{C}"], .9)
        geo = float(np.exp(matched_logvol(st[f"m|{m}"].to_numpy(), st[f"lv|{m}"].to_numpy(), .9) - matched_logvol(st[f"m|{C}"].to_numpy(), st[f"lv|{C}"].to_numpy(), .9)))
        ari = float(np.mean(np.exp(st[f"lv|{m}"]) * km ** 3) / np.mean(np.exp(st[f"lv|{C}"]) * kc ** 3))
        res[(t, k)] = (geo, ari, (st[f"m|{m}"] <= 1).mean())
        P(f"{'test7' if t=='v8' else 'test6'} {k:4s} geo={geo:.3f} arith={ari:.3f} storm cov={res[(t,k)][2]:.3f}")
keep = [k for k in cand if k != "none" and all(res[(t, k)][0] <= res[(t, "none")][0] + 0.02 and res[(t, k)][2] >= 0.88 for t in ["v8", "v7"])]
P("kept:", keep)
best = min(keep, key=lambda k: (round(res[("v8", k)][1], 2), -float(k[1:]))) if keep else None
pick = best if best and res[("v8", best)][1] <= res[("v8", "none")][1] - 0.05 else "none"
P("SELECTED:", pick, cand[pick])
open("experiments/v9_selection/selection_output.txt", "w").write("\n".join(out) + "\n")
