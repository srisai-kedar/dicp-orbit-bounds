"""Applies SELECTION_RULE_v7.md. python -I experiments/v7_selection/select.py"""
import glob, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.screening import matched_logvol
C = {"A": "DICP+bal|r500hdk+sg", "B": "DICP+bal|r500hdk+sgB", "C": "DICP+bal|r500hdk+sgC"}
out = []
P = lambda *x: (print(*x), out.append(" ".join(map(str, x))))
res = {}
for t in ["hist", "v5", "c2"]:
    g = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"results/v7dev/{t}/20*/samples_seed0.csv.gz"))], ignore_index=True)
    st = g[g.kp_win >= 5]; k7 = g[g.kp_win >= 7]
    for c, m in C.items():
        res[(t, c)] = ((g[f"m|{m}"] <= 1).mean(), (st[f"m|{m}"] <= 1).mean(), (k7[f"m|{m}"] <= 1).mean() if len(k7) else np.nan)
        rr = {b: float(np.exp(matched_logvol(st[f"m|{m}"].to_numpy(), st[f"lv|{m}"].to_numpy(), .9) -
                               matched_logvol(st[f"m|{b}"].to_numpy(), st[f"lv|{b}"].to_numpy(), .9)))
              for b in ["KpLookup+bal|rolling+sg", "Lookup+bal|static+sg", "KpLookup+bal|r500hdk+sg"]}
        P(f"{t:4s} {c} cov={res[(t,c)][0]:.3f} storm={res[(t,c)][1]:.3f} kp7={res[(t,c)][2]:.3f} n_storm={len(st)} ratios={ {k: round(v,3) for k,v in rr.items()} }")
score = {}
for c in C:
    ok = all(res[(t, c)][0] <= 0.96 for t in ["hist", "v5", "c2"])
    score[c] = min(res[(t, c)][1] for t in ["hist", "v5", "c2"]) if ok else -1
    P(f"candidate {c}: min storm coverage over tests = {score[c]:.3f} (all-window cov <= 0.96: {ok})")
best = max(score.values()); pick = [c for c in "ABC" if score[c] >= best - 0.005][0]
P(f"SELECTED: {pick} = {C[pick]}")
open("experiments/v7_selection/selection_output.txt", "w").write("\n".join(out) + "\n")
