import glob, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.screening import matched_logvol
LOW = {"Swarm-1", "Swarm-2", "Swarm-3", "GRACEFO-1", "GRACEFO-2", "CHAMP", "GRACE-1", "GRACE-2", "TerraSAR-X", "TanDEM-X"}
C = ["DICP+bal|r500", "DICP+bal|r500hk", "DICP+bal|r500hd", "DICP+bal|r500hdk"]; REF = "KpLookup+bal|rolling"
k = lambda x, m: matched_logvol(x[f"m|{m}"].to_numpy(), x[f"lv|{m}"].to_numpy(), .9)  # noqa: E731
tests = {t: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"results/v6sel/{t}*/samples_seed0.csv.gz"))], ignore_index=True) for t in ["t1", "t2", "t3", "t4"]}
rows = []
for m in C + ["KpLookup+bal|r500hk", "KpLookup+bal|r500hd", "KpLookup+bal|r500hdk", REF]:
    allg = pd.concat([d[["kp_win", "gold_sat", f"m|{m}"]] for d in tests.values()])
    low = allg[allg.gold_sat.isin(LOW)]; lows = low[low.kp_win >= 5]
    lv = [k(d[(d.kp_win >= 5) & d.gold_sat.isin(LOW)], m) - k(d[(d.kp_win >= 5) & d.gold_sat.isin(LOW)], REF) for d in tests.values()]
    rows.append(dict(m=m, cov=(allg[f"m|{m}"] <= 1).mean(), low_storm_cov=(lows[f"m|{m}"] <= 1).mean(), low_cov=(low[f"m|{m}"] <= 1).mean(),
                     low_storm_vol_vs_Kp=float(np.exp(np.mean(lv))), per_test=[round(float(np.exp(x)), 2) for x in lv]))
t = pd.DataFrame(rows); print(t.round(3).to_string(index=False))
c = t[t.m.isin(C)]; e = c[(c.low_storm_cov >= .88) & (c["cov"] >= .88)]
pick = e.sort_values("low_storm_vol_vs_Kp").iloc[0].m if len(e) else c.sort_values("low_storm_cov", ascending=False).iloc[0].m
print("ELIGIBLE:", list(e.m)); print("SELECTED:", pick)
