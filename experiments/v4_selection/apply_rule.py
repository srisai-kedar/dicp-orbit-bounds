import glob, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.screening import matched_logvol
C = ["DICP+bal|ro", "DICP+bal|r500", "DICP+bal|obj"]; REF = "KpLookup+bal|rolling"
sets = sorted(glob.glob("results/v4sel/*/"))
S = {d.rstrip("/").split("/")[-1]: pd.read_csv(d + "summary.csv").set_index("method") for d in sets}
H = pd.concat([pd.read_csv(f"results/v4sel/{y}/samples_seed0.csv.gz") for y in S if y != "conf"]); Hs = H[H.kp_win >= 5]
Cf = pd.read_csv("results/v4sel/conf/samples_seed0.csv.gz"); Cs = Cf[Cf.kp_win >= 5]
k = lambda x, m: matched_logvol(x[f"m|{m}"].to_numpy(), x[f"lv|{m}"].to_numpy(), .9)  # noqa: E731
rows = []
for m in C + ["DICP+bal|static", "KpLookup+bal|ro", "KpLookup+bal|r500", "KpLookup+bal|obj", "Lookup+bal|static"]:
    w = [S[y].loc[m, "worst"] for y in S]
    rows.append(dict(m=m, n_worst_ok=sum(x >= .80 for x in w), min_worst=min(w), cov_hist=(H[f"m|{m}"] <= 1).mean(), cov_conf=(Cf[f"m|{m}"] <= 1).mean(),
                     storm_hist=(Hs[f"m|{m}"] <= 1).mean(), vol_hist=np.exp(k(Hs, m) - k(Hs, REF)), vol_conf=np.exp(k(Cs, m) - k(Cs, REF))))
t = pd.DataFrame(rows); t["valid"] = (t.n_worst_ok >= 6) & (t.cov_hist >= .88) & (t.cov_conf >= .88)
print(t.round(3).to_string(index=False))
c = t[t.m.isin(C)]; v = c[c.valid]
if len(v):
    best = v.vol_hist.min(); tie = v[v.vol_hist <= best + .02]; pick = tie.sort_values("min_worst", ascending=False).iloc[0].m
else:
    pick = c.sort_values("min_worst", ascending=False).iloc[0].m
print("SELECTED:", pick, "(valid candidates:", list(v.m), ")")
t.to_csv("experiments/v4_selection/selection_table.csv", index=False)
