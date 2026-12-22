"""Pooled storm-guard effect over tests 1-8 (unified re-analysis): coverage and geometric-volume cost, guarded/unguarded."""
import glob, numpy as np, pandas as pd
UNG = {"DICP+bal|r500hdk+sg": "DICP+bal|r500hdk", "KpLookup+bal|rolling+sg": "KpLookup+bal|rolling", "Lookup+bal|static+sg": "Lookup+bal|static",
       "KpLookup+bal|r500hdk+sg": "KpLookup+bal|r500hdk", "DecLookup+bal|rolling+sg": "DecLookup+bal|rolling"}
cols = ["kp_win", "tau"] + [f"{a}|{m}" for k, v in UNG.items() for m in (k, v) for a in ("m", "lv")]
g = pd.concat([pd.read_csv(f, usecols=lambda c: c in cols) for f in glob.glob("results/uni/*/*/samples_seed0.csv.gz")])
st = g.kp_win >= 5; out = []
for k, v in UNG.items():
    out.append(f"{k}: storm cov {(g.loc[st,'m|'+v]<=1).mean():.3f}->{(g.loc[st,'m|'+k]<=1).mean():.3f}; quiet cov {(g.loc[~st,'m|'+v]<=1).mean():.3f}->{(g.loc[~st,'m|'+k]<=1).mean():.3f}; "
               f"quiet vol x{np.exp((g.loc[~st,'lv|'+k]-g.loc[~st,'lv|'+v]).mean()):.2f}; storm vol x{np.exp((g.loc[st,'lv|'+k]-g.loc[st,'lv|'+v]).mean()):.2f}")
h = np.digitize(g.tau, [1, 3]); out.append("storm-window share by horizon bin (0-1,1-3,3-7 d): " + str([round(float(st[h == i].mean()), 3) for i in range(3)]))
for k in ("DecLookup+bal|rolling+sg", "KpLookup+bal|rolling+sg", "DICP+bal|r500hdk+sg"):
    out.append(f"{k} guarded storm coverage by horizon bin: " + str([round(float((g.loc[st & (h == i), 'm|' + k] <= 1).mean()), 3) for i in range(3)]))
open("results/uni/guard_pooled.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
