"""Leave-one-satellite-out (unseen-object) summary: fit DEV/CAL on 11 gold satellites, test on the 12th."""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.screening import matched_logvol
MS = ["DICP+bal|static", "DICP-ellip|static", "Mahal|static", "MLVar|static", "Lookup+bal|static", "KpLookup+bal|rolling"]
R = "KpLookup+bal|rolling"; rows = []; pooled = []
for d in sorted(glob.glob("results/x_loso/*/")):
    sat = os.path.basename(d.rstrip("/"))
    if not os.path.exists(d + "samples_seed0.csv.gz"):
        continue
    s = pd.read_csv(d + "summary.csv").set_index("method"); x = pd.read_csv(d + "samples_seed0.csv.gz"); pooled.append(x)
    st = x[x.kp_win >= 5]
    row = {"sat": sat}
    for m in MS:
        row[f"cov|{m}"] = s.loc[m, "coverage"]; row[f"storm|{m}"] = s.loc[m, "storm_cov"]
        if m != R:
            k = lambda mm: matched_logvol(st[f"m|{mm}"].to_numpy(), st[f"lv|{mm}"].to_numpy(), .9)  # noqa: E731
            row[f"vol|{m}"] = np.exp(k(m) - k(R))
    rows.append(row)
t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(t[["sat"] + [f"cov|{m}" for m in MS]].round(3).to_string(index=False))
print(t[["sat"] + [f"storm|{m}" for m in MS]].round(3).to_string(index=False))
print(t[["sat"] + [f"vol|{m}" for m in MS if m != R]].round(2).to_string(index=False))
P = pd.concat(pooled); st = P[P.kp_win >= 5]
print("\npooled over held-out satellites (each method's regions built without that satellite):")
for m in MS:
    cov = (P[f"m|{m}"] <= 1).mean(); sc = (st[f"m|{m}"] <= 1).mean()
    k = lambda mm: matched_logvol(st[f"m|{mm}"].to_numpy(), st[f"lv|{mm}"].to_numpy(), .9)  # noqa: E731
    print(f"{m:24s} cov={cov:.3f} storm_cov={sc:.3f} min_sat_cov={t[f'cov|{m}'].min():.3f} storm vol vs KpLookup={np.exp(k(m)-k(R)):.3f}")
t.to_csv("results/x_loso/loso_table.csv", index=False)
