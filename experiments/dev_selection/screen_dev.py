import sys, glob, pandas as pd, numpy as np
sys.path.insert(0, "/home/claude/dicp")
from evaluation.screening import compare
M = ["DICP|static", "DICP+bal|static", "DICP+bal|hd|rolling", "DICP-nodrag+bal|static", "KpLookup+bal|rolling",
     "KpLookup+bal|static", "Lookup+bal|static", "KpLookup|rolling"]
for P in ["dev_P", "dev_R"]:
    for kind, path in [("silver", f"results/v2_{P}/final/samples_seed*.csv.gz"), ("gold", f"results/v2_gold_{P}/samples_seed0.csv.gz")]:
        fs = sorted(glob.glob(path)); res = []
        for f in fs:
            s = pd.read_csv(f); mm = [m for m in M if f"m|{m}" in s]
            res.append(compare(s, mm, "KpLookup+bal|rolling", n_boot=300))
        R = pd.concat(res).groupby("method")[["volume_ratio_vs_ref", "ci_lo", "ci_hi", "weeks"]].mean()
        print(f"== {kind} {P}: storm-window screening volume at 10% miss, relative to KpLookup+bal|rolling ({len(fs)} seed files)")
        print(R.sort_values("volume_ratio_vs_ref").round(3).to_string())
