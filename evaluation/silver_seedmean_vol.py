"""Rewrite the Vol. rel. column of paper/tab_conf_silver.tex with 5-seed means (review fix)."""
import glob, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.screening import matched_logvol
O = "DICP+bal|static"
NAMES = {"DI-CP v2, rolling": "DICP+bal|rolling", "DI-CP, no axis balancing": "DICP|static", "DI-CP without drag term": "DICP-nodrag+bal|static",
         "Kp-lookup, balanced, rolling": "KpLookup+bal|rolling", "Lookup, balanced, static": "Lookup+bal|static"}
vals = {m: [] for m in NAMES.values()}
for f in sorted(glob.glob("results/conf_silver_s*/samples_seed*.csv.gz")):
    cols = ["kp_win"] + [f"{p}|{m}" for m in [O] + list(NAMES.values()) for p in ("m", "lv")]
    d = pd.read_csv(f, usecols=lambda c: c in cols); d = d[d.kp_win >= 5]
    k = lambda m: matched_logvol(d[f"m|{m}"].to_numpy(), d[f"lv|{m}"].to_numpy(), .9)  # noqa: E731
    for m in vals:
        if f"m|{m}" in d:
            vals[m].append(np.exp(k(m) - k(O)))
t = open("paper/tab_conf_silver.tex").read()
for nm, m in NAMES.items():
    v = np.mean(vals[m]); t = re.sub(rf"({re.escape(nm)} &[^\\]*& )[0-9.]+ \\\\", lambda x: f"{x.group(1)}{v:.2f} \\\\", t)
    print(nm, [round(x, 2) for x in vals[m]], round(v, 2))
t = re.sub(r"volume ratios from seed 0; seed means are [^.]*\.\)?", "volume ratios are means of the 5 per-seed ratios.", t)
open("paper/tab_conf_silver.tex", "w").write(t)
