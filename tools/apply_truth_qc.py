"""Amendment D1 truth QC: keep a gold pair only if its label day (UTC) is a verified reference-orbit day for that satellite:
at least one TLE epoch on that day and every TLE epoch on that day within 100 km of the precise orbit (tau = 0 check).
Applied identically to DEV, CAL and TEST and to all methods. usage: apply_truth_qc.py pairs.csv.gz qc.csv out.csv.gz"""
import sys
import numpy as np, pandas as pd
p = pd.read_csv(sys.argv[1]); q = pd.read_csv(sys.argv[2])
q["day"] = np.floor(q.jd - 0.5).astype(int)
v = q.groupby(["sat", "day"]).d_km.max().reset_index(); v = v[v.d_km < 100.0]
ok = set(zip(v.sat, v.day))
lab_day = np.floor(p.t_k + p.tau - 0.5).astype(int)
keep = np.array([(s, d) in ok for s, d in zip(p.gold_sat, lab_day)])
print(f"kept {keep.sum()} of {len(p)} ({keep.mean():.3f}); by sat:", p.assign(k=keep).groupby("gold_sat").k.mean().round(3).to_dict())
p[keep].to_csv(sys.argv[3], index=False)
