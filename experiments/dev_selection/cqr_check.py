# Bug check (calibration period only): CQR must cover ~90% on held-out objects drawn from the same period.
import sys, numpy as np, pandas as pd, yaml
sys.path.insert(0, "/home/claude/dicp")
from astropy.time import Time
from src.baselines.baselines import CQR
cfg = yaml.safe_load(open("/home/claude/dicp/configs/default.yaml"))
df = pd.read_csv("/home/claude/dicp/data/processed/silver.csv.gz").dropna(subset=["e_R","e_S","e_W","adot_hat","alt_km"])
lab = df.t_k + df.tau; h = df[lab < Time("2024-10-01").jd]
objs = np.sort(h.norad.unique()); perm = np.random.default_rng(0).permutation(objs)
nd, nc = int(.2*len(objs)), int(.4*len(objs))
dev, cal, te = h[h.norad.isin(perm[:nd])], h[h.norad.isin(perm[nd:nd+nc])], h[h.norad.isin(perm[nd+nc:])].reset_index(drop=True)
m = CQR(cfg, seed=0).fit(dev, cal, 0.1); r = m.predict(te)
print("same-period held-out objects: CQR joint coverage", r["covered"].mean().round(3), "n", len(te))
t1 = te[te.t_k >= Time("2024-08-15").jd].reset_index(drop=True); r1 = m.predict(t1)
print("same objects, Aug15-Sep only:", r1["covered"].mean().round(3))
