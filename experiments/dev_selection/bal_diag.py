# DEVELOPMENT: effect of axis balancing, by decay quintile (seed 0, dev_P)
import sys, numpy as np, pandas as pd, yaml
sys.path.insert(0, "/home/claude/dicp")
from src.algorithms.v2 import DragScale, LookupScale, V2Method, winkler_axes
cfg = yaml.safe_load(open("/home/claude/dicp/configs/default.yaml"))
df = pd.read_csv("/home/claude/dicp/data/processed/silver.csv.gz").dropna(subset=["e_R","e_S","e_W","adot_hat","alt_km"]).reset_index(drop=True)
J = lambda s: pd.Timestamp(s).to_julian_date()
lab = df.t_k + df.tau; objs = np.sort(df.norad.unique()); perm = np.random.default_rng(0).permutation(objs)
nd, nc = int(.2*len(objs)), int(.4*len(objs))
dev = df[df.norad.isin(perm[:nd]) & (lab < J("2024-10-01"))]; cal = df[df.norad.isin(perm[nd:nd+nc]) & (lab < J("2024-10-01"))]
test = df[df.norad.isin(perm[nd+nc:]) & (df.t_k >= J("2024-10-01"))].reset_index(drop=True)
storm = test.kp_win.to_numpy() >= 5
dcl = pd.qcut(np.log10(np.abs(test.adot_hat)+1e-12), 5, labels=False)
for name, m in [("DICP", V2Method("a", DragScale(cfg), "h", "rolling")),
                ("DICP+bal", V2Method("b", DragScale(cfg), "h", "rolling", balance=True)),
                ("DICP+bal hd", V2Method("c", DragScale(cfg), "hd", "rolling", balance=True)),
                ("KpLookup", V2Method("d", LookupScale(True), "h", "rolling")),
                ("KpLookup+bal", V2Method("e", LookupScale(True), "h", "rolling", balance=True))]:
    m.fit(dev, cal, 0.1); r = m.predict(test); w = winkler_axes(test, r, 0.1)
    byq = pd.Series(w[:,1]).groupby(dcl).mean()/1e3
    print(f"{name:13s} cov={r['covered'].mean():.3f} storm_cov={r['covered'][storm].mean():.3f} W_S={w[:,1].mean()/1e3:6.1f} "
          f"W_S_storm={w[storm,1].mean()/1e3:6.1f} W_R={w[:,0].mean()/1e3:5.1f} W_W={w[:,2].mean()/1e3:5.1f} lv={r['log_volume'].mean():.2f} | W_S by decay quintile {byq.round(0).tolist()}", flush=True)
