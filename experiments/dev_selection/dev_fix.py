# DEVELOPMENT-PERIOD diagnostic only (labels < 2024-10-01; seed-0 DEV objects as pseudo-test).
import sys, copy, numpy as np, pandas as pd, yaml
sys.path.insert(0, "/home/claude/dicp")
from astropy.time import Time
import src.algorithms.dicp as D, src.algorithms.conformal as C
from src.baselines.baselines import FlohrerLookup, SCP
from evaluation.metrics import summarize, winkler
cfg0 = yaml.safe_load(open("/home/claude/dicp/configs/default.yaml"))
df = pd.read_csv("/home/claude/dicp/data/processed/silver.csv.gz").dropna(subset=["e_R","e_S","e_W","adot_hat","alt_km"])
j = lambda s: Time(s).jd
objs = np.sort(df.norad.unique()); perm = np.random.default_rng(0).permutation(objs)
nd, nc = int(.2*len(objs)), int(.4*len(objs)); dev_o, cal_o = perm[:nd], perm[nd:nd+nc]
lab = df.t_k + df.tau
dev = df[df.norad.isin(dev_o) & (lab < j("2024-07-15"))]
cal = df[df.norad.isin(cal_o) & (lab < j("2024-07-15"))]
pt = df[df.norad.isin(dev_o) & (df.t_k >= j("2024-07-15")) & (lab < j("2024-10-01"))].reset_index(drop=True)
storm = pt.kp_win.to_numpy() >= 5
def run(name, m):
    C.aci_online.n_capped = 0
    m.fit(dev, cal, 0.1); r = m.predict(pt)
    s = summarize(pt, r, 0.1, cfg0); w = winkler(r["lo_S"], r["hi_S"], pt.e_S.to_numpy(), 0.1)
    print(f"{name:30s} cov={s['coverage']:.3f} worst={s['worst_group_coverage']:.3f} storm_cov={r['covered'][storm].mean():.3f} "
          f"meanW={w.mean()/1e3:7.1f} stormW={w[storm].mean()/1e3:7.1f} medW={np.median(w)/1e3:6.1f}km maxwidth={r['width_S'].max()/1e3:9.0f}km capped={C.aci_online.n_capped}", flush=True)
fix = copy.deepcopy(cfg0); fix["aci"].update(state_clip=True, alpha_floor_frac=0.1)
run("Lookup-Cov", FlohrerLookup(cfg0))
run("DI-CP static", D.DICP(cfg0, use_aci=False))
run("DI-CP ACI locked", D.DICP(cfg0))
run("DI-CP ACI fixed (A2)", D.DICP(fix))
run("ACI baseline locked", SCP(cfg0, aci=True, name="ACI"))
run("ACI baseline fixed (A2)", SCP(fix, aci=True, name="ACI"))
for ff in [0.05, 0.2]:
    c = copy.deepcopy(cfg0); c["aci"].update(state_clip=True, alpha_floor_frac=ff)
    run(f"DI-CP ACI fixed ff={ff} (sens.)", D.DICP(c))
