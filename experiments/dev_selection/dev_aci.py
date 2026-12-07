# DEVELOPMENT-PERIOD diagnostic only: labels < 2024-10-01, test objects of seed 0 excluded.
import sys, numpy as np, pandas as pd, yaml
sys.path.insert(0, "/home/claude/dicp")
from astropy.time import Time
import src.algorithms.dicp as D, src.algorithms.conformal as C
from evaluation.metrics import summarize, winkler
cfg = yaml.safe_load(open("/home/claude/dicp/configs/default.yaml"))
df = pd.read_csv("/home/claude/dicp/data/processed/silver.csv.gz").dropna(subset=["e_R","e_S","e_W","adot_hat","alt_km"])
j = lambda s: Time(s).jd
objs = np.sort(df.norad.unique()); perm = np.random.default_rng(0).permutation(objs)
nd, nc = int(.2*len(objs)), int(.4*len(objs)); dev_o, cal_o = perm[:nd], perm[nd:nd+nc]
lab = df.t_k + df.tau
dev = df[df.norad.isin(dev_o) & (lab < j("2024-07-15"))]
cal = df[df.norad.isin(cal_o) & (lab < j("2024-07-15"))]
pt = df[df.norad.isin(dev_o) & (df.t_k >= j("2024-07-15")) & (lab < j("2024-10-01"))].reset_index(drop=True)
print("dev", len(dev), "cal", len(cal), "pseudo-test", len(pt))
orig = C.aci_online
def clipped(*a, **k):  # anti-windup: keep alpha_t state inside [0, 1]
    src = orig.__code__
    return orig(*a, **k)
for name, use_aci in [("DI-CP static", False), ("DI-CP ACI (as locked)", True)]:
    C.aci_online.n_capped = 0
    m = D.DICP(cfg, use_aci=use_aci); m.fit(dev, cal, 0.1); r = m.predict(pt)
    s = summarize(pt, r, 0.1, cfg); w = winkler(r["lo_S"], r["hi_S"], pt.e_S.to_numpy(), 0.1)
    print(f"{name:24s} cov={s['coverage']:.3f} worst={s['worst_group_coverage']:.3f} meanW={np.mean(w)/1e3:.1f}km "
          f"medianW={np.median(w)/1e3:.2f}km p99width={np.quantile(r['width_S'],.99)/1e3:.0f}km maxwidth={r['width_S'].max()/1e3:.0f}km capped={C.aci_online.n_capped}")
