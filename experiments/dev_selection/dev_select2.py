# DEVELOPMENT-PERIOD model selection for amendment A2. Labels < 2024-10-01 only.
# Pseudo-calibration: labels < 2024-07-15 (seed's CAL objects); pseudo-test: seed's DEV objects, epochs >= 2024-07-15.
# Rule fixed in advance: among variants meeting cov>=0.88 and worst>=0.80 (mean over splits), lowest storm Winkler.
import sys, copy, numpy as np, pandas as pd, yaml
sys.path.insert(0, "/home/claude/dicp")
from astropy.time import Time
import src.algorithms.dicp as D
from src.baselines.baselines import FlohrerLookup
from evaluation.metrics import summarize, winkler
cfg0 = yaml.safe_load(open("/home/claude/dicp/configs/default.yaml"))
cfg0["objscale"] = {"K": 30, "n0": 10}
fix = copy.deepcopy(cfg0); fix["aci"].update(state_clip=True, alpha_floor_frac=0.1)
df = pd.read_csv("/home/claude/dicp/data/processed/silver.csv.gz").dropna(subset=["e_R","e_S","e_W","adot_hat","alt_km"])
j = lambda s: Time(s).jd
lab = df.t_k + df.tau
hist = df[lab < j("2024-10-01")].reset_index(drop=True)
objs = np.sort(df.norad.unique())
roll = copy.deepcopy(cfg0); roll["aci"].update(gamma=0.0)   # rolling-buffer conformal: fixed level, recent scores
from src.baselines.baselines import SCP
def variants():
    yield "DI-CP-O rolling", lambda: D.DICP(roll, use_objscale=True)
    yield "DI-CP rolling (no obj scale)", lambda: D.DICP(roll)
    yield "Group-SCP rolling", lambda: SCP(roll, groups=True, aci=True, name="Group-SCP rolling")
    return
    yield "Lookup-Cov", lambda: FlohrerLookup(cfg0)
    yield "DI-CP static (locked)", lambda: D.DICP(cfg0, use_aci=False)
    yield "DI-CP-O static", lambda: D.DICP(cfg0, use_aci=False, use_objscale=True)
    yield "DI-CP-O ACI-fixed", lambda: D.DICP(fix, use_objscale=True)
    yield "ObjScale only (no physics) static", lambda: D.DICP(cfg0, use_aci=False, use_objscale=True, use_drag=False, use_kp=False)
rows = []
for seed in range(5):
    perm = np.random.default_rng(seed).permutation(objs)
    nd, nc = int(.2*len(objs)), int(.4*len(objs)); dev_o, cal_o = perm[:nd], perm[nd:nd+nc]
    lab_h = hist.t_k + hist.tau
    dev = hist[hist.norad.isin(dev_o) & (lab_h < j("2024-07-15"))]
    cal = hist[hist.norad.isin(cal_o) & (lab_h < j("2024-07-15"))]
    pt = hist[hist.norad.isin(dev_o) & (hist.t_k >= j("2024-07-15"))].reset_index(drop=True)
    storm = pt.kp_win.to_numpy() >= 5
    for name, mk in variants():
        m = mk(); m.history = hist
        m.fit(dev, cal, 0.1); r = m.predict(pt)
        s = summarize(pt, r, 0.1, cfg0); w = winkler(r["lo_S"], r["hi_S"], pt.e_S.to_numpy(), 0.1)
        rows.append(dict(seed=seed, method=name, cov=s["coverage"], worst=s["worst_group_coverage"],
                         storm_cov=r["covered"][storm].mean(), W=w.mean()/1e3, W_storm=w[storm].mean()/1e3,
                         W_med=np.median(w)/1e3, maxw=r["width_S"].max()/1e3))
        print(seed, name, f"{rows[-1]['cov']:.3f} {rows[-1]['worst']:.3f} {rows[-1]['W_storm']:.0f}", flush=True)
R = pd.DataFrame(rows); R.to_csv("/home/claude/diag/dev_select_round2.csv", index=False)
print(R.groupby("method")[["cov","worst","storm_cov","W","W_storm","W_med","maxw"]].mean().round(3).to_string())
