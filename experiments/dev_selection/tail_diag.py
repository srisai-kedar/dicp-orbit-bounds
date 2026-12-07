# DEVELOPMENT diagnostic: decompose along-track Winkler into width and miss-penalty parts by decay class.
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
dclass = pd.qcut(np.log10(np.abs(test.adot_hat)+1e-12), 5, labels=["d1 slow","d2","d3","d4","d5 fast"])
rows = []
for name, m in [("DICP", V2Method("DICP", DragScale(cfg), "h", "rolling")), ("DICP-lam", V2Method("DL", DragScale(cfg, fit_lambda=True), "h", "rolling")), ("DICP-lam-p", V2Method("DLP", DragScale(cfg, fit_lambda=True, fit_p=True), "h", "rolling")), ("KpLookup", V2Method("KpL", LookupScale(True), "h", "rolling"))]:
    m.fit(dev, cal, 0.1); r = m.predict(test)
    if hasattr(m.scale, "norm"): print(name, "lambda", m.scale.norm.lam, "p", m.scale.norm.p, "floors", {k:(round(v[0]),v[1]) for k,v in m.scale.norm.s.items()}); hS = r["half"][:, 1]; e = np.abs(test.e_S.to_numpy())
    width = 2*hS; pen = 20*np.maximum(e-hS, 0)
    t = pd.DataFrame({"d": dclass, "width": width/1e3, "pen": pen/1e3, "cov": r["covered"], "covS": e <= hS})
    g = t.groupby("d", observed=True).agg(width=("width","mean"), pen=("pen","mean"), covS=("covS","mean"), cov=("cov","mean"))
    g["W"] = g.width + g.pen; g["method"] = name; rows.append(g.reset_index())
R = pd.concat(rows); print(R.round(3).to_string(index=False))
print("share of DICP mean W_S from fastest quintile:", )
