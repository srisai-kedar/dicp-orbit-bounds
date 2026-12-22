"""Plan v11 (test 10) analysis, written before any test-10 data were read. usage: python -I evaluation/v11_analysis.py RESULTS_DIR"""
import glob, json, sys
import numpy as np, pandas as pd
RES = sys.argv[1]
PAIRS = [("KpLookup+bal|rolling+sgF", "KpLookup+bal|rolling+sg"), ("DecLookup+bal|rolling+sgF", "DecLookup+bal|rolling+sg")]
DESC = ["KpLookup+bal|rolling", "DecLookup+bal|rolling", "Lookup+bal|static+sg", "KpLookup+bal|aci", "DICP+bal|r500hdk+sg"]
MIS = {"SP-31698": "TerraSAR-X", "SP-36605": "TanDEM-X", "SP-38771": "MetOp-B", "SP-43689": "MetOp-C"}
D = []
for f in sorted(glob.glob(RES + "/*/samples_seed0.csv.gz")):
    x = pd.read_csv(f); x["yr"] = f.split("/")[-2]; D.append(x)
g = pd.concat(D, ignore_index=True)
g["cl"] = g.gold_sat + ":" + g.yr
n = g.cl.value_counts(); g = g[g.cl.isin(n[n >= 300].index)].reset_index(drop=True)
g["mission"] = g.gold_sat.map(MIS).fillna("COSMIC-2")
st, s7, q = g.kp_win >= 5, g.kp_win >= 7, g.kp_win < 5
out = []; P = lambda *a: (print(*a), out.append(" ".join(map(str, a))))
P(f"test 10: {len(g)} forecasts, {int(st.sum())} storm, {g.cl.nunique()} spacecraft-years, {g.mission.value_counts().to_dict()}")
cov = lambda m, mask: float((g.loc[mask, 'm|' + m] <= 1).mean())
P("\n== coverage overall / storm / Kp>=7 / quiet")
for m in [x for p in PAIRS for x in p] + DESC:
    P(f"  {m:28s} {cov(m, slice(None)):.3f} / {cov(m, st):.3f} / {cov(m, s7):.3f} / {cov(m, q):.3f}")
c = g.groupby("cl").agg(n=("kp_win", "size"), **{f"L|{m}": (f"lv|{m}", "sum") for p in PAIRS for m in p}).reset_index()
rng = np.random.default_rng(2027); idx = [rng.integers(0, len(c), len(c)) for _ in range(2000)]
res = []
for new, ref in PAIRS:
    f = lambda cc: (cc[f"L|{new}"].sum() - cc[f"L|{ref}"].sum()) / cc.n.sum()
    r = np.exp(f(c)); lo, hi = np.exp(np.quantile([f(c.iloc[i]) for i in idx], [0.025, 0.975]))
    d = (c[f"L|{new}"] - c[f"L|{ref}"]) / c.n; r2 = np.random.default_rng(2027)
    F = np.array([(d * r2.choice([-1, 1], len(d))).mean() for _ in range(10000)]); p = (1 + np.sum(F <= d.mean())) / 10001
    res.append([new, ref, r, lo, hi, p])
ps = np.array([x[5] for x in res]); o = np.argsort(ps); adj = np.empty(2); run = 0
for k, i in enumerate(o): run = max(run, min(1, (2 - k) * ps[i])); adj[i] = run
P("\n== H1-H3 (H3: total geometric volume new/reference, spacecraft-year clusters)")
summ = {}
for (new, ref, r, lo, hi, p), a in zip(res, adj):
    h1 = cov(new, st) >= 0.88 and cov(new, slice(None)) >= 0.88; h2 = cov(new, st) >= cov(ref, st) - 0.005; h3 = hi < 1 and a < 0.05
    sv = np.exp(g.loc[st, 'lv|' + new].mean() - g.loc[st, 'lv|' + ref].mean()); qv = np.exp(g.loc[q, 'lv|' + new].mean() - g.loc[q, 'lv|' + ref].mean())
    P(f"  {new} vs {ref}: H1 {'pass' if h1 else 'fail'} (storm {cov(new, st):.3f}); H2 {'pass' if h2 else 'fail'} (ref storm {cov(ref, st):.3f}); "
      f"H3 ratio {r:.3f} [{lo:.3f}, {hi:.3f}] p={p:.4f} Holm {a:.4f} {'pass' if h3 else 'fail'}; storm vol x{sv:.3f}, quiet x{qv:.3f}"
      + ("  -> CONFIRMED" if h1 and h2 and h3 else "  -> NOT CONFIRMED"))
    summ[new] = dict(h1=h1, h2=h2, h3=h3, ratio=r, lo=lo, hi=hi, p=p, holm=a, storm=cov(new, st), ref_storm=cov(ref, st), kp7=cov(new, s7), ref_kp7=cov(ref, s7), sv=sv, qv=qv)
P("\n== per mission: storm coverage new/ref and total volume ratio (primary pair)")
new, ref = PAIRS[0]
for ms, x in g.groupby("mission"):
    s_ = x.kp_win >= 5
    P(f"  {ms:11s} n {len(x):6d} storm {int(s_.sum()):5d}  cov {(x.loc[s_, 'm|'+new] <= 1).mean():.3f}/{(x.loc[s_, 'm|'+ref] <= 1).mean():.3f}  vol x{np.exp(x['lv|'+new].mean()-x['lv|'+ref].mean()):.3f}")
open(RES + "/report.txt", "w").write("\n".join(out) + "\n"); json.dump(summ, open(RES + "/summary.json", "w"), indent=1, default=float)
