"""Plan v7 (test 6: KOMPSAT-5, PAZ) analysis, written before any test-6 result existed.
Usage: python -I evaluation/v7_analysis.py [RESDIR] [--no2025]
Reads RESDIR/<year>/samples_seed0.csv.gz and summary.csv (default results/v7_qc); writes RESDIR/report.txt and paper/numbers_v7.tex."""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.cluster_stats import cluster_compare
from evaluation.conf_stats import holm
from evaluation.screening import matched_logvol

O = "DICP+bal|r500hdk+sg"; PRIM = ["KpLookup+bal|rolling+sg", "Lookup+bal|static+sg", "KpLookup+bal|r500hdk+sg"]
GRP = {"KOMPSAT-5": "K5", "PAZ": "PAZ"}
R = next((x for x in sys.argv[1:] if not x.startswith("--")), "results/v7_qc"); NO25 = "--no2025" in sys.argv
out = []
P = lambda *x: (print(*x), out.append(" ".join(str(y) for y in x)))  # noqa: E731
S, D = [], []
for d in sorted(glob.glob(R + "/20*/")):
    y = int(os.path.basename(d.rstrip("/")))
    if not os.path.exists(d + "samples_seed0.csv.gz") or (NO25 and y == 2025):
        continue
    s = pd.read_csv(d + "summary.csv"); s["year"] = y; S.append(s)
    x = pd.read_csv(d + "samples_seed0.csv.gz"); x["year"] = y; D.append(x)
S = pd.concat(S); g = pd.concat(D, ignore_index=True)
g["cl"] = g.gold_sat.map(GRP) + "-" + g.year.astype(str)
st = g[g.kp_win >= 5.0].reset_index(drop=True)
k = lambda x, m: matched_logvol(x[f"m|{m}"].to_numpy(), x[f"lv|{m}"].to_numpy(), .9)  # noqa: E731
r = lambda x, a, b: float(np.exp(k(x, a) - k(x, b)))  # noqa: E731
ms = [c[2:] for c in g.columns if c.startswith("m|")]
P(f"test forecasts {len(g)}, storm {len(st)}, satellites {g.gold_sat.nunique()}, clusters {g.cl.nunique()}, storm clusters {st.cl.nunique()}")
P("\nvalid years (worst>=0.80) per method, of", S.year.nunique(), ":", str({m: int((S[(S.method==m)&(S.alpha==.1)].worst>=.80).sum()) for m in ms}) + "\n== H1 validity (pooled over satellite-years), alpha=0.10 ==")
for m in ms:
    cov = (g[f"m|{m}"] <= 1).mean(); sc = (st[f"m|{m}"] <= 1).mean()
    grp = g.assign(h=np.digitize(g.tau, [1, 3]), c=(g[f"m|{m}"] <= 1)).groupby(["h", "gold_sat"]).c.mean()
    sw = S[(S.method == m) & (S.alpha == 0.10)]
    P(f"{m:26s} cov={cov:.3f} storm={sc:.3f} worst(h x sat)={grp.min():.3f} worst(plan groups, min over years)={sw.worst.min():.3f} mean storm W_S={sw.W_S_storm.mean()/1e3:.1f}km")
P("\n== H2 primary: storm screening volume at matched 10% miss, DI-CP / comparator; cluster bootstrap over trajectory-group x year ==")
units = sorted(st.cl.unique()); by = {u: st[st.cl == u] for u in units}; rng = np.random.default_rng(2027)
res = {}
for c in PRIM + [m for m in ms if m not in PRIM + [O]]:
    b = np.array([r(pd.concat([by[u] for u in rng.choice(units, len(units))]), O, c) for _ in range(2000 if c in PRIM else 400)])
    pt = r(st, O, c); p1 = (1 + np.sum(b >= 1)) / (len(b) + 1); res[c] = (pt, *np.quantile(b, [.025, .975]), p1)
    ar = float(np.exp(np.log(np.mean(np.exp(st[f"lv|{O}"] + 3*np.log(np.quantile(st[f"m|{O}"], .9)) - 20))) - np.log(np.mean(np.exp(st[f"lv|{c}"] + 3*np.log(np.quantile(st[f"m|{c}"], .9)) - 20)))))
    P(f"{c:26s} ratio={pt:.3f} 95%[{res[c][1]:.2f},{res[c][2]:.2f}] p1={p1:.4f} arith={ar:.3f}")
pd.DataFrame([(c, *v) for c, v in res.items()], columns=["method", "ratio", "lo", "hi", "p1"]).to_csv(R + "/h2_ratios" + ("_no2025" if NO25 else "") + ".csv", index=False)
adj = holm([res[c][3] for c in PRIM])
P("Holm p:", [round(a, 4) for a in adj], "H2 CONFIRMED:", all(res[c][2] < 1 for c in PRIM))
yrs_ok = int((S[(S.method == O) & (S.alpha == .1)].worst >= .80).sum()); ny = S.year.nunique()
cov_o, st_o = (g[f"m|{O}"] <= 1).mean(), (st[f"m|{O}"] <= 1).mean()
h1 = cov_o >= .88 and st_o >= .88 and yrs_ok >= (6 if ny == 9 else int(np.ceil(2 * ny / 3)))
k7 = g[g.kp_win >= 7]
P(f"H1: pooled cov={cov_o:.3f} storm={st_o:.3f} years worst>=0.80: {yrs_ok}/{ny} -> {'VALID' if h1 else 'NOT VALID'};"
  f" H1b Kp>=7 coverage={(k7[f'm|{O}'] <= 1).mean() if len(k7) else float('nan'):.3f} (n={len(k7)})")
P("CLAIM (H1 and H2):", "CONFIRMED" if (h1 and all(res[c][2] < 1 for c in PRIM)) else "NOT CONFIRMED")
# cross-fitted (deployable) k: alternate storm weeks
wk = (st.t_k // 7).astype(int).to_numpy(); od = (wk % 2 == 1)
def cf(m):
    v = []
    for tr, te in ((od, ~od), (~od, od)):
        kk = np.quantile(st[f"m|{m}"][tr], .9); v.append(st[f"lv|{m}"][te] + 3 * np.log(kk))
    return np.concatenate(v).mean()
P("cross-fitted ratios:", {c: round(float(np.exp(cf(O) - cf(c))), 3) for c in PRIM})
P("\n== G generality: per cluster (>=500 storm forecasts) ratio vs Kp-lookup / Lookup ==")
nwin = 0; nc = 0
for u in units:
    x = by[u]
    if len(x) >= 500:
        a, b2 = r(x, O, PRIM[0]), r(x, O, PRIM[2]); nc += 1; nwin += a < 1
        P(f"  {u:14s} n={len(x):6d} vsKp={a:.2f} vsKpf={b2:.2f} covDICP={(x[f'm|{O}']<=1).mean():.3f} covKp={(x[f'm|{PRIM[0]}']<=1).mean():.3f}")
P(f"clusters with ratio<1 vs Kp-lookup: {nwin}/{nc}")
P("\n== per satellite and per horizon, Kp>=7 ==")
for s_ in sorted(st.gold_sat.unique()):
    x = st[st.gold_sat == s_]; P(f"  {s_:11s} n={len(x):6d} vsKp={r(x,O,PRIM[0]):.2f} vsLk={r(x,O,PRIM[1]):.2f}")
for lo, hi in [(0, 1), (1, 3), (3, 7.01)]:
    x = st[(st.tau >= lo) & (st.tau < hi)]; P(f"  tau {lo}-{hi}: vsKp={r(x,O,PRIM[0]):.2f} vsLk={r(x,O,PRIM[1]):.2f}")
x7 = g[g.kp_win >= 7]
if len(x7) > 300:
    P(f"  Kp>=7: n={len(x7)} vsKp={r(x7,O,PRIM[0]):.2f} vsLk={r(x7,O,PRIM[1]):.2f} covDICP={(x7[f'm|{O}']<=1).mean():.3f} covKp={(x7[f'm|{PRIM[0]}']<=1).mean():.3f}")
P("\n== H3: storm along-track Winkler (ISO-week sign-flip) ==")
h3 = {c: cluster_compare(g, O, c) for c in PRIM}; a3 = holm([h3[c]["p_signflip"] for c in PRIM])
for c, a in zip(PRIM, a3):
    q = h3[c]; P(f"  {c:22s} gain={q['gain_pct']:+.1f}% [{q['ci_lo']:+.1f},{q['ci_hi']:+.1f}] raw p={q['p_signflip']:.5f} holm={a:.5f} weeks={q['clusters']}")
open(R + "/report" + ("_no2025" if NO25 else "") + ".txt", "w").write("\n".join(out) + "\n")
M = lambda n, v: f"\\newcommand{{\\{n}}}{{{v}}}"  # noqa: E731
mac = [M("SixN", f"{len(g):,}".replace(",", "\\,")), M("SixNstorm", f"{len(st):,}".replace(",", "\\,")), M("SixNcl", st.cl.nunique()),
       M("SixCov", f"{100*(g[f'm|{O}']<=1).mean():.1f}"), M("SixStorm", f"{100*(st[f'm|{O}']<=1).mean():.1f}"),
       M("SixKpCov", f"{100*(g[f'm|{PRIM[0]}']<=1).mean():.1f}"), M("SixKpStorm", f"{100*(st[f'm|{PRIM[0]}']<=1).mean():.1f}"),
       M("SixWin", f"{nwin}"), M("SixNc", f"{nc}")]
for c, t in zip(PRIM, ["Kp", "Lk", "Kpf"]):
    mac += [M(f"SixVol{t}", f"{res[c][0]:.2f}"), M(f"SixVol{t}Lo", f"{res[c][1]:.2f}"), M(f"SixVol{t}Hi", f"{res[c][2]:.2f}"),
            M(f"SixGain{t}", f"{h3[c]['gain_pct']:.1f}")]
for c, t in [("DecLookup+bal|rolling", "Dec"), ("MLVar|static", "ML"), ("DICP-nodrag+bal|static", "NoDrag"), ("DICP-nokp+bal|static", "NoKp"), ("DICP-ellip|static", "Ell"), ("DICP+bal|rolling", "Roll"), ("CQR|static", "CQR")]:
    if c in res:
        mac.append(M(f"SixVol{t}", f"{res[c][0]:.2f}"))
open("paper/numbers_v7" + ("_no2025" if NO25 else "") + ".tex", "w").write("\n".join(mac) + "\n")
