"""Plan v9 (test 8: PlanetiQ, GeoOptics, C/NOFS) analysis, written before any test-8 result existed (from v8_analysis.py).
--cap analyses the pre-registered capped arm (C1) instead of DI-CP v7.
Usage: python -I evaluation/v7_analysis.py [RESDIR] [--no2025]
Reads RESDIR/<year>/samples_seed0.csv.gz and summary.csv (default results/v9_qc); writes RESDIR/report[_cap].txt and paper/numbers_v9[cap].tex."""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.cluster_stats import cluster_compare
from evaluation.conf_stats import holm
from evaluation.screening import matched_logvol

O = "DICP+bal|r500hdk+sg"; PRIM = ["KpLookup+bal|rolling+sg", "Lookup+bal|static+sg", "KpLookup+bal|r500hdk+sg"]
R = next((x for x in sys.argv[1:] if not x.startswith("--")), "results/v9_qc"); NO25 = "--no2025" in sys.argv
CAP = "--cap" in sys.argv
if CAP:
    O = "DICP+bal|r500hdk+sg+cap90"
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
g["cl"] = g.gold_sat.astype(str) + "-" + g.year.astype(str)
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
h1 = cov_o >= .88 and st_o >= .88 and yrs_ok >= (3 if ny == 4 else int(np.ceil(3 * ny / 4)))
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
open(R + "/report" + ("_cap" if CAP else "") + ".txt", "w").write("\n".join(out) + "\n")
M = lambda n, v: f"\\newcommand{{\\{n}}}{{{v}}}"  # noqa: E731
mac = [M(("EigC" if CAP else "Eig") + "N", f"{len(g):,}".replace(",", "\\,")), M(("EigC" if CAP else "Eig") + "Nstorm", f"{len(st):,}".replace(",", "\\,")), M(("EigC" if CAP else "Eig") + "Ncl", st.cl.nunique()),
       M(("EigC" if CAP else "Eig") + "Cov", f"{100*(g[f'm|{O}']<=1).mean():.1f}"), M(("EigC" if CAP else "Eig") + "Storm", f"{100*(st[f'm|{O}']<=1).mean():.1f}"),
       M(("EigC" if CAP else "Eig") + "KpCov", f"{100*(g[f'm|{PRIM[0]}']<=1).mean():.1f}"), M(("EigC" if CAP else "Eig") + "KpStorm", f"{100*(st[f'm|{PRIM[0]}']<=1).mean():.1f}"),
       M(("EigC" if CAP else "Eig") + "Win", f"{nwin}"), M(("EigC" if CAP else "Eig") + "Nc", f"{nc}")]
for c, t in zip(PRIM, ["Kp", "Lk", "Kpf"]):
    mac += [M(("EigC" if CAP else "Eig") + f"Vol{t}", f"{res[c][0]:.2f}"), M(("EigC" if CAP else "Eig") + f"Vol{t}Lo", f"{res[c][1]:.2f}"), M(("EigC" if CAP else "Eig") + f"Vol{t}Hi", f"{res[c][2]:.2f}"),
            M(("EigC" if CAP else "Eig") + f"Gain{t}", f"{h3[c]['gain_pct']:.1f}")]
for c, t in [("DecLookup+bal|rolling", "Dec"), ("MLVar|static", "ML"), ("DICP-nodrag+bal|static", "NoDrag"), ("DICP-nokp+bal|static", "NoKp"), ("DICP-ellip|static", "Ell"), ("DICP+bal|rolling", "Roll"), ("CQR|static", "CQR")]:
    if c in res:
        mac.append(M(("EigC" if CAP else "Eig") + f"Vol{t}", f"{res[c][0]:.2f}"))
open("paper/numbers_v9" + ("cap" if CAP else "") + ".tex", "w").write("\n".join(mac) + "\n")


# ---- plan v8 secondary analyses (H2b, S1, S2, S3), pre-specified ----
import itertools
st2 = g[g.kp_win >= 5].reset_index(drop=True)
units = sorted(st2.cl.unique()); by = {u: st2[st2.cl == u] for u in units}
rng2 = np.random.default_rng(2027); pv = []
for c in PRIM:
    rc = np.array([matched_logvol(by[u][f"m|{O}"].to_numpy(), by[u][f"lv|{O}"].to_numpy(), .9) -
                   matched_logvol(by[u][f"m|{c}"].to_numpy(), by[u][f"lv|{c}"].to_numpy(), .9) for u in units if len(by[u]) >= 100])
    fl = rng2.choice([-1, 1], size=(100000, len(rc)))
    p1 = ((fl * rc).mean(1) <= rc.mean()).mean(); pv.append(p1)
    P(f"H2b sign-flip vs {c}: clusters={len(rc)} mean log ratio={rc.mean():.3f} (ratio {np.exp(rc.mean()):.2f}) one-sided p={p1:.4f}")
o_ = np.argsort(pv); adj = np.empty(3); run = 0
for r_, i_ in enumerate(o_):
    run = max(run, min(1, (3 - r_) * pv[i_])); adj[i_] = run
P("H2b Holm:", [round(a, 4) for a in adj])
for c in PRIM:
    P(f"S1 deployable vs {c}: storm cov DI-CP={(st2[f'm|{O}']<=1).mean():.3f} comp={(st2[f'm|{c}']<=1).mean():.3f} "
      f"storm gm-volume ratio={np.exp(st2[f'lv|{O}'].mean()-st2[f'lv|{c}'].mean()):.3f}")
P("S2: run evaluation/false_alerts.py with results/v8_qc (density per spacecraft altitude)")
try:
    alt = pd.read_csv(R + "/sat_alt.csv").set_index("sat").alt
    st2["band"] = pd.cut(st2.gold_sat.map(alt), [0, 450, 550, 2000], labels=["<450", "450-550", ">550"])
    for b, x in st2.groupby("band", observed=True):
        P(f"S3 band {b}: n={len(x)} " + " ".join(f"{c.split('+')[0]}/{c.split('|')[1]}="
          f"{np.exp(matched_logvol(x[f'm|{O}'].to_numpy(), x[f'lv|{O}'].to_numpy(), .9) - matched_logvol(x[f'm|{c}'].to_numpy(), x[f'lv|{c}'].to_numpy(), .9)):.3f}" for c in PRIM))
except FileNotFoundError:
    P("S3: sat_alt.csv missing")
open(R + "/report" + ("_cap" if CAP else "") + ".txt", "w").write("\n".join(out) + "\n")

if not CAP:
    V7 = "DICP+bal|r500hdk+sg"; CP = "DICP+bal|r500hdk+sg+cap90"
    if f"m|{CP}" in st2:
        kv, kc = np.quantile(st2[f"m|{V7}"], .9), np.quantile(st2[f"m|{CP}"], .9)
        P(f"C2 capped/v7 storm: geometric matched-miss ratio="
          f"{np.exp(matched_logvol(st2[f'm|{CP}'].to_numpy(), st2[f'lv|{CP}'].to_numpy(), .9) - matched_logvol(st2[f'm|{V7}'].to_numpy(), st2[f'lv|{V7}'].to_numpy(), .9)):.3f} "
          f"arithmetic ratio={np.mean(np.exp(st2[f'lv|{CP}']) * kc ** 3) / np.mean(np.exp(st2[f'lv|{V7}']) * kv ** 3):.3f}")
    open(R + "/report.txt", "w").write("\n".join(out) + "\n")
