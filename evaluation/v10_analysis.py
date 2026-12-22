"""Plan v10 (test 9, calendar 2024) analysis, written before any 2024 TLE was available. usage:
python -I evaluation/v10_analysis.py RESULTS_DIR GOLD_CSV   -> RESULTS_DIR/report.txt, paper/numbers_v10_auto.tex (QC run only)
Deployable alpha=0.10 boxes throughout. Clusters = spacecraft (one year)."""
import glob, json, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, ".")
RES, GOLD = sys.argv[1], sys.argv[2]
P1, P2 = "DecLookup+bal|rolling+sg", "DICP+bal|r500hdk+sg"
KP, LK, KPF = "KpLookup+bal|rolling+sg", "Lookup+bal|static+sg", "KpLookup+bal|r500hdk+sg"
FAM = [(P1, KP), (P1, LK), (P2, KP), (P2, LK), (P2, KPF)]
UNG = {P1: "DecLookup+bal|rolling", P2: "DICP+bal|r500hdk", KP: "KpLookup+bal|rolling", LK: "Lookup+bal|static", KPF: "KpLookup+bal|r500hdk"}
ids = pd.read_csv("confirmatory/v10_norad_ids.csv"); MIS = dict(zip(ids.norad, ids.mission))
g = pd.read_csv(glob.glob(RES + "/2024/samples_seed0.csv.gz")[0])
_n = g.gold_sat.value_counts(); g = g[g.gold_sat.isin(_n[_n >= 300].index)].reset_index(drop=True)   # plan v10: >= 300 test forecasts
g["norad"] = g.gold_sat.str.replace("SP-", "").astype(int); g["mission"] = g.norad.map(MIS).fillna("other")
gold = pd.read_csv(GOLD, usecols=["gold_sat", "t_k", "tau", "alt_km", "adot_hat"])
alt = gold.groupby("gold_sat").alt_km.mean(); g["alt"] = g.gold_sat.map(alt)
# SATCAT density (copied from evaluation/false_alerts.py)
RE = 6378.137
sc = pd.read_csv("data/raw/satcat.csv"); sc = sc[(sc.ORBIT_CENTER == "EA") & sc.PERIGEE.notna() & sc.APOGEE.notna()]
sc["L"] = pd.to_datetime(sc.LAUNCH_DATE, errors="coerce"); sc["D"] = pd.to_datetime(sc.DECAY_DATE, errors="coerce")
edges = np.arange(200, 1201, 5.0); mid = 0.5 * (edges[1:] + edges[:-1]); shell = 4 / 3 * np.pi * ((RE + edges[1:]) ** 3 - (RE + edges[:-1]) ** 3)
s = sc[(sc.L < "2024-12-31") & ((sc.D.isna()) | (sc.D > "2024-01-01"))]; n = np.zeros(len(mid))
for hp, ha in zip(s.PERIGEE.to_numpy(float), s.APOGEE.to_numpy(float)):
    lo, hi = max(hp, 200), min(ha, 1200)
    if hi < 200 or lo > 1200: continue
    if hi - lo < 5: n[min(int((lo - 200) // 5), len(n) - 1)] += 1; continue
    n += np.clip(np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo), 0, None) / (hi - lo)
rho = n / shell
g["dens"] = rho[np.clip(np.searchsorted(edges, g.alt.to_numpy()) - 1, 0, len(mid) - 1)]
g["storm"] = g.kp_win >= 5
g["date"] = pd.to_datetime(g.t_k - 2440587.5, unit="D")
out = []; P = lambda *a: (print(*a), out.append(" ".join(map(str, a))))
st = g[g.storm].copy()
M = sorted({m for pair in FAM for m in pair} | {"DICP-nokp+bal|r500hdk+sg", "DecLookup+bal|r500hdk+sg"})
sats = sorted(g.gold_sat.unique())
P(f"test 9: {len(g)} forecasts, {len(st)} storm, {g.gold_sat.nunique()} spacecraft, missions {g.mission.value_counts().to_dict()}")
P(f"storm forecasts per mission {st.mission.value_counts().to_dict()}")
# H1
P("\n== H1 coverage (overall / storm / Kp>=7 / worst-month storm / 2024-05-10..14 / 2024-10-10..13)")
cov = {}
for m in M + list(UNG.values()):
    w = st.groupby(st.date.dt.month)[f"m|{m}"].apply(lambda v: (v <= 1).mean() if len(v) >= 200 else np.nan)
    may = g[(g.date >= "2024-05-10") & (g.date < "2024-05-15")]; octo = g[(g.date >= "2024-10-10") & (g.date < "2024-10-14")]
    c = dict(all=(g[f"m|{m}"] <= 1).mean(), storm=(st[f"m|{m}"] <= 1).mean(), kp7=(g[g.kp_win >= 7][f"m|{m}"] <= 1).mean(),
             worst=w.min(), may=(may[f"m|{m}"] <= 1).mean(), octo=(octo[f"m|{m}"] <= 1).mean(), nmay=len(may), noct=len(octo))
    cov[m] = c
    P(f"  {m:27s} {c['all']:.3f} / {c['storm']:.3f} / {c['kp7']:.3f} / {c['worst']:.3f} / {c['may']:.3f} (n={c['nmay']}) / {c['octo']:.3f} (n={c['noct']})"
      + ("   H1 " + ("PASS" if c['all'] >= .88 and c['storm'] >= .88 else "FAIL") if m in (P1, P2) else ""))
# per-satellite sums
for m in M:
    st[f"a|{m}"] = st.dens * np.exp(st[f"lv|{m}"] - 3 * np.log(1e3))
agg = {"n": ("kp_win", "size")}
for m in M:
    agg[f"A|{m}"] = (f"a|{m}", "sum"); agg[f"L|{m}"] = (f"lv|{m}", "sum")
c = st.groupby(["gold_sat", "mission"]).agg(**agg).reset_index()
def gv(cc, o, m): return (cc[f"L|{o}"].sum() - cc[f"L|{m}"].sum()) / cc.n.sum()
def fa(cc, o, m): return np.log(cc[f"A|{o}"].sum() / cc[f"A|{m}"].sum())
rng = np.random.default_rng(2027); B = 2000; idx = [rng.integers(0, len(c), len(c)) for _ in range(B)]
def ci(f, o, m, cc=c):
    b = [f(cc.iloc[i], o, m) for i in idx] if cc is c else [f(cc.iloc[np.random.default_rng(2027 + k).integers(0, len(cc), len(cc))], o, m) for k in range(B)]
    return np.exp(f(cc, o, m)), *np.exp(np.quantile(b, [0.025, 0.975]))
def signflip(o, m):
    d = (c[f"L|{o}"] - c[f"L|{m}"]) / c.n; T = d.mean(); r = np.random.default_rng(2027)
    F = np.array([(d * r.choice([-1, 1], len(d))).mean() for _ in range(10000)])
    return (1 + np.sum(F <= T)) / (1 + len(F))
P(f"\n== H2 storm geometric-volume ratios (deployable), {len(c)} spacecraft clusters; Holm over the 5-member family")
res = []
for o, m in FAM:
    r, lo, hi = ci(gv, o, m); p = signflip(o, m); res.append([o, m, r, lo, hi, p])
ps = np.array([x[5] for x in res]); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
for k, i in enumerate(order):
    run = max(run, min(1, (len(ps) - k) * ps[i])); adj[i] = run
H2 = {}
for (o, m, r, lo, hi, p), a in zip(res, adj):
    H2.setdefault(o, []).append(hi < 1 and a < 0.05)
    P(f"  {o} vs {m}: {r:.3f} [{lo:.3f}, {hi:.3f}]  sign-flip p={p:.4f}  Holm {a:.4f}  {'pass' if hi < 1 and a < 0.05 else 'fail'}")
for o in (P1, P2):
    h1 = cov[o]['all'] >= .88 and cov[o]['storm'] >= .88
    P(f"  CLAIM {o}: H1 {'pass' if h1 else 'fail'}, H2 {'pass' if all(H2[o]) else 'fail'} -> {'CONFIRMED' if h1 and all(H2[o]) else 'NOT CONFIRMED'}")
P("\n== S1 expected false alerts (arithmetic, SATCAT 2024 density), deployable")
for o, m in FAM + [(P1, KPF)]:
    r, lo, hi = ci(fa, o, m); P(f"  {o} vs {m}: {r:.3f} [{lo:.3f}, {hi:.3f}]")
P("\n== S1 per mission storm geometric-volume ratio vs guarded Kp-lookup (P1, P2) and clusters")
pm = []
for ms, cc in c.groupby("mission"):
    row = [ms, len(cc), int(cc.n.sum())] + [np.exp(gv(cc, o, KP)) for o in (P1, P2)]; pm.append(row)
    P(f"  {ms:10s} sats {row[1]:3d} storm n {row[2]:6d}  P1 {row[3]:.3f}  P2 {row[4]:.3f}")
P("\n== S1 storm guard: storm coverage unguarded -> guarded; quiet / storm volume cost")
for gm, um in UNG.items():
    q = g[~g.storm]
    P(f"  {gm:27s} {(st[f'm|{um}'] <= 1).mean():.3f} -> {(st[f'm|{gm}'] <= 1).mean():.3f}  quiet x{np.exp((q[f'lv|{gm}'] - q[f'lv|{um}']).mean()):.2f} storm x{np.exp((st[f'lv|{gm}'] - st[f'lv|{um}']).mean()):.2f}")
P("\n== S1 matched-miss (shape) storm ratios")
for o, m in FAM:
    k = lambda x: np.quantile(st[f"m|{x}"], 0.9)
    P(f"  {o} vs {m}: {np.exp(st[f'lv|{o}'].mean() + 3*np.log(k(o)) - st[f'lv|{m}'].mean() - 3*np.log(k(m))):.3f}")
P("\n== S3 decay-rate spread vs P1 gain (spacecraft with >= 300 storm forecasts)")
gt = gold[(gold.tau < 1.5)]; gt = gt[(gt.t_k >= pd.Timestamp("2024-05-01").to_julian_date()) & (gt.t_k < pd.Timestamp("2024-12-24").to_julian_date())]
sd = gt[gt.adot_hat != 0].groupby("gold_sat").adot_hat.apply(lambda v: np.log(np.abs(v)).std())
cc = c[c.n >= 300].copy(); cc["sd"] = cc.gold_sat.map(sd); cc["lr"] = (cc[f"L|{P1}"] - cc[f"L|{KP}"]) / cc.n
rho_, _ = spearmanr(cc.sd, cc.lr); r = np.random.default_rng(2027)
perm = np.array([spearmanr(cc.sd, r.permutation(cc.lr.to_numpy()))[0] for _ in range(10000)])
p3 = (1 + np.sum(perm <= rho_)) / (1 + len(perm)) if np.isfinite(rho_) else float('nan')
P(f"  n={len(cc)} spacecraft, Spearman {rho_:.3f}, one-sided permutation p={p3:.4f} -> {'supported' if p3 < 0.05 and rho_ < 0 else 'not supported'}")
open(RES + "/report.txt", "w").write("\n".join(out) + "\n")
json.dump({"cov": cov, "h2": [[o, m, r, lo, hi, p, a] for (o, m, r, lo, hi, p), a in zip(res, adj)], "pm": pm,
           "s3": [len(cc), rho_, p3], "n": len(g), "nstorm": len(st), "nsat": int(g.gold_sat.nunique())},
          open(RES + "/summary.json", "w"), indent=1, default=float)
