"""Post hoc unified re-analysis (2026-12-22, after blind reviews): the frozen final method set run on all eight datasets
with one evaluation rule. Not confirmatory for tests 1-5 (their data had been seen); tests 6-8 are the confirmatory runs
of the same method. Endpoints are DEPLOYABLE (each method's own calibrated alpha=0.10 boxes, no test-set rescaling):
coverage (all, storm Kp_win>=5, Kp_win>=7), expected false alerts in storm windows (SATCAT density x box volume,
arithmetic mean), and the geometric-mean storm volume. Shape-only matched-miss ratios are secondary.
Inference: satellite x year cluster bootstrap (2000 draws, seed 2027), stratified by test for pooled estimates;
random-effects (DerSimonian-Laird) meta-analysis over missions with tau, I^2 and a 95% prediction interval.
usage: python -I evaluation/unified.py"""
import glob, json, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
# SATCAT shell density, copied from evaluation/false_alerts.py (that module runs its report on import)
RE = 6378.137
sc = pd.read_csv("data/raw/satcat.csv")
sc = sc[(sc.ORBIT_CENTER == "EA") & sc.PERIGEE.notna() & sc.APOGEE.notna()]
sc["L"] = pd.to_datetime(sc.LAUNCH_DATE, errors="coerce"); sc["D"] = pd.to_datetime(sc.DECAY_DATE, errors="coerce")
edges = np.arange(200, 1201, 5.0); mid = 0.5 * (edges[1:] + edges[:-1])
shell = 4 / 3 * np.pi * ((RE + edges[1:]) ** 3 - (RE + edges[:-1]) ** 3)
def rho(year):
    s = sc[(sc.L < f"{year}-12-31") & ((sc.D.isna()) | (sc.D > f"{year}-01-01"))]
    n = np.zeros(len(mid))
    for hp, ha in zip(s.PERIGEE.to_numpy(float), s.APOGEE.to_numpy(float)):
        lo, hi = max(hp, 200), min(ha, 1200)
        if hi < 200 or lo > 1200: continue
        if hi - lo < 5: n[min(int((lo - 200) // 5), len(n) - 1)] += 1; continue
        ov = np.clip(np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo), 0, None); n += ov / (hi - lo)
    return n / shell   # objects per km^3

O = "DICP+bal|r500hdk+sg"
SIMPLE = ["DICP-nokp+bal|r500hdk+sg", "DecLookup+bal|rolling+sg", "DecLookup+bal|r500hdk+sg"]
GC = ["KpLookup+bal|rolling+sg", "Lookup+bal|static+sg", "KpLookup+bal|r500hdk+sg"]
UNG = {"DICP+bal|r500hdk+sg": "DICP+bal|r500hdk", "KpLookup+bal|rolling+sg": "KpLookup+bal|rolling",
       "Lookup+bal|static+sg": "Lookup+bal|static", "KpLookup+bal|r500hdk+sg": "KpLookup+bal|r500hdk",
       "DecLookup+bal|rolling+sg": "DecLookup+bal|rolling"}
ALL = [O] + SIMPLE + GC
GOLD = {"t1": "data/processed_conf/gold_conf.csv.gz", "t2": "data/processed_hist/gold_hist_qc.csv.gz",
        "t3": "data/processed_v4/gold_v4_qc.csv.gz", "t4": "data/processed_v5/gold_v5_qc.csv.gz",
        "t5": "data/processed_c2/gold_c2_qc.csv.gz", "t6": "data/processed_v7/gold_v7_qc.csv.gz",
        "t7": "data/processed_v8/gold_v8_qc.csv.gz", "t8": "data/processed_v9/gold_v9_qc.csv.gz"}
CONF = {"t6", "t7", "t8"}


def mission(s):
    s = str(s)
    for k, v in [("GRACEFO", "GRACE-FO"), ("GRACE", "GRACE"), ("Swarm", "Swarm"), ("Sentinel-1", "Sentinel-1"),
                 ("Sentinel-2", "Sentinel-2"), ("Sentinel-3", "Sentinel-3"), ("CHAMP", "CHAMP"), ("MetOp", "MetOp-B"),
                 ("TanDEM", "TerraSAR/TanDEM-X"), ("TerraSAR", "TerraSAR/TanDEM-X"), ("FORMOSAT7", "COSMIC-2"),
                 ("KOMPSAT", "KOMPSAT-5"), ("PAZ", "PAZ"), ("SP-58462", "PlanetiQ"), ("SP-60574", "PlanetiQ"),
                 ("SP-43143", "GeoOptics"), ("SP-43737", "GeoOptics"), ("SP-32765", "C/NOFS")]:
        if s.startswith(k):
            return v
    return "Spire" if s.startswith("SP-") else s


def load():
    D = []
    for t, gf in GOLD.items():
        alt = pd.read_csv(gf, usecols=["gold_sat", "alt_km"]).groupby("gold_sat").alt_km.mean()
        for f in sorted(glob.glob(f"results/uni/{t}/*/samples_seed0.csv.gz")):
            x = pd.read_csv(f, usecols=lambda c: c in ("t_k", "tau", "kp_win", "gold_sat") or ("|" in c and c.split("|", 1)[0] in ("m", "lv")
                                                                          and c.split("|", 1)[1] in set(ALL) | set(UNG.values())))
            x["test"] = t
            x["yr"] = pd.to_datetime(x.t_k - 2440587.5, unit="D").dt.year
            x["alt"] = x.gold_sat.map(alt).to_numpy()
            D.append(x)
    g = pd.concat(D, ignore_index=True)
    g["mission"] = g.gold_sat.map(mission)
    g["cl"] = g.test + ":" + g.gold_sat.astype(str) + ":" + g.yr.astype(str)
    R_ = {y: rho(y) for y in g.yr.unique()}
    g["dens"] = [R_[y][np.clip(np.searchsorted(edges, h) - 1, 0, len(mid) - 1)] for y, h in zip(g.yr, g.alt)]
    g["storm"] = g.kp_win >= 5
    return g


def cluster_sums(st, methods):
    """per-cluster sums needed for every ratio: n, sum alerts (deployable), sum log-volume."""
    agg = {"n": ("kp_win", "size")}
    for m in methods:
        st[f"a|{m}"] = st.dens * np.exp(st[f"lv|{m}"] - 3 * np.log(1e3))
        agg[f"A|{m}"] = (f"a|{m}", "sum"); agg[f"L|{m}"] = (f"lv|{m}", "sum")
    return st.groupby(["test", "mission", "cl"]).agg(**agg).reset_index()


def ratios(c, o, m):
    return (np.log(c[f"A|{o}"].sum() / c[f"A|{m}"].sum()),            # log expected-false-alert ratio (arithmetic)
            (c[f"L|{o}"].sum() - c[f"L|{m}"].sum()) / c.n.sum())        # log geometric-mean volume ratio


def boot(c, o, m, B=2000, seed=2027, strat="test"):
    rng = np.random.default_rng(seed); groups = [d for _, d in c.groupby(strat)]
    out = np.empty((B, 2))
    for b in range(B):
        x = pd.concat([d.iloc[rng.integers(0, len(d), len(d))] for d in groups])
        out[b] = ratios(x, o, m)
    return out


def dl(y, v):
    w = 1 / v; mu = np.sum(w * y) / w.sum(); Q = np.sum(w * (y - mu) ** 2); k = len(y)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - np.sum(w ** 2) / w.sum()))
    ws = 1 / (v + tau2); mu_r = np.sum(ws * y) / ws.sum(); se = np.sqrt(1 / ws.sum())
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    from scipy.stats import t as tdist
    pi = tdist.ppf(0.975, k - 2) * np.sqrt(tau2 + se ** 2) if k > 2 else np.nan
    return mu_r, se, tau2, I2, mu_r - pi, mu_r + pi, k


def main():
    g = load(); out = []; P = lambda *a: (print(*a), out.append(" ".join(map(str, a))))
    E = lambda v: f"{np.exp(v):.2f}"
    P(f"forecasts {len(g)}, storm {int(g.storm.sum())}, clusters {g.cl.nunique()}, missions {g.mission.nunique()}, tests {g.test.nunique()}")
    cov = []
    for (t), x in [(t, x) for t, x in g.groupby("test")] + [("all", g)]:
        st = x[x.storm]; s7 = x[x.kp_win >= 7]
        row = {"test": t, "n": len(x), "nstorm": len(st), "nclus": x.cl.nunique()}
        for m in ALL + list(set(UNG.values()) - set(ALL)):
            if f"m|{m}" not in x: continue
            row[f"cov|{m}"] = (x[f"m|{m}"] <= 1).mean(); row[f"storm|{m}"] = (st[f"m|{m}"] <= 1).mean()
            row[f"kp7|{m}"] = (s7[f"m|{m}"] <= 1).mean() if len(s7) else np.nan
            yrs = st.groupby("yr")[f"m|{m}"].apply(lambda v: (v <= 1).mean()); row[f"worstyr|{m}"] = yrs.min()
        cov.append(row)
    cov = pd.DataFrame(cov); cov.to_csv("results/uni/coverage.csv", index=False)
    P("\n== Coverage (deployable, alpha=0.10): all / storm / Kp>=7 / worst-year storm")
    for m in ALL + ["DICP+bal|r500hdk", "KpLookup+bal|rolling", "Lookup+bal|static", "KpLookup+bal|r500hdk", "DecLookup+bal|rolling"]:
        P(f"  {m:27s} " + "  ".join(f"{r.test}:{r[f'cov|{m}']:.3f}/{r[f'storm|{m}']:.3f}/{r[f'kp7|{m}']:.3f}/{r[f'worstyr|{m}']:.3f}"
                                   for _, r in cov.iterrows()))
    # guard cost: total and quiet-window geometric volume, guarded vs unguarded, per test
    P("\n== Storm guard: storm coverage unguarded -> guarded; quiet / storm geometric volume cost (guarded/unguarded)")
    for gm, um in UNG.items():
        parts = []
        for t, x in g.groupby("test"):
            if f"lv|{um}" not in x: continue
            q, s = x[~x.storm], x[x.storm]
            parts.append(f"{t}:{(s[f'm|{um}']<=1).mean():.3f}->{(s[f'm|{gm}']<=1).mean():.3f} q{np.exp((q[f'lv|{gm}']-q[f'lv|{um}']).mean()):.2f} s{np.exp((s[f'lv|{gm}']-s[f'lv|{um}']).mean()):.2f}")
        P(f"  {gm:27s} " + "  ".join(parts))
    st = g[g.storm].copy()
    c = cluster_sums(st, ALL)
    c.to_csv("results/uni/cluster_sums.csv", index=False)
    res = {}
    P("\n== Storm-window efficiency of DI-CP v7 (and simplified variants) vs guarded comparators, deployable boxes")
    P("   ratio < 1 favours the first method; [95% cluster-bootstrap CI]; FA = expected false alerts, GV = geometric volume")
    for o in [O] + SIMPLE:
        for m in GC + ([] if o != O else SIMPLE):
            if o == m: continue
            line = []
            for t in sorted(c.test.unique()) + ["pooled", "pooled 6-8"]:
                cc = c if t == "pooled" else c[c.test.isin(CONF)] if t == "pooled 6-8" else c[c.test == t]
                fa, gv = ratios(cc, o, m)
                b = boot(cc, o, m, B=1000 if t.startswith("t") else 2000)
                lo, hi = np.quantile(b, [0.025, 0.975], axis=0)
                res[(o, m, t)] = dict(fa=fa, fa_lo=lo[0], fa_hi=hi[0], gv=gv, gv_lo=lo[1], gv_hi=hi[1], ncl=len(cc))
                line.append(f"{t}: FA {E(fa)} [{E(lo[0])},{E(hi[0])}] GV {E(gv)} [{E(lo[1])},{E(hi[1])}]")
            P(f"  {o} vs {m}:"); [P("     " + l) for l in line]
    # meta-analysis over missions (FA and GV), DI-CP v7 vs each guarded comparator
    P("\n== Random-effects meta-analysis over missions (log ratios; per-mission SE from 1000 cluster-bootstrap draws)")
    meta = []
    for o in [O, "DecLookup+bal|rolling+sg"]:
        for m in GC:
            rows = []
            for ms, cc in c.groupby("mission"):
                if len(cc) < 2 or cc.n.sum() < 100: continue
                fa, gv = ratios(cc, o, m); b = boot(cc, o, m, B=1000, strat="mission")
                rows.append(dict(o=o, m=m, mission=ms, ncl=len(cc), nst=int(cc.n.sum()), fa=fa, gv=gv,
                                 vfa=np.var(b[:, 0]), vgv=np.var(b[:, 1])))
            r = pd.DataFrame(rows); meta.append(r)
            for k in ("fa", "gv"):
                mu, se, tau2, I2, plo, phi, kk = dl(r[k].to_numpy(), np.maximum(r["v" + k].to_numpy(), 1e-6))
                res[(o, m, "meta_" + k)] = dict(mu=mu, lo=mu - 1.96 * se, hi=mu + 1.96 * se, tau=np.sqrt(tau2), I2=I2, plo=plo, phi=phi, k=kk)
                P(f"  {o} vs {m} [{k.upper()}]: k={kk} missions, summary {E(mu)} [{E(mu-1.96*se)},{E(mu+1.96*se)}], tau={np.sqrt(tau2):.2f}, I2={I2:.2f}, 95% PI [{E(plo)},{E(phi)}]; "
                  f"favours DI-CP in {int((r[k] < 0).sum())}/{kk} missions")
    meta = pd.concat(meta); meta.to_csv("results/uni/per_mission.csv", index=False)
    P("\n== Per-mission DI-CP v7 / Kp-lookup(+guard) expected false alerts and geometric volume")
    for _, r in meta[(meta.o == O) & (meta.m == GC[0])].sort_values("fa").iterrows():
        P(f"  {r.mission:20s} clusters {r.ncl:3d} storm n {r.nst:6d}  FA {np.exp(r.fa):.2f} (se {np.sqrt(r.vfa):.2f})  GV {np.exp(r.gv):.2f} (se {np.sqrt(r.vgv):.2f})")
    json.dump({"|".join(k): v for k, v in res.items()}, open("results/uni/ratios.json", "w"), indent=1, default=float)
    open("results/uni/report.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
