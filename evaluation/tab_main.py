"""Main results table (2026-12-23, review findings 4 and 12): tests 1-8 (unified re-analysis), test 9 and test 10,
with the unguarded Kp-lookup, the rolling guard, the fixed inflation (post hoc for tests 1-9, registered in test 10),
the guarded decay lookup and DI-CP v7. Deployable alpha = 0.10 boxes. Storm volume = geometric mean relative to the
guarded Kp-lookup, 95% satellite x year cluster bootstrap (2000 draws, seed 2027; pooled: stratified by test).
python -I evaluation/tab_main.py reg   -> results/main_table.csv, paper/tab_uni.tex (registered maneuver filter)
python -I evaluation/tab_main.py mk    -> results/mk/main_table.csv (maneuver windows kept, post hoc)
"""
import glob, sys
import numpy as np, pandas as pd

MODE = sys.argv[1] if len(sys.argv) > 1 else "reg"
KU, KG, KF = "KpLookup+bal|rolling", "KpLookup+bal|rolling+sg", "KpLookup+bal|rolling+sgF"
DG, DF, OG = "DecLookup+bal|rolling+sg", "DecLookup+bal|rolling+sgF", "DICP+bal|r500hdk+sg"
DU = "DecLookup+bal|rolling"
MS = [KU, KG, KF, DU, DG, DF, OG]
TESTS = ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10"]


def cols(f):
    return pd.read_csv(f, usecols=lambda c: c in ("t_k", "tau", "kp_win", "gold_sat") or
                       ("|" in c and c.split("|", 1)[0] in ("m", "lv") and c.split("|", 1)[1] in MS))


def files(t):
    if MODE == "mk":
        return [(f, None) for f in sorted(glob.glob(f"results/mk/{t}/*/samples_seed0.csv.gz"))]
    if t == "t10":
        return [(f, None) for f in sorted(glob.glob("results/v11_qc/*/samples_seed0.csv.gz"))]
    if t == "t9":
        return [("results/v10_qc/2024/samples_seed0.csv.gz", "results/rev/t9/2024/samples_seed0.csv.gz")]
    return [(f, f.replace("results/uni/", "results/rev/")) for f in sorted(glob.glob(f"results/uni/{t}/*/samples_seed0.csv.gz"))]


def load():
    D = []
    for t in TESTS:
        for f, r in files(t):
            x = cols(f)
            if r is not None:
                y = cols(r); assert len(x) == len(y) and np.allclose(x.t_k, y.t_k) and np.allclose(x.tau, y.tau)
                for c in y.columns:
                    if c not in x.columns: x[c] = y[c].to_numpy()
            if t == "t9":
                n = x.gold_sat.value_counts(); x = x[x.gold_sat.isin(n[n >= 300].index)]     # plan v10 rule
            x["test"] = t; x["yr"] = pd.to_datetime(x.t_k - 2440587.5, unit="D").dt.year
            D.append(x)
    g = pd.concat(D, ignore_index=True)
    g["cl"] = g.test + ":" + g.gold_sat.astype(str) + ":" + g.yr.astype(str)
    return g


def stats(d, B=2000, seed=2027):
    st = d[d.kp_win >= 5]
    r = {"n": len(d), "nstorm": len(st), "ncl": d.cl.nunique()}
    for m in MS:
        if f"m|{m}" in d:
            r[f"storm|{m}"] = (st[f"m|{m}"] <= 1).mean(); r[f"all|{m}"] = (d[f"m|{m}"] <= 1).mean()
            r[f"kp7|{m}"] = (st[f"m|{m}"][st.kp_win >= 7] <= 1).mean()
    c = st.groupby(["test", "cl"]).agg(n=("kp_win", "size"), **{f"L|{m}": (f"lv|{m}", "sum") for m in MS if f"lv|{m}" in st}).reset_index()
    rng = np.random.default_rng(seed); groups = [np.flatnonzero(c.test.to_numpy() == t) for t in c.test.unique()]
    idx = np.array([np.concatenate([gi[rng.integers(0, len(gi), len(gi))] for gi in groups]) for _ in range(B)])
    n = c.n.to_numpy()
    for m in (KF, DG, OG, KU):
        if f"L|{m}" not in c: continue
        dl = (c[f"L|{m}"] - c[f"L|{KG}"]).to_numpy()
        r[f"gv|{m}"] = np.exp(dl.sum() / n.sum())
        bs = np.exp(dl[idx].sum(1) / n[idx].sum(1)); r[f"gv_lo|{m}"], r[f"gv_hi|{m}"] = np.percentile(bs, [2.5, 97.5])
    # total (all-window) volume of the fixed inflation, as in plan v11 H3
    ca = d.groupby(["test", "cl"]).agg(n=("kp_win", "size"), a=(f"lv|{KF}", "sum"), b=(f"lv|{KG}", "sum")).reset_index()
    r["tv|fixed"] = np.exp((ca.a - ca.b).sum() / ca.n.sum())
    return r


g = load()
rows = []
for t in TESTS:
    d = g[g.test == t]
    if len(d): rows.append(dict(scope=t, **stats(d)))
rows.append(dict(scope="pooled1-8", **stats(g[g.test.isin(TESTS[:8])])))
S = pd.DataFrame(rows).set_index("scope")
out = "results/mk/main_table.csv" if MODE == "mk" else "results/main_table.csv"
S.to_csv(out)
pd.set_option("display.width", 250)
print(S[["n", "nstorm", "ncl"] + [f"storm|{m}" for m in (KU, KG, KF, DG, OG)] + [f"gv|{m}" for m in (KF, DG, OG)] + ["tv|fixed"]].round(3).to_string())

if MODE == "reg":
    NAME = {"t1": "1: 2025--26, 12 sats", "t2": "2: 2003--17, 6 sats", "t3": "3: 2006--16, 6 sats", "t4": "4: 2018--23, 10 sats",
            "t5": "5: 2021--25, COSMIC-2", "t6": "6: 2016--25, KOMPSAT-5, PAZ", "t7": "7: 2022--26, 59 Spire",
            "t8": "8: 2011--26, 5 sats", "pooled1-8": "Pooled 1--8 (270 clusters)",
            "t9": "9: 2024, 24 sats$^c$", "t10": "10: 2017--26, 12 sc-years$^d$"}
    ORIG = {"t1": "\\checkmark\\,\\checkmark", "t2": "$\\times$\\,$\\times$", "t3": "\\checkmark\\,\\checkmark$^a$",
            "t4": "\\checkmark\\,$\\times$", "t5": "$\\times$\\,\\checkmark$^b$", "t6": "\\checkmark\\,\\checkmark",
            "t7": "\\checkmark\\,$\\times$", "t8": "\\checkmark\\,\\checkmark", "pooled1-8": "--",
            "t9": "$\\times$\\,$\\times$", "t10": "$\\times$\\,$\\times$"}
    pc = lambda r, m: f"{100 * r[f'storm|{m}']:.1f}" if f"storm|{m}" in r and np.isfinite(r[f"storm|{m}"]) else "--"
    gv = lambda r, m: (f"{r[f'gv|{m}']:.2f} [{r[f'gv_lo|{m}']:.2f}, {r[f'gv_hi|{m}']:.2f}]" if f"gv|{m}" in r and np.isfinite(r[f"gv|{m}"]) else "--")
    CI = pd.read_csv("results/storm_block_ci.csv"); CI = CI[(CI.win == "storm") & (CI.what == f"{KG} - {KU}")].set_index("scope")
    gain = lambda t: f"+{100 * CI.est[t]:.1f} [{100 * CI.lo[t]:.1f}, {100 * CI.hi[t]:.1f}]"   # evaluation/storm_block_ci.py
    L = []
    for t in TESTS[:8] + ["pooled1-8", "t9", "t10"]:
        r = S.loc[t]
        L.append(f"{NAME[t]} & {ORIG[t]} & " + f"{int(r.nstorm):,}".replace(",", "\\,") + " & "
                 + " & ".join([pc(r, KU), pc(r, KG), gain(t)] + [pc(r, m) for m in (KF, DG, OG)]) + " & " + " & ".join(gv(r, m) for m in (KF, DG, OG)) + "\\\\")
        if t in ("t8", "pooled1-8"): L.append("\\midrule")
    tex = r"""\begin{table*}[t]\centering
\caption{Main results: storm-window coverage and volume of deployable $\alpha=0.10$ boxes. Tests 1--8: unified re-analysis (post hoc; one frozen method set and rule). Tests 9--10: pre-registered. Storm: windows with $K_p\ge5$. Volume: storm-window geometric-mean volume relative to the rolling guard on the Kp-lookup, 95\% satellite$\times$year cluster-bootstrap interval. Gain: guard minus no guard in points, 95\% storm-block interval. Verdict: the pre-registered outcome of each test (coverage criterion, volume criterion), as locked at the time.}\label{tab:uni}
\scriptsize\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{@{}llrrrlrrrlll@{}}\toprule
 & & Storm & \multicolumn{6}{c}{Storm coverage (\%)} & \multicolumn{3}{c}{Storm volume / rolling guard}\\\cmidrule(lr){4-9}\cmidrule(l){10-12}
 & & fore- & \multicolumn{4}{c}{Kp-lookup} & Decay & DI-CP & Fixed & Decay & DI-CP\\\cmidrule(lr){4-7}
Test & Verdict & casts & no guard & guard & gain & fixed & guard & guard & inflation & lookup & \\\midrule
""" + "\n".join(L) + r"""
\bottomrule\end{tabular}\\[1pt]
\parbox{\textwidth}{\scriptsize Guard: rolling storm guard (Sec.~\ref{sec:guard}); fixed: one inflation factor from calibration storms, never updated (post hoc in tests 1--9, registered in test 10). $^a$After amendment D1. $^b$After amendment F1. $^c$Primaries: guarded decay lookup and DI-CP. $^d$Primary: fixed inflation vs rolling guard (total volume 0.87$\times$).}
\end{table*}
"""
    open("paper/tab_uni.tex", "w").write(tex)
