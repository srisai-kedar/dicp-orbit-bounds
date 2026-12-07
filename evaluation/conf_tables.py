"""Write paper/numbers_conf.tex, paper/tab_conf_gold.tex, paper/tab_conf_silver.tex from the confirmatory results.
python -I evaluation/conf_tables.py"""
import glob, json, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.cluster_stats import cluster_compare
from evaluation.conf_stats import boot_ratio, holm

OURS = "DICP+bal|static"; PRIM = ["KpLookup+bal|rolling", "Lookup+bal|static"]
NAMES = {"DICP+bal|static": r"\textbf{DI-CP v2 (primary)}", "DICP+bal|rolling": "DI-CP v2, rolling", "DICP|static": "DI-CP, no axis balancing",
         "DICP|rolling": "DI-CP, no balancing, rolling", "DICP-nodrag+bal|static": "DI-CP without drag term", "DICP-nokp+bal|static": "DI-CP without $K_p$ term",
         "KpLookup+bal|rolling": "Kp-lookup, balanced, rolling", "Lookup+bal|static": "Lookup, balanced, static", "KpLookup|rolling": "Kp-lookup, rolling",
         "Lookup|static": "Lookup (Flohrer-style), static", "KpLookup+bal|nexcp": "Kp-lookup + NexCP", "KpLookup+bal|agaci": "Kp-lookup + AgACI",
         "KpLookup+bal|pid_lr001": "Kp-lookup + conformal PID", "KpLookup+bal|aci_g0005": "Kp-lookup + ACI"}
ORDER = list(NAMES)
mac = []


def mac_val(n):
    return [l for l in mac if f'\\{n}}}' in l][0].split('{')[-1].rstrip('}')



def M(name, val):
    mac.append(f"\\newcommand{{\\{name}}}{{{val}}}")


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def table(summ, samp, path, cap, label, seeds_sd=None):
    s = summ[summ.alpha == 0.10].groupby("method").mean(numeric_only=True)
    st = samp[samp.kp_win >= 5.0]
    rows = []
    for m in ORDER:
        if m not in s.index or f"m|{m}" not in samp:
            continue
        v = "1" if m == OURS else None
        if m != OURS:
            r = boot_ratio(st, OURS, m, n_boot=500); v = f"{1 / r['ratio']:.2f}"
        rows.append(f"{NAMES[m]} & {pct(s.loc[m,'coverage'])} & {pct(s.loc[m,'worst'])} & {pct(s.loc[m,'storm_cov'], 2)} & "
                    f"{s.loc[m,'W_S_storm']/1e3:.1f} & {v} \\\\")
        if m == "DICP-nokp+bal|static":
            rows.append("\\midrule")
    open(path, "w").write("\\begin{table}[t]\\centering\\caption{" + cap + "}\\label{" + label + "}\\small\n"
                          "\\begin{tabular}{lrrrrr}\\toprule Method & Cov. & Worst & Storm cov. & $W_S$ storm (km) & Vol. rel. \\\\\\midrule\n"
                          + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


g_s = pd.read_csv("results/conf_gold/summary.csv"); g = pd.read_csv("results/conf_gold/samples_seed0.csv.gz")
gm = g_s[g_s.alpha == 0.10].set_index("method"); st = g[g.kp_win >= 5.0]
M("GCov", pct(gm.loc[OURS, "coverage"])); M("GWorst", pct(gm.loc[OURS, "worst"])); M("GStormCov", pct(gm.loc[OURS, "storm_cov"], 2))
M("GQuietCov", pct(gm.loc[OURS, "quiet_cov"]))
for a, tag in [(0.05, "Five"), (0.01, "One")]:
    x = g_s[(g_s.alpha == a) & (g_s.method == OURS)].iloc[0]; M(f"GCov{tag}", pct(x.coverage)); M(f"GStorm{tag}", pct(x.storm_cov))
M("GStormN", f"{len(st):,}".replace(",", "\\,")); M("GNsat", int(g.gold_sat.nunique())); M("GNtest", f"{len(g):,}".replace(",", "\\,"))
rows = [boot_ratio(st, OURS, r) for r in PRIM]; adj = holm([r["p_one_sided"] for r in rows])
for r, a, t in zip(rows, adj, ["Kp", "Lk"]):
    M(f"GVol{t}", f"{r['ratio']:.2f}"); M(f"GVol{t}Lo", f"{r['lo']:.2f}"); M(f"GVol{t}Hi", f"{r['hi']:.2f}"); M(f"GVol{t}P", f"{a:.3f}")
    M(f"GVol{t}Red", f"{100 * (1 - r['ratio']):.0f}")
M("GWeeks", rows[0]["weeks"])
valid = [m for m in gm.index if gm.loc[m, "coverage"] >= .88 and gm.loc[m, "worst"] >= .80 and m != OURS and f"wS|{m}" in g]
res = {m: cluster_compare(g, OURS, m) for m in valid}; ad = dict(zip(valid, holm([res[m]["p_signflip"] for m in valid])))
for m, t in zip(PRIM, ["Kp", "Lk"]):
    r = res[m]; M(f"GGain{t}", f"{r['gain_pct']:.1f}"); M(f"GGain{t}Lo", f"{r['ci_lo']:.1f}"); M(f"GGain{t}Hi", f"{r['ci_hi']:.1f}"); M(f"GWin{t}P", f"{ad[m]:.4f}")
oth = [m for m in valid if "DICP" not in m and m not in PRIM]
M("GGainPanelMin", f"{min(res[m]['gain_pct'] for m in oth):.0f}"); M("GGainPanelMax", f"{max(res[m]['gain_pct'] for m in oth):.0f}")
M("GWinPanelP", f"{max(ad[m] for m in oth):.4f}")
bo = [m for m in valid if "DICP" not in m]; ad8 = dict(zip(bo, holm([res[m]["p_signflip"] for m in bo])))
M("GWinKpPb", f"{ad8[PRIM[0]]:.4f}"); M("GWinLkPb", f"{ad8[PRIM[1]]:.4f}"); M("GWinPanelPb", f"{max(ad8[m] for m in oth):.4f}"); M("GNfamily", len(valid)); M("GNfamilyB", len(bo))
for m, t in [("DICP+bal|rolling", "Roll"), ("DICP|static", "NoBal"), ("DICP-nodrag+bal|static", "NoDrag"), ("DICP-nokp+bal|static", "NoKp")]:
    r = boot_ratio(st, OURS, m, n_boot=500); M(f"GVolVs{t}", f"{r['ratio']:.2f}"); M(f"GVolVs{t}Lo", f"{r['lo']:.2f}"); M(f"GVolVs{t}Hi", f"{r['hi']:.2f}")
    M(f"GGain{t}", f"{res[m]['gain_pct']:.1f}"); M(f"GWorst{t}", pct(gm.loc[m, 'worst']))
M("GNoDragUp", f"{100 * (1 / float(mac_val('GVolVsNoDrag')) - 1):.0f}"); M("GRollFrac", f"{100 / float(mac_val('GVolVsRoll')):.0f}")
M("GNoBalFrac", f"{100 * float(mac_val('GVolVsNoBal')):.0f}")
M("Nreentered", json.load(open("confirmatory/manifest.json"))["chosen_reentered_in_window"])
M("GWS", f"{gm.loc[OURS,'W_S_storm']/1e3:.1f}"); M("GWSkp", f"{gm.loc['KpLookup+bal|rolling','W_S_storm']/1e3:.1f}"); M("GWSlk", f"{gm.loc['Lookup+bal|static','W_S_storm']/1e3:.1f}")
table(g_s, g, "paper/tab_conf_gold.tex", "Confirmatory test on precise orbits (gold truth, 12 satellites, prediction epochs 15 Apr 2025 onward), "
      "$\\alpha=0.10$. Vol.\\ rel.: storm-window 3-D screening volume at a matched 10\\% miss rate relative to DI-CP v2 (values above 1 mean "
      "the method needs a larger keep-out volume).", "tab:cgold")
sf = sorted(glob.glob("results/conf_silver_s*/summary.csv"))
if sf:
    ss = pd.concat([pd.read_csv(f) for f in sf]); sa = sorted(glob.glob("results/conf_silver_s*/samples_seed*.csv.gz"))[0]
    sam = pd.read_csv(sa); table(ss, sam, "paper/tab_conf_silver.tex", f"Confirmatory test with TLE-derived (silver) truth, mean over {ss.seed.nunique()} seeds, "
                                 "$\\alpha=0.10$; volume ratios from seed " + sa.split("seed")[1][0] + ".", "tab:csilver")
    s = ss[ss.alpha == 0.10]; v = s[s.method == OURS]
    M("SCov", pct(v.coverage.mean())); M("SCovMin", pct(v.coverage.min())); M("SCovMax", pct(v.coverage.max())); M("SWorstMin", pct(v.worst.min()))
    M("SStorm", pct(v.storm_cov.mean())); M("SSeeds", ss.seed.nunique()); M("SNtest", f"{int(v.n.mean()):,}".replace(",", "\\,"))
open("paper/numbers_conf.tex", "w").write("\n".join(mac) + "\n"); print(len(mac), "macros")
