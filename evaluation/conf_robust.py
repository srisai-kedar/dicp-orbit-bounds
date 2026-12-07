"""Robustness of the gold H2 result (added after independent review): per-satellite and per-horizon storm volume ratios,
satellite-resampled bootstrap, arithmetic-mean volume. Writes paper/numbers_robust.tex and paper/tab_conf_sat.tex.
Post-hoc, exploratory: not part of the pre-registered tests."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
O = "DICP+bal|static"; R = ["KpLookup+bal|rolling", "Lookup+bal|static"]; T = ["Kp", "Lk"]
g = pd.read_csv("results/conf_gold/samples_seed0.csv.gz"); st = g[g.kp_win >= 5.0].reset_index(drop=True)


def lv(d, m, level=0.90, arith=False):
    k = np.quantile(d[f"m|{m}"], level); x = d[f"lv|{m}"].to_numpy() + 3 * np.log(k)
    return float(np.log(np.mean(np.exp(x - 20.0))) + 20.0) if arith else float(np.mean(x))


def ratio(d, r, arith=False):
    return float(np.exp(lv(d, O, arith=arith) - lv(d, r, arith=arith)))


mac = []; M = lambda n, v: mac.append(f"\\newcommand{{\\{n}}}{{{v}}}")  # noqa: E731
sats = sorted(st.gold_sat.unique()); rows = []
for s in sats:
    d = st[st.gold_sat == s]
    rows.append((s, len(d), *[ratio(d, r) for r in R]))
tab = pd.DataFrame(rows, columns=["sat", "n", "Kp", "Lk"])
rng = np.random.default_rng(0); by = {s: st[st.gold_sat == s] for s in sats}
for r, t in zip(R, T):
    b = []
    for _ in range(1000):
        d = pd.concat([by[s] for s in rng.choice(sats, len(sats))]); b.append(ratio(d, r))
    lo, hi = np.quantile(b, [.025, .975]); M(f"GSat{t}Lo", f"{lo:.2f}"); M(f"GSat{t}Hi", f"{hi:.2f}")
    M(f"GArith{t}", f"{ratio(st, r, arith=True):.2f}")
    M(f"GNsatBetter{t}", int((tab[t] < 1).sum()))
    for lab, (a, bnd) in {"A": (0, 1), "B": (1, 3), "C": (3, 7.01)}.items():
        d = st[(st.tau >= a) & (st.tau < bnd)]; M(f"GHor{lab}{t}", f"{ratio(d, r):.2f}")
low = [s for s in sats if s.startswith(("Swarm", "GRACE"))]
for r, t in zip(R, T):
    M(f"GLowAlt{t}", f"{ratio(st[st.gold_sat.isin(low)], r):.2f}"); M(f"GHighAlt{t}", f"{ratio(st[~st.gold_sat.isin(low)], r):.2f}")
open("paper/numbers_robust.tex", "w").write("\n".join(mac) + "\n")
body = "\n".join(f"{r.sat} & {r.n:,} & {r.Kp:.2f} & {r.Lk:.2f} \\\\".replace(",", "\\,") for r in tab.itertuples())
open("paper/tab_conf_sat.tex", "w").write("\\begin{table}[t]\\centering\\caption{Post-hoc: storm-window screening volume of DI-CP v2 at a matched 10\\% miss rate, per satellite, (DI-CP/comparator) relative to Kp-lookup-balanced-rolling and Lookup-balanced-static.}\\label{tab:sat}\\small\n"
  "\\begin{tabular}{lrrr}\\toprule Satellite & Storm n & vs Kp-lookup & vs Lookup \\\\\\midrule\n" + body + "\n\\bottomrule\\end{tabular}\\end{table}\n")
print(tab.round(2).to_string()); print("\n".join(mac))

# post-hoc control: lookup stratified by fitted decay-rate tertile (results/conf_gold_post)
from evaluation.conf_stats import boot_ratio  # noqa: E402
from evaluation.cluster_stats import cluster_compare  # noqa: E402
gp = pd.read_csv("results/conf_gold_post/samples_seed0.csv.gz"); sp = gp[gp.kp_win >= 5.0]
mac2 = []
for ctrl, t in [("DecLookup+bal|rolling", "DecRoll"), ("DecLookup+bal|static", "DecStat")]:
    r = boot_ratio(sp, O, ctrl, n_boot=1000); c = cluster_compare(gp, O, ctrl)
    mac2 += [f"\\newcommand{{\\GVol{t}}}{{{r['ratio']:.2f}}}", f"\\newcommand{{\\GVol{t}Lo}}{{{r['lo']:.2f}}}", f"\\newcommand{{\\GVol{t}Hi}}{{{r['hi']:.2f}}}",
             f"\\newcommand{{\\GGain{t}}}{{{c['gain_pct']:.1f}}}", f"\\newcommand{{\\GGain{t}Lo}}{{{c['ci_lo']:.1f}}}", f"\\newcommand{{\\GGain{t}Hi}}{{{c['ci_hi']:.1f}}}"]
open("paper/numbers_robust.tex", "a").write("\n".join(mac2) + "\n"); print("\n".join(mac2))
