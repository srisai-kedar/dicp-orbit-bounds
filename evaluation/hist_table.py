"""paper/tab_hist.tex from results/hist (plan v3 replication)."""
import glob, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.screening import matched_logvol
O = "DICP+bal|static"
GRP = {"CHAMP": "CHAMP", "GRACE-1": "GRACE", "GRACE-2": "GRACE", "TerraSAR-X": "TSX", "TanDEM-X": "TSX", "MetOp-B": "METOPB"}
D, S = [], []
for d in sorted(glob.glob("results/hist/20*/")):
    x = pd.read_csv(d + "samples_seed0.csv.gz"); x["year"] = int(d.rstrip("/")[-4:]); D.append(x)
    s = pd.read_csv(d + "summary.csv"); S.append(s)
g = pd.concat(D, ignore_index=True); S = pd.concat(S); g["cl"] = g.gold_sat.map(GRP) + g.year.astype(str)
st = g[g.kp_win >= 5].reset_index(drop=True); units = sorted(st.cl.unique()); by = {u: st[st.cl == u] for u in units}
k = lambda x, m: matched_logvol(x[f"m|{m}"].to_numpy(), x[f"lv|{m}"].to_numpy(), .9)  # noqa: E731
NAMES = {"DICP+bal|static": r"\textbf{DI-CP v2 (frozen)}", "DICP+bal|rolling": "DI-CP v2, rolling", "DICP-nodrag+bal|static": "DI-CP without drag term",
         "DICP-nokp+bal|static": "DI-CP without $K_p$ term", "KpLookup+bal|rolling": "Kp-lookup, bal., rolling", "Lookup+bal|static": "Lookup, bal., static",
         "KpLookup+bal|agaci": "Kp-lookup + AgACI", "DecLookup+bal|rolling": "Decay-rate lookup, rolling", "MLVar|static": "Learned variance (GBT)",
         "CQR|static": "CQR (GBT)", "Mahal|static": "Conformal Mahalanobis"}
rng = np.random.default_rng(11); rows = []
for m, nm in NAMES.items():
    cov = (g[f"m|{m}"] <= 1).mean(); sc = (st[f"m|{m}"] <= 1).mean(); w = S[(S.method == m) & (S.alpha == .1)].worst.min()
    if m == O:
        v = "1"
    else:
        b = [np.exp(k(x, m) - k(x, O)) for x in (pd.concat([by[u] for u in rng.choice(units, len(units))]) for _ in range(400))]
        v = f"{np.exp(k(st, m) - k(st, O)):.2f} [{np.quantile(b,.025):.2f},{np.quantile(b,.975):.2f}]"
    rows.append(f"{nm} & {100*cov:.1f} & {100*sc:.1f} & {100*w:.1f} & {v} \\\\")
open("paper/tab_hist.tex", "w").write("\\begin{table}[t]\\centering\\caption{Out-of-time replication (plan v3): six satellites, 2003--2017, test June--December of each year, gold truth, $\\alpha=0.10$. "
  "Worst: lowest plan-defined group over years. Vol.: storm screening volume at matched 10\\% miss relative to DI-CP ($>1$: needs more), 95\\% bootstrap over trajectory-group$\\times$year clusters.}\\label{tab:hist}\\footnotesize\n"
  "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lrrrr}\\toprule Method & Cov. & Storm cov. & Worst & Vol. [cluster 95\\%] \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\\end{table}\n")
print("\n".join(rows))
