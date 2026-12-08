"""Post-hoc extension table (learned / ellipsoid comparators, satellite bootstrap, LOSO, silver seed 0) -> paper/tab_post.tex,
paper/numbers_post.tex. Exploratory; the confirmatory test set is being reused."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.screening import matched_logvol
O = "DICP+bal|static"
g = pd.read_csv("results/x_conf_gold/samples_seed0.csv.gz"); gs = pd.read_csv("results/x_conf_gold/summary.csv").set_index("method")
sv = pd.read_csv("results/x_conf_silver_s0/samples_seed0.csv.gz"); ss = pd.read_csv("results/x_conf_silver_s0/summary.csv").set_index("method")
lo = pd.read_csv("results/x_loso/loso_table.csv")
st, sst = g[g.kp_win >= 5].reset_index(drop=True), sv[sv.kp_win >= 5].reset_index(drop=True)
k = lambda x, m: matched_logvol(x[f"m|{m}"].to_numpy(), x[f"lv|{m}"].to_numpy(), .9)  # noqa: E731
sats = sorted(st.gold_sat.unique()); by = {s: st[st.gold_sat == s] for s in sats}; rng = np.random.default_rng(3)
NAMES = {"DICP+bal|static": "DI-CP v2 (box)", "DICP-ellip|static": "DI-CP ellipsoid$^\\dagger$", "KpLookup+bal|rolling": "Kp-lookup, bal., rolling",
         "Lookup+bal|static": "Lookup, bal., static", "Mahal|static": "Conformal Mahalanobis", "MLVar|static": "Learned variance (GBT)",
         "CQR|static": "CQR (GBT quantile)", "MLVar+phys|static": "Learned var.\\ + physics feat."}
rows, mac = [], []
for m, nm in NAMES.items():
    v = np.exp(k(st, m) - k(st, O))
    b = [np.exp(k(x, m) - k(x, O)) for x in (pd.concat([by[s] for s in rng.choice(sats, 12)]) for _ in range(400))]
    lo_, hi_ = np.quantile(b, [.025, .975])
    lc = lo[f"cov|{m}"].min() if f"cov|{m}" in lo else np.nan
    sil = f"{np.exp(k(sst, m) - k(sst, O)):.2f}" if f"m|{m}" in sv else "--"
    scov = f"{100*ss.loc[m, 'coverage']:.1f}" if m in ss.index else "--"
    rows.append(f"{nm} & {100*gs.loc[m,'coverage']:.1f} & {100*gs.loc[m,'storm_cov']:.1f} & {gs.loc[m,'W_S_storm']/1e3:.1f} & {v:.2f} [{lo_:.2f},{hi_:.2f}] & "
                f"{'--' if np.isnan(lc) else f'{100*lc:.1f}'} & {scov} & {sil} \\\\")
    tag = {"DICP-ellip|static": "Ell", "MLVar|static": "ML", "CQR|static": "CQR", "Mahal|static": "Mah", "KpLookup+bal|rolling": "Kp"}.get(m)
    if tag:
        mac += [f"\\newcommand{{\\P{tag}Vol}}{{{v:.2f}}}", f"\\newcommand{{\\P{tag}Lo}}{{{lo_:.2f}}}", f"\\newcommand{{\\P{tag}Hi}}{{{hi_:.2f}}}", f"\\newcommand{{\\P{tag}Sil}}{{{sil}}}"]
e = np.exp(k(st, "DICP-ellip|static") - k(st, "KpLookup+bal|rolling")); mac.append(f"\\newcommand{{\\PEllKp}}{{{e:.2f}}}")
pe = [np.exp(k(by[s], "DICP-ellip|static") - k(by[s], "KpLookup+bal|rolling")) for s in sats]
mac += [f"\\newcommand{{\\PEllKpSatMax}}{{{max(pe):.2f}}}", f"\\newcommand{{\\PEllKpSatMin}}{{{min(pe):.2f}}}"]
mac += [f"\\newcommand{{\\LOSOcov}}{{{100*lo['cov|DICP+bal|static'].mean():.1f}}}", f"\\newcommand{{\\LOSOmin}}{{{100*lo['cov|DICP+bal|static'].min():.1f}}}",
        f"\\newcommand{{\\LOSOstormMin}}{{{100*lo['storm|DICP+bal|static'].min():.1f}}}", f"\\newcommand{{\\LOSOkpMin}}{{{100*lo['cov|KpLookup+bal|rolling'].min():.1f}}}",
        f"\\newcommand{{\\SilMLcov}}{{{100*ss.loc['MLVar|static','coverage']:.1f}}}", f"\\newcommand{{\\SilCQRcov}}{{{100*ss.loc['CQR|static','coverage']:.1f}}}"]
open("paper/numbers_post.tex", "w").write("\n".join(mac) + "\n")
open("paper/tab_post.tex", "w").write(
    "\\begin{table*}[t]\\centering\\caption{Post-hoc extended comparison (not pre-registered; confirmatory data reused). Gold truth, $\\alpha=0.10$. "
    "Vol.: storm screening volume at matched 10\\% miss relative to DI-CP v2 box ($>1$: needs more), with 95\\% satellite-resampled interval. "
    "LOSO: lowest coverage on a satellite whose data were excluded from fitting and calibration. Silver: seed 0. "
    "$^\\dagger$Chosen on development data before this run.}\\label{tab:post}\\footnotesize\n"
    "\\begin{tabular}{lrrrrrrr}\\toprule & \\multicolumn{5}{c}{Gold (12 satellites)} & \\multicolumn{2}{c}{Silver (580 objects)}\\\\\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}"
    "Method & Cov. & Storm cov. & $W_S$ storm (km) & Vol. [sat. 95\\%] & LOSO min cov. & Cov. & Vol.\\\\\\midrule\n" + "\n".join(rows) +
    "\n\\bottomrule\\end{tabular}\\end{table*}\n")
print("\n".join(rows)); print("\n".join(mac))
