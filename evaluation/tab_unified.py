"""Table II (2026-12-22) from results/uni/{coverage.csv,ratios.json}: unified re-analysis, deployable boxes."""
import json, numpy as np, pandas as pd
cov = pd.read_csv("results/uni/coverage.csv").set_index("test"); R = json.load(open("results/uni/ratios.json"))
O, P1, C = "DICP+bal|r500hdk+sg", "DecLookup+bal|rolling+sg", "KpLookup+bal|rolling+sg"
NAME = {"t1": "1: 2025--26, 12 sats", "t2": "2: 2003--17, 6 sats", "t3": "3: 2006--16, 6 sats", "t4": "4: 2018--23, 10 sats",
        "t5": "5: 2021--25, COSMIC-2", "t6": "6: 2016--25, KOMPSAT-5, PAZ", "t7": "7: 2022--26, 59 Spire",
        "t8": "8: 2011--26, 5 sats", "pooled": "Pooled, 270 clusters"}
ORIG = {"t1": "H1 \\checkmark\\ H2 \\checkmark", "t2": "H1 $\\times$ H2 $\\times$", "t3": "H1 \\checkmark\\ H2 \\checkmark$^a$",
        "t4": "H1 \\checkmark\\ H2 $\\times$", "t5": "H1 $\\times$ H2 \\checkmark$^b$", "t6": "H1 \\checkmark\\ H2 \\checkmark",
        "t7": "H1 \\checkmark\\ H2 $\\times$", "t8": "H1 \\checkmark\\ H2 \\checkmark", "pooled": "--"}
f = lambda d, k: f"{np.exp(d[k]):.2f} [{np.exp(d[k+'_lo']):.2f}, {np.exp(d[k+'_hi']):.2f}]"
rows = []
for t in ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "pooled"]:
    c = cov.loc["all" if t == "pooled" else t]
    rows.append(f"{NAME[t]} & {ORIG[t]} & " + f"{int(c.nstorm):,}".replace(",", "\\,") + f" & {100*c[f'storm|{C}']:.1f} & {100*c[f'storm|{P1}']:.1f} & {100*c[f'storm|{O}']:.1f} & "
                f"{f(R[f'{P1}|{C}|{t}'], 'gv')} & {f(R[f'{O}|{C}|{t}'], 'gv')}\\\\")
    if t == "t8": rows.append("\\midrule")
tex = r"""\begin{table*}[t]\centering
\caption{Unified re-analysis of tests 1--8 (post hoc; one frozen method set and one evaluation rule; deployable $\alpha=0.10$ boxes, no test-set rescaling). Storm: windows with $K_p\ge5$. Volume: storm-window geometric-mean box volume relative to the guarded Kp-lookup, with 95\% satellite$\times$year cluster-bootstrap interval ($<1$ favours the method). Original verdict: the pre-registered outcome of each test as locked at the time (different method versions and rules; Table~\ref{tab:chron}).}\label{tab:uni}
\scriptsize\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}llrrrrll@{}}\toprule
 & Original & Storm & \multicolumn{3}{c}{Storm coverage (\%)} & \multicolumn{2}{c}{Storm volume / guarded Kp-lookup}\\\cmidrule(lr){4-6}\cmidrule(l){7-8}
Test & verdict & forecasts & Kp-lookup & Decay lookup & DI-CP & Decay lookup & DI-CP v7\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\\[1pt]
\parbox{\textwidth}{\scriptsize $^a$After amendment D1. $^b$After amendment F1. All three methods carry the storm guard (Sec.~\ref{sec:guard}).}
\end{table*}
"""
open("paper/tab_uni.tex", "w").write(tex); print(tex)
