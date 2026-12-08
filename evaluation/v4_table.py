"""paper/tab_v4.tex: plan v4 results with D1 QC (primary report) and without (pre-specified run)."""
import pandas as pd
q = pd.read_csv("results/v4_qc/h2_ratios.csv").set_index("method"); n = pd.read_csv("results/v4/h2_ratios.csv").set_index("method")
import glob
def summ(root):
    S = pd.concat([pd.read_csv(d + "summary.csv") for d in sorted(glob.glob(root + "/20*/"))]); S = S[S.alpha == .1]
    return S.groupby("method").apply(lambda x: pd.Series({"vy": int((x.worst >= .8).sum())}))
VQ, VN = summ("results/v4_qc"), summ("results/v4")
rep = open("results/v4_qc/report.txt").read()
def covs(m):
    l = [x for x in rep.splitlines() if x.startswith(m + " ") and "cov=" in x][0]
    return float(l.split("cov=")[1].split()[0]), float(l.split("storm=")[1].split()[0])
NAMES = {"DICP+bal|r500": r"\textbf{DI-CP v4 (frozen)}", "KpLookup+bal|rolling": "Kp-lookup, rolling", "Lookup+bal|static": "Lookup, static",
         "KpLookup+bal|r500": "Kp-lookup, same calib.", "DICP+bal|static": "DI-CP v2 (static)", "DICP-nodrag+bal|static": "DI-CP v2 w/o drag",
         "DecLookup+bal|rolling": "Decay-rate lookup", "KpLookup+bal|agaci": "Kp-lookup + AgACI", "MLVar|static": "Learned variance", "CQR|static": "CQR"}
rows = []
for m, nm in NAMES.items():
    c, s = covs(m)
    f = lambda T, mm: "1" if mm == "DICP+bal|r500" else f"{T.loc[mm,'ratio']:.2f} [{T.loc[mm,'lo']:.2f},{T.loc[mm,'hi']:.2f}]"  # noqa: E731
    rows.append(f"{nm} & {100*c:.1f} & {100*s:.1f} & {VQ.loc[m,'vy']}/8 & {f(q, m)} & {f(n, m)} \\\\")
open("paper/tab_v4.tex", "w").write("\\begin{table}[t]\\centering\\caption{Third locked test (plan v4): six satellites, eight untouched years (2006--16), gold truth, $\\alpha=0.10$, after reference-orbit QC (D1). "
 "Valid yrs: years with worst group $\\ge$80\\%. Vol.: storm screening volume at matched 10\\% miss, DI-CP v4 / method ($<1$: DI-CP needs less), 95\\% cluster bootstrap; last column: pre-specified run without QC.}\\label{tab:v4}\\footnotesize\n"
 "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lrrrrr}\\toprule Method & Cov. & Storm & Valid yrs & Vol. (QC) & Vol. (no QC) \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\\end{table}\n")
print("\n".join(rows))
