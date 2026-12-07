"""Generate every number used in the paper from logged results (no hand-typed metrics).

python evaluation/paper_tables.py --primary results/primary_final --gold results/gold_final \
    --mech results/primary_final/mechanism.csv [--s1 results/S1_reversed] --out paper_assets
Writes paper_assets/numbers.tex (\\newcommand macros) and paper_assets/tab_*.tex.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MAIN = ["DI-CP", "Lookup-Cov", "CGKF", "Group-SCP", "Group-SCP (rolling)", "ACI", "CQR", "ML-Var (GP)"]
ABL = ["DI-CP", "DI-CP (static)", "Abl: ACI (anti-windup)", "Abl: + object scale", "Abl: no drag term",
       "Abl: fixed eps", "Abl: no groups"]
LABEL = {"DI-CP": r"\textbf{DI-CP (ours)}", "Lookup-Cov": "Lookup-Cov", "CGKF": "CGKF-style",
         "Group-SCP": "Group-SCP", "Group-SCP (rolling)": "Group-SCP (roll.)", "ACI": "ACI",
         "CQR": "CQR", "ML-Var (GP)": "ML-Var (GP)", "DI-CP (static)": "static recal.",
         "Abl: ACI (anti-windup)": "ACI recal. (anti-windup)", "Abl: + object scale": "+ object scale",
         "Abl: no drag term": "no drag term", "Abl: fixed eps": r"fixed $\varepsilon$ ($\beta{=}0$)",
         "Abl: no groups": "no Mondrian groups"}
CITE = {"Lookup-Cov": r"~\cite{flohrer2008}", "CGKF": r"~\cite{weisman2026}", "ACI": r"~\cite{gibbs2021}",
        "CQR": r"~\cite{romano2019}", "ML-Var (GP)": r"~\cite{moody2026}"}


def macro(name, val):
    return f"\\newcommand{{\\{name}}}{{{val}}}\n"


def pct(x):
    return f"{100 * x:.1f}"


def per_unit_stats(u, alpha=0.1):
    u = u[u.alpha == alpha]
    g = u.groupby(["method", "u"])[["w", "w_storm", "c", "c_storm"]].mean().reset_index()  # mean over seeds
    return g.groupby("method").agg(w_mean=("w", "mean"), w_med=("w", "median"), ws_mean=("w_storm", "mean"),
                                   ws_med=("w_storm", "median"))


def summary_stats(s, alpha=0.1):
    s = s[s.alpha == alpha]
    f = s.groupby("method").agg(cov=("coverage", "mean"), cov_sd=("coverage", "std"),
                                worst=("worst_group_coverage", "mean"), worst_sd=("worst_group_coverage", "std"),
                                storm=("cov_regime_storm", "mean"), fit_s=("fit_s", "mean"),
                                us=("predict_us_per_sample", "mean"), n=("n", "mean"))
    return f


def sig(path):
    return json.load(open(path))


def fmt_p(p):
    if p < 1e-3:
        return r"$<$0.001"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def main_table(S, U, G, out, caption, label, unit="obj."):
    rows = []
    for m in MAIN:
        if m not in S.index:
            continue
        r, u = S.loc[m], U.loc[m]
        h2 = G["H2_storm"].get(m, {}).get("p_holm")
        rows.append(f"{LABEL[m]}{CITE.get(m, '')} & {pct(r["cov"])} & {pct(r.worst)} & {pct(r.storm)} & "
                    f"{u.ws_med / 1e3:.0f} & {u.ws_mean / 1e3:.0f} & {'--' if h2 is None else fmt_p(h2)} \\\\")
    body = "\n".join(rows)
    tex = rf"""\begin{{table}}[t]
\centering\scriptsize\setlength{{\tabcolsep}}{{3pt}}
\caption{{{caption}}}\label{{{label}}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
 & \multicolumn{{3}}{{c}}{{Coverage (\%)}} & \multicolumn{{2}}{{c}}{{Storm $W_S$ (km)}} & \\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-6}}
Method & joint & worst & storm & med.\ {unit} & mean & $p_\mathrm{{Holm}}$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    Path(out).write_text(tex)


def abl_table(Sp, Up, Sg, Ug, out):
    rows = []
    for m in ABL:
        if m not in Sp.index:
            continue
        a, b = Sp.loc[m], Up.loc[m]
        c, d = Sg.loc[m], Ug.loc[m]
        rows.append(f"{LABEL[m]} & {pct(a["cov"])} & {pct(a.worst)} & {b.ws_med / 1e3:.0f} & "
                    f"{pct(c["cov"])} & {pct(c.worst)} & {d.ws_mean / 1e3:.1f} \\\\")
    tex = r"""\begin{table}[t]
\centering\scriptsize\setlength{\tabcolsep}{3pt}
\caption{Ablations ($\alpha=0.10$). Each row changes one component of DI-CP; all other rows use rolling
recalibration. Silver: median over objects of the storm-window along-track Winkler score; gold: mean over
week$\times$satellite units.}\label{tab:abl}
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{3}{c}{Silver (TLE truth)} & \multicolumn{3}{c}{Gold (precise orbits)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Variant & cov. & worst & $\tilde W_S^{\mathrm{storm}}$ & cov. & worst & $\bar W_S^{\mathrm{storm}}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    Path(out).write_text(tex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--mech", required=True)
    ap.add_argument("--s1", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    P, Gd = Path(a.primary), Path(a.gold)
    Sp, Up = summary_stats(pd.read_csv(P / "summary.csv")), per_unit_stats(pd.read_csv(P / "per_object.csv"))
    Sg, Ug = summary_stats(pd.read_csv(Gd / "summary.csv")), per_unit_stats(pd.read_csv(Gd / "per_object.csv"))
    gp, gg = sig(P / "assets/tables/significance.json"), sig(Gd / "assets/tables/significance.json")
    main_table(Sp, Up, gp, out / "tab_silver.tex",
               r"Silver test set (447 objects, Oct.\,2024--Mar.\,2025, $\alpha=0.10$, 5 seeds). Storm windows: "
               r"max $K_p\ge5$. $W_S$: along-track Winkler score, averaged over seeds per object, then median or "
               r"mean over the \NtestObj{} objects that are test objects in at least one seed. $p_\mathrm{Holm}$: pre-registered two-sided sign-flip test of "
               r"the per-object mean storm $W_S$ difference vs DI-CP, Holm over 7 comparators.",
               "tab:silver")
    main_table(Sg, Ug, gg, out / "tab_gold.tex",
               r"Gold replication against TU Graz reduced-dynamic orbits (6 satellites, test Oct.\,2024--"
               r"Mar.\,2025, $\alpha=0.10$, seeds 0--2). Unit of inference: ISO week $\times$ satellite.",
               "tab:gold", unit="unit")
    abl_table(Sp, Up, Sg, Ug, out / "tab_abl.tex")

    mech = pd.read_csv(a.mech).groupby("score")[["ks", "med_ratio_storm_quiet"]].agg(["mean", "std"])
    s_all = pd.read_csv(P / "summary.csv")
    d = s_all[s_all.method == "DI-CP"]
    M = ""
    M += macro("NobjSilver", "447") + macro("NtestObj", str(int(gp["H2_storm"]["Lookup-Cov"]["n_objects"])))
    M += macro("DICPcov", pct(Sp.loc["DI-CP", "cov"])) + macro("DICPcovSd", pct(Sp.loc["DI-CP", "cov_sd"]))
    M += macro("DICPworst", pct(Sp.loc["DI-CP", "worst"]))
    M += macro("DICPcovMin", pct(d[d.alpha == 0.1].coverage.min())) + macro("DICPcovMax", pct(d[d.alpha == 0.1].coverage.max()))
    M += macro("DICPworstMin", pct(d[d.alpha == 0.1].worst_group_coverage.min()))
    for al, nm in [(0.05, "Five"), (0.01, "One")]:
        M += macro(f"DICPcov{nm}", pct(d[d.alpha == al].coverage.mean()))
    M += macro("DICPstormcov", pct(Sp.loc["DI-CP", "storm"]))
    for m, nm in [("Lookup-Cov", "Lookup"), ("CGKF", "CGKF"), ("Group-SCP", "GSCP"), ("ACI", "ACI"),
                  ("CQR", "CQR"), ("ML-Var (GP)", "GP")]:
        r = gp["H2_storm"][m]
        M += macro(f"HtwoGain{nm}", f"{r['mean_winkler_gain_pct']:.1f}") + macro(f"HtwoP{nm}", fmt_p(r["p_holm"]))
        M += macro(f"HtwoWil{nm}", fmt_p(r["p_wilcoxon"])) + macro(f"HtwoMedGain{nm}", f"{r['median_obj_gain_km']:.0f}")
        r3 = gp["H3_all"][m]
        M += macro(f"HthreeGain{nm}", f"{r3['mean_winkler_gain_pct']:.1f}")
        M += macro(f"HthreeLoss{nm}", f"{-r3['mean_winkler_gain_pct']:.1f}") + macro(f"HthreeP{nm}", fmt_p(r3["p_holm"]))
        g = gg["H2_storm"][m]
        M += macro(f"GoldGain{nm}", f"{g['mean_winkler_gain_pct']:.1f}") + macro(f"GoldP{nm}", fmt_p(g["p_holm"]))
        g3 = gg["H3_all"][m]
        M += macro(f"GoldAllGain{nm}", f"{g3['mean_winkler_gain_pct']:.1f}")
    M += macro("StormMedDICP", f"{Up.loc['DI-CP', 'ws_med'] / 1e3:.0f}")
    M += macro("StormMedLookup", f"{Up.loc['Lookup-Cov', 'ws_med'] / 1e3:.0f}")
    M += macro("StormMedRed", f"{100 * (1 - Up.loc['DI-CP', 'ws_med'] / Up.loc['Lookup-Cov', 'ws_med']):.0f}")
    M += macro("GoldUnitsStorm", str(gg["H2_storm"]["Lookup-Cov"]["n_objects"]))
    M += macro("GoldCov", pct(Sg.loc["DI-CP", "cov"])) + macro("GoldWorst", pct(Sg.loc["DI-CP", "worst"]))
    M += macro("GoldStormCov", pct(Sg.loc["DI-CP", "storm"]))
    M += macro("GoldStormCovGP", pct(Sg.loc["ML-Var (GP)", "storm"])) + macro("GoldStormCovCQR", pct(Sg.loc["CQR", "storm"]))
    M += macro("GoldWDICP", f"{Ug.loc['DI-CP', 'ws_mean'] / 1e3:.1f}")
    M += macro("GoldWnoDrag", f"{Ug.loc['Abl: no drag term', 'ws_mean'] / 1e3:.1f}")
    M += macro("GoldWorstNoDrag", pct(Sg.loc["Abl: no drag term", "worst"]))
    M += macro("KSdicp", f"{mech.loc['DI-CP normalised', ('ks', 'mean')]:.3f}")
    M += macro("KSdicpSd", f"{mech.loc['DI-CP normalised', ('ks', 'std')]:.3f}")
    M += macro("KSraw", f"{mech.loc['standardised raw', ('ks', 'mean')]:.3f}")
    M += macro("KSrawSd", f"{mech.loc['standardised raw', ('ks', 'std')]:.3f}")
    M += macro("RatioDicp", f"{mech.loc['DI-CP normalised', ('med_ratio_storm_quiet', 'mean')]:.2f}")
    M += macro("RatioRaw", f"{mech.loc['standardised raw', ('med_ratio_storm_quiet', 'mean')]:.2f}")
    M += macro("ACIstormCov", pct(Sp.loc["ACI", "storm"]))
    M += macro("DICPfit", f"{Sp.loc['DI-CP', 'fit_s']:.1f}") + macro("DICPus", f"{Sp.loc['DI-CP', 'us']:.0f}")
    M += macro("GPfit", f"{Sp.loc['ML-Var (GP)', 'fit_s']:.0f}") + macro("CQRfit", f"{Sp.loc['CQR', 'fit_s']:.0f}")
    M += macro("NtestSamples", f"{int(Sp.loc['DI-CP', 'n']):,}".replace(",", r"\,"))
    valid = ["Lookup-Cov", "CGKF", "Group-SCP", "Group-SCP (rolling)", "ACI"]
    gg2 = [gg["H2_storm"][m]["mean_winkler_gain_pct"] for m in valid]
    gg3 = [gg["H3_all"][m]["mean_winkler_gain_pct"] for m in valid]
    M += macro("GoldGainMin", f"{min(gg2):.1f}") + macro("GoldGainMax", f"{max(gg2):.1f}")
    M += macro("GoldPMax", fmt_p(max(gg["H2_storm"][m]["p_holm"] for m in valid)))
    M += macro("GoldAllGainMin", f"{min(gg3):.1f}") + macro("GoldAllGainMax", f"{max(gg3):.1f}")
    und = [100 * (0.9 - Sp.loc[m, "cov"]) for m in ["CQR", "ML-Var (GP)", "ACI"]]
    M += macro("UnderMin", f"{min(und):.0f}") + macro("UnderMax", f"{max(und):.0f}")
    sund = [100 * (0.9 - Sp.loc[m, "storm"]) for m in ["CQR", "ML-Var (GP)"]]
    M += macro("StormUnderMin", f"{min(sund):.0f}") + macro("StormUnderMax", f"{max(sund):.0f}")
    M += macro("ACIstormLoss", f"{100 * (0.9 - Sp.loc['ACI', 'storm']):.0f}")
    M += macro("ACIrecalLoss", f"{100 * (Sp.loc['DI-CP', 'cov'] - Sp.loc['Abl: ACI (anti-windup)', 'cov']):.0f}")
    M += macro("GoldWorstNoGroups", pct(Sg.loc["Abl: no groups", "worst"]))
    M += macro("HtwoPMinValid", fmt_p(min(gp["H2_storm"][m]["p_holm"] for m in ["Lookup-Cov", "CGKF", "Group-SCP", "Group-SCP (rolling)"])))
    ps = pd.read_csv(P / "per_sample_seed0.csv.gz")
    M += macro("StormShare", f"{100 * (ps.kp_win >= 5).mean():.0f}")
    ps["hb"] = pd.cut(ps.tau, [0.05, 0.25, 0.5, 1, 2, 3, 5, 7.01])
    vv = ["Lookup-Cov", "CGKF", "Group-SCP", "Group-SCP (rolling)"]
    wm = ps.groupby("hb", observed=True)[[f"wS|{m}" for m in ["DI-CP"] + vv]].median()
    ratio = wm[[f"wS|{m}" for m in vv]].min(axis=1) / wm["wS|DI-CP"]
    M += macro("WidthRatioMin", f"{ratio.min():.1f}") + macro("WidthRatioMax", f"{ratio.max():.1f}")
    if a.s1:
        S1 = Path(a.s1)
        Ss, Us = summary_stats(pd.read_csv(S1 / "summary.csv")), per_unit_stats(pd.read_csv(S1 / "per_object.csv"))
        gs = sig(S1 / "assets/tables/significance.json")
        main_table(Ss, Us, gs, out / "tab_s1.tex",
                   r"Reversed-time sensitivity S1 (calibrate Oct.\,2024--Mar.\,2025, test May--Sep.\,2024, which "
                   r"contains the 10--11 May 2024 G5 storm; non-causal, $\alpha=0.10$).", "tab:s1")
        M += macro("SoneCov", pct(Ss.loc["DI-CP", "cov"])) + macro("SoneWorst", pct(Ss.loc["DI-CP", "worst"]))
        M += macro("SoneStormCov", pct(Ss.loc["DI-CP", "storm"]))
        for m, nm in [("Lookup-Cov", "Lookup"), ("CGKF", "CGKF"), ("Group-SCP", "GSCP"), ("ACI", "ACI")]:
            r = gs["H2_storm"][m]
            M += macro(f"SoneGain{nm}", f"{r['mean_winkler_gain_pct']:.1f}") + macro(f"SoneP{nm}", fmt_p(r["p_holm"]))
        dd = pd.read_csv(S1 / "summary.csv"); dd = dd[(dd.method == "DI-CP") & (dd.alpha == 0.1)]
        M += macro("SoneCovMin", pct(dd.coverage.min())) + macro("SoneCovMax", pct(dd.coverage.max()))
        M += macro("SoneNvalid", str(int(((dd.coverage >= 0.88) & (dd.worst_group_coverage >= 0.80)).sum())))
        v1 = ["Lookup-Cov", "CGKF", "Group-SCP", "Group-SCP (rolling)", "ACI"]
        g1 = [gs["H2_storm"][m]["mean_winkler_gain_pct"] for m in v1]
        M += macro("SoneGainMin", f"{min(g1):.1f}") + macro("SoneGainMax", f"{max(g1):.1f}")
        M += macro("SonePMax", fmt_p(max(gs["H2_storm"][m]["p_holm"] for m in v1)))
        M += macro("SoneStormCovLookup", pct(Ss.loc["Lookup-Cov", "storm"]))
        M += macro("SoneStormMedDICP", f"{Us.loc['DI-CP', 'ws_med'] / 1e3:.0f}")
        M += macro("SoneStormMedLookup", f"{Us.loc['Lookup-Cov', 'ws_med'] / 1e3:.0f}")
    (out / "numbers.tex").write_text("% AUTO-GENERATED by evaluation/paper_tables.py - do not edit\n" + M)
    print((out / "numbers.tex").read_text()[:3000])


if __name__ == "__main__":
    main()
