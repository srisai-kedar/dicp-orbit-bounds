"""Turn logged results into LaTeX tables, significance tests and 300-dpi figures. Nothing is typed in by hand.

Usage: python evaluation/aggregate.py --run results/<run> --out paper_assets [--tag SYNTHETIC]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.metrics import holm, sign_flip_test, wilcoxon_p  # noqa: E402

MAIN = ["DI-CP", "Lookup-Cov", "ML-Var (GP)", "CGKF", "CQR", "SCP", "Group-SCP", "Group-SCP (rolling)", "ACI"]
ABL = ["DI-CP", "DI-CP (static)", "Abl: ACI (anti-windup)", "Abl: + object scale", "Abl: no drag term",
       "Abl: fixed eps", "Abl: no groups"]
COMPARATORS = ["Lookup-Cov", "ML-Var (GP)", "CGKF", "CQR", "Group-SCP", "Group-SCP (rolling)", "ACI"]
# Okabe-Ito subset, validated (dataviz validator); always paired with marker + linestyle
STYLE = {
    "DI-CP": ("#0072B2", "o", "-"), "CQR": ("#D55E00", "s", "--"), "CGKF": ("#009E73", "^", "-."),
    "Group-SCP": ("#CC79A7", "D", ":"), "Lookup-Cov": ("#E69F00", "v", "--"), "ACI": ("#56B4E9", "P", "-."),
    "SCP": ("#555555", "x", ":"), "ML-Var (GP)": ("#999999", "*", "--"), "DI-CP (static)": ("#0072B2", "o", ":"), "Group-SCP (rolling)": ("#CC79A7", "d", "-"),
}


def mean_std(s, d, col, scale=1.0, fmt="{:.1f}"):
    g = s[(s.method == d)][col] * scale
    if g.empty or g.isna().all():
        return "--"
    return (fmt + r" $\pm$ " + fmt).format(g.mean(), g.std(ddof=1) if len(g) > 1 else 0.0)


def table(s, methods, alpha, path, caption, label, storm_col):
    s = s[s.alpha == alpha]
    rows = []
    for m in methods:
        if m not in set(s.method):
            continue
        rows.append(" & ".join([m, mean_std(s, m, "coverage", 100), mean_std(s, m, "worst_group_coverage", 100),
                                mean_std(s, m, storm_col, 100) if storm_col in s else "--",
                                mean_std(s, m, "winkler_S_km", 1, "{:.2f}"),
                                mean_std(s, m, "median_width_S_km", 1, "{:.2f}")]) + r" \\")
    tex = (r"\begin{table}[t]\centering\caption{" + caption + r"}\label{" + label + "}\n"
           r"\footnotesize\setlength{\tabcolsep}{3pt}\begin{tabular}{lccccc}\toprule" "\n"
           r"Method & Cov. (\%) & Worst (\%) & Storm (\%) & $W_S$ (km) & Med. $2h_S$ (km)\\\midrule" "\n"
           + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")
    Path(path).write_text(tex)


def significance(per_obj, alpha, out):
    """H2: storm-window Winkler (col w_storm); H3: all-window Winkler (col w). Holm within each family."""
    p = per_obj[per_obj.alpha == alpha]
    res = {}
    for fam, col, ccol in (("H2_storm", "w_storm", "c_storm"), ("H3_all", "w", "c")):
        if col not in p:
            continue
        pv = p.pivot_table(index="u", columns="method", values=col, aggfunc="mean")   # mean over seeds
        cv = p.pivot_table(index="u", columns="method", values=ccol, aggfunc="mean")
        r, raw = {}, {}
        for b in COMPARATORS:
            if b not in pv or "DI-CP" not in pv:
                continue
            d = (pv[b] - pv["DI-CP"]).dropna()          # positive favours DI-CP
            if len(d) == 0:
                continue
            raw[b] = sign_flip_test(d.to_numpy())
            r[b] = {"n_objects": int(len(d)),
                    "mean_winkler_gain_pct": float(100 * d.mean() / pv[b].loc[d.index].mean()),
                    "median_obj_gain_km": float(d.median() / 1e3), "p_signflip": raw[b],
                    "p_wilcoxon": wilcoxon_p(d.to_numpy()),
                    "coverage_diff_pts": float(100 * (cv["DI-CP"] - cv[b]).dropna().mean())}
        adj = holm(raw)
        for b in r:
            r[b]["p_holm"] = adj[b]
        res[fam] = r
    json.dump(res, open(out, "w"), indent=2)
    return res


def figures(run, out, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "grid.color": "#dddddd", "grid.linewidth": 0.4})
    ps = pd.read_csv(run / "per_sample_seed0.csv.gz")
    names = [c.split("|", 1)[1] for c in ps.columns if c.startswith("cov|")]
    show = [m for m in ["DI-CP", "CQR", "CGKF", "Group-SCP", "Lookup-Cov", "ACI"] if m in names]
    suffix = f"_{tag}" if tag else ""

    # Fig A: coverage vs horizon
    bins = np.array([0.05, 0.25, 0.5, 1, 2, 3, 5, 7.01])
    ps["hb"] = np.digitize(ps.tau, bins[1:-1])
    xc = np.sqrt(bins[:-1] * bins[1:])
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.7), constrained_layout=True)
    for m in show:
        c, mk, ls = STYLE.get(m, ("#333333", "o", "-"))
        g = ps.groupby("hb")[f"cov|{m}"].mean()
        ax[0].plot(xc[g.index], 100 * g.values, color=c, marker=mk, ls=ls, lw=1.2, ms=3, label=m)
        w = ps.groupby("hb")[f"wS|{m}"].median() / 1e3
        ax[1].plot(xc[w.index], w.values, color=c, marker=mk, ls=ls, lw=1.2, ms=3)
    ax[0].axhline(90, color="#888888", lw=0.6)
    ax[0].set(xscale="log", xlabel="horizon (days)", ylabel="joint coverage (%)")
    ax[1].set(xscale="log", yscale="log", xlabel="horizon (days)", ylabel="median along-track\nwidth (km)")
    for a in ax:
        a.grid(True, which="major")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=6,
               bbox_to_anchor=(0.5, 1.22))
    if tag:
        fig.suptitle(f"{tag} DATA - NOT RESULTS", color="#B00020", fontsize=7, y=1.3)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_horizon{suffix}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig B: coverage through time (daily, by prediction epoch) with Kp of the window
    if "kp_win" in ps:
        ps["day"] = np.floor(ps.t_k)
        fig, ax = plt.subplots(2, 1, figsize=(3.5, 2.6), sharex=True, constrained_layout=True,
                               gridspec_kw={"height_ratios": [2.2, 1]})
        roll = 7
        for m in show:
            c, mk, ls = STYLE.get(m, ("#333333", "o", "-"))
            g = ps.groupby("day")[f"cov|{m}"].mean().rolling(roll, min_periods=3, center=True).mean()
            ax[0].plot(g.index - g.index.min(), 100 * g.values, color=c, ls=ls, lw=1.0, label=m)
        k = ps.groupby("day").kp_win.max()
        ax[1].bar(k.index - k.index.min(), k.values, width=1.0, color="#777777")
        ax[0].axhline(90, color="#888888", lw=0.6)
        ax[0].set(ylabel=f"coverage, {roll}-d mean (%)")
        ax[1].set(ylabel="max Kp\nin window", xlabel="days since test start")
        ax[0].legend(ncol=3, fontsize=6)
        if tag:
            ax[0].set_title(f"{tag} DATA - NOT RESULTS", color="#B00020", fontsize=7)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_storm_timeline{suffix}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    run, out = Path(a.run), Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True); (out / "figures").mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(run / "summary.csv")
    po = pd.read_csv(run / "per_object.csv")
    alpha = sorted(s.alpha.unique())[-1]
    storm_col = "cov_regime_storm"
    sfx = f"_{a.tag}" if a.tag else ""
    note = f" [{a.tag} DATA -- NOT RESULTS]" if a.tag else ""
    table(s, MAIN, alpha, out / f"tables/main{sfx}.tex",
          f"Joint 90\\% box coverage and along-track efficiency, mean $\\pm$ std over seeds.{note}", "tab:main", storm_col)
    table(s, ABL, alpha, out / f"tables/ablation{sfx}.tex", f"Ablation of DI-CP components.{note}", "tab:abl", storm_col)
    sig = significance(po, alpha, out / f"tables/significance{sfx}.json")
    figures(run, out / "figures", a.tag)
    print(json.dumps(sig, indent=1))
    cols = ["coverage", "worst_group_coverage", storm_col, "winkler_S_km"]
    print(s[s.alpha == alpha].groupby("method")[[c for c in cols if c in s]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
