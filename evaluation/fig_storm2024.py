"""Fig. 1 (2026-12-22): May 2024 storm, COSMIC-2 (NORAD 44351), 0.5-3 d forecasts from test 9 (plan v10, QC run).
Top: 3-hourly Kp. Bottom: each forecast's score relative to the unguarded Kp-lookup threshold (max over the three
axes, so > 1 = outside the unguarded box) and the guarded box edge q/q0, at label time (deployable, alpha = 0.10)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as md
SAT, M = "SP-44351", "KpLookup+bal|rolling"
s = pd.read_csv("results/v10_qc/2024/samples_seed0.csv.gz")
s = s[(s.gold_sat == SAT) & s.tau.between(0.5, 3.0)].copy()
g = pd.read_csv("data/processed_v10/gold_v10_qc.csv.gz", usecols=["gold_sat", "t_k", "tau", "e_S"])
g = g[g.gold_sat == SAT]
s = s.merge(g, on=["gold_sat", "t_k", "tau"], how="left")
s["tl"] = pd.to_datetime(s.t_k + s.tau - 2440587.5, unit="D")
a, b = pd.Timestamp("2024-05-08"), pd.Timestamp("2024-05-15")
s = s[(s.tl >= a) & (s.tl < b)].sort_values("tl")
sw = pd.read_csv("data/raw/dicp_raw/spaceweather/SW-All.csv", usecols=["DATE"] + [f"KP{i}" for i in range(1, 9)])
sw = sw[(sw.DATE >= "2024-05-08") & (sw.DATE < "2024-05-15")]
kt = [pd.Timestamp(d) + pd.Timedelta(hours=3 * i) for d in sw.DATE for i in range(8)]
kv = sw[[f"KP{i}" for i in range(1, 9)]].to_numpy().ravel() / 10
plt.rcParams.update({"font.size": 7, "font.family": "serif"})
fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(3.5, 2.35), sharex=True, gridspec_kw={"height_ratios": [1, 2.6]})
ax0.bar(kt, kv, width=0.12, align="edge", color=["#D55E00" if v >= 5 else "0.6" for v in kv])
ax0.axhline(5, color="0.3", lw=0.5, ls="--"); ax0.set_ylabel("$K_p$"); ax0.set_ylim(0, 9.5); ax0.set_yticks([0, 5, 9])
mu, mg = s[f"m|{M}"], s[f"m|{M}+sg"]          # score / threshold, unguarded and guarded (all three axes)
gf = mu / mg                                   # guard factor q / q0 for each forecast
ax1.axhline(1, color="0.45", lw=0.9, label="unguarded box edge")
ax1.plot(s.tl, gf, color="#0072B2", lw=0.9, label="guarded box edge")
cu, cg = mu <= 1, mg <= 1
ax1.scatter(s.tl[cu], mu[cu], s=4, color="k", lw=0, label="inside both")
ax1.scatter(s.tl[~cu & cg], mu[~cu & cg], s=8, color="#009E73", marker="^", lw=0, label="caught by guard only")
ax1.scatter(s.tl[~cg], mu[~cg], s=9, color="#D55E00", marker="x", lw=0.7, label="missed by both")
ax1.set_yscale("log"); ax1.set_ylim(0.1, 14); ax1.set_ylabel("error / unguarded box")
ax1.legend(fontsize=5.5, loc="upper left", frameon=False, ncol=2)
ax1.xaxis.set_major_locator(md.DayLocator()); ax1.xaxis.set_major_formatter(md.DateFormatter("%d"))
ax1.set_xlabel("May 2024 (label time)"); fig.tight_layout(pad=0.3, h_pad=0.2); fig.savefig("paper/fig_storm.pdf"); fig.savefig("/tmp/fig_storm.png", dpi=220)
fig.savefig("/mnt/user-data/outputs/Fig1_May2024_storm.png", dpi=600)
print(len(s), "forecasts; unguarded misses", int((~cu).sum()), "guarded misses", int((~cg).sum()))
