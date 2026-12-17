"""Figure: per-satellite storm screening-volume ratio (DI-CP / Kp-lookup, matched 10% miss) vs mean altitude, six tests."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
t = pd.read_csv("results/per_sat_all_tests.csv")
src = {"Test 1 (2025-26)": "data/processed_conf/gold_conf.csv.gz", "Test 2 (2003-17)": "data/processed_hist/gold_hist.csv.gz",
       "Test 3 (2006-16)": "data/processed_v4/gold_v4_qc.csv.gz", "Test 4 (2018-23)": "data/processed_v5/gold_v5_qc.csv.gz"}
alt = {}
for name, f in src.items():
    d = pd.read_csv(f, usecols=["gold_sat", "t_k", "alt_km"])
    mo = pd.to_datetime(d.t_k - 2440587.5, unit="D")
    d = d[(mo.dt.month >= 6) | name.startswith("Test 1")]
    for s, a in d.groupby("gold_sat").alt_km.mean().items():
        alt[(name, s)] = a
t["alt"] = [alt.get((a, b), v) for a, b, v in zip(t.test, t.sat, t.alt)]
STY = {"Test 1 (2025-26)": ("#0072B2", "o"), "Test 2 (2003-17)": ("#E69F00", "s"), "Test 3 (2006-16)": ("#009E73", "^"), "Test 4 (2018-23)": ("#CC79A7", "D"), "Test 5 (COSMIC-2, 2021-25)": ("#D55E00", "v"), "Test 6 (KOMPSAT-5/PAZ)": ("#000000", "P"), "Test 7 (Spire LEMUR-2)": ("#56B4E9", "X"), "Test 8 (PlanetiQ GNOMES)": ("#6A3D9A", "*")}
fig, ax = plt.subplots(figsize=(3.45, 2.75), dpi=300)
ax.axhline(1.0, color="0.5", lw=0.8, zorder=0)
for name, (c, mk) in STY.items():
    x = t[t.test == name]
    pre = name.startswith(("Test 5", "Test 6", "Test 7", "Test 8"))   # filled: pre-registered altitude test; hollow: post hoc
    lab = name.replace("Test 1 ", "1 ").replace("Test 2 ", "2 ").replace("Test 3 ", "3 ").replace("Test 4 ", "4 ") + ("" if pre else ", post hoc")
    if pre:
        ax.scatter(x.alt, x.ratio, s=(34 if name.startswith("Test 6") else 48 if name.startswith("Test 8") else 16), c=c, marker=mk, edgecolors="white", linewidths=0.4, label=name, zorder=3)
    else:
        ax.scatter(x.alt, x.ratio, s=16, facecolors="none", edgecolors=c, marker=mk, linewidths=0.8, label=name + " (post hoc)", zorder=3)
ax.set_yscale("log"); ax.set_yticks([0.3, 0.5, 0.7, 1, 1.4, 2]); ax.set_yticklabels(["0.3", "0.5", "0.7", "1", "1.4", "2"])
ax.minorticks_off()
ax.set_xlabel("Mean altitude in test period (km)", fontsize=7); ax.set_ylabel("Storm volume, DI-CP / Kp-lookup", fontsize=7)
ax.tick_params(labelsize=6.5); [s.set_linewidth(0.6) for s in ax.spines.values()]
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=5.2, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, handletextpad=0.1, columnspacing=0.8)
fig.tight_layout(pad=0.3); fig.savefig("paper/fig_altitude.pdf"); fig.savefig("/tmp/fig_altitude.png")
print(t.round(2).sort_values("alt").to_string())
