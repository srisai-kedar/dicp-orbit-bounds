"""Fig. 2 (2026-12-22): per-mission storm-window volume of deployable guarded regions relative to the guarded Kp-lookup,
from the unified re-analysis (results/uni/per_mission.csv): point = ratio, bar = 95% cluster-bootstrap interval,
diamond = random-effects summary, line under it = 95% prediction interval. Optional test-9 rows (results/v10*/per_mission.csv)."""
import json, sys, numpy as np, pandas as pd, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt
pm = pd.read_csv("results/uni/per_mission.csv"); R = json.load(open("results/uni/ratios.json"))
C = "KpLookup+bal|rolling+sg"
M = [("DecLookup+bal|rolling+sg", "Decay lookup + guard"), ("DICP+bal|r500hdk+sg", "DI-CP v7 (+ guard)")]
order = pm[(pm.o == M[0][0]) & (pm.m == C)].sort_values("gv").mission.tolist()
plt.rcParams.update({"font.size": 7, "font.family": "serif"})
fig, axs = plt.subplots(1, 2, figsize=(3.5, 3.0), sharey=True)
for ax, (o, lab) in zip(axs, M):
    r = pm[(pm.o == o) & (pm.m == C)].set_index("mission").loc[order]
    y = np.arange(len(order))[::-1] + 2
    x = np.exp(r.gv); se = np.sqrt(r.vgv)
    ax.errorbar(x, y, xerr=[x - np.exp(r.gv - 1.96 * se), np.exp(r.gv + 1.96 * se) - x], fmt="o", ms=2.5, lw=0.7,
                color="#0072B2", capsize=0)
    s = R[f"{o}|{C}|meta_gv"]
    mu, lo, hi, plo, phi = (np.exp(s[k]) for k in ("mu", "lo", "hi", "plo", "phi"))
    ax.fill([lo, mu, hi, mu], [0.7, 1.05, 0.7, 0.35], color="#D55E00", lw=0)
    ax.plot([plo, phi], [0.0, 0.0], color="#D55E00", lw=0.8)
    ax.axvline(1, color="0.4", lw=0.6, ls="--")
    ax.set_xscale("log"); ax.set_xlim(0.3, 3.2); ax.set_ylim(-0.6, len(order) + 3.2)
    ax.set_xticks([0.4, 0.6, 1, 1.6, 2.5]); ax.set_xticklabels(["0.4", "0.6", "1", "1.6", "2.5"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(lab, fontsize=7); ax.tick_params(length=2)
    ax.text(0.98, 0.985, f"summary {mu:.2f} [{lo:.2f}, {hi:.2f}]\n$\\tau$={s['tau']:.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=5.5)
axs[0].set_yticks(list(np.arange(len(order))[::-1] + 2) + [0.7]); axs[0].set_yticklabels(order + ["Summary (PI below)"])
fig.supxlabel("Storm-window volume / guarded Kp-lookup (deployable, log scale)", fontsize=7, y=0.01)
fig.tight_layout(pad=0.3); fig.savefig("paper/fig_forest.pdf"); fig.savefig("/tmp/fig_forest.png", dpi=200); fig.savefig("/mnt/user-data/outputs/Fig2_forest_per_mission.png", dpi=600)
