"""Pre-registered confirmatory analysis (plan v2). python experiments/conf_analysis.py > results/conf_report.txt
H1 validity (gold and silver, 5 seeds), H2 primary (gold storm screening volume at matched 10% miss rate vs both primary
comparators, 95% ISO-week bootstrap, Holm over 2 one-sided p-values), H3 (gold storm along-track Winkler sign-flip over
ISO weeks, Holm over valid panel members). Everything is printed whatever the direction."""
import glob, json, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.cluster_stats import cluster_compare, iso_week
from evaluation.screening import matched_logvol

OURS = "DICP+bal|static"; PRIM = ["KpLookup+bal|rolling", "Lookup+bal|static"]


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def boot_ratio(d, ours, ref, n_boot=2000, level=0.90, seed=0):
    wk = iso_week(d.t_k.to_numpy()); weeks = np.unique(wk); ib = {w: np.where(wk == w)[0] for w in weeks}
    f = lambda i, m: matched_logvol(d[f"m|{m}"].to_numpy()[i], d[f"lv|{m}"].to_numpy()[i], level)  # noqa: E731
    obs = f(slice(None), ours) - f(slice(None), ref)
    rng = np.random.default_rng(seed); b = []
    for _ in range(n_boot):
        i = np.concatenate([ib[w] for w in rng.choice(weeks, len(weeks))]); b.append(f(i, ours) - f(i, ref))
    b = np.array(b)
    return dict(ratio=float(np.exp(obs)), lo=float(np.exp(np.quantile(b, .025))), hi=float(np.exp(np.quantile(b, .975))),
                p_one_sided=float((1 + np.sum(b >= 0)) / (n_boot + 1)), weeks=len(weeks))


def validity(summ):
    s = summ[summ.alpha == 0.10]
    return s.groupby("method")[["coverage", "worst", "storm_cov", "quiet_cov", "W_R", "W_S", "W_W", "W_S_storm", "logvol"]].mean()


print("=== H1 validity, alpha=0.10 ===")
gs = pd.read_csv("results/conf_gold/summary.csv"); vg = validity(gs)
print("gold (deterministic, one run)\n", vg.round(3).to_string())
sf = sorted(glob.glob("results/conf_silver_s*/summary.csv"))
if sf:
    ss = pd.concat([pd.read_csv(f) for f in sf])
    vs = validity(ss); sd = ss[ss.alpha == 0.10].groupby("method")[["coverage", "storm_cov", "W_S_storm"]].std()
    print("silver (mean over seeds;", ss.seed.nunique(), "seeds)\n", vs.round(3).to_string()); print("seed SD\n", sd.round(4).to_string())
valid = [m for m in vg.index if vg.loc[m, "coverage"] >= .88 and vg.loc[m, "worst"] >= .80]
print("\nvalid on gold (cov>=.88 & worst>=.80):", valid)
print("storm-robust wording allowed (gold storm cov >= .88):", bool(vg.loc[OURS, "storm_cov"] >= .88))

g = pd.read_csv("results/conf_gold/samples_seed0.csv.gz")
print("\n=== H2 primary: gold storm 3-D screening volume at matched 10% miss, DI-CP v2 / comparator ===")
st = g[g.kp_win >= 5.0]; print("storm samples", len(st), "satellites", st.gold_sat.nunique())
rows = [boot_ratio(st, OURS, r) | {"comparator": r} for r in PRIM]
adj = holm([r["p_one_sided"] for r in rows])
for r, a in zip(rows, adj):
    print(f"{r['comparator']:24s} ratio={r['ratio']:.3f} 95%CI [{r['lo']:.3f},{r['hi']:.3f}] p1={r['p_one_sided']:.4f} holm={a:.4f} weeks={r['weeks']}")
print("H2 claimed:", all(r["hi"] < 1 for r in rows) and all(a < .05 for a in adj))

print("\n=== H3: gold storm along-track Winkler, comparator - DI-CP, per-ISO-week sign flip, Holm over valid panel ===")
panel = [m for m in valid if m != OURS and f"wS|{m}" in g]
res = {m: cluster_compare(g, OURS, m) for m in panel}
adj = holm([res[m]["p_signflip"] for m in panel]) if panel else []
for m, a in zip(panel, adj):
    r = res[m]; print(f"{m:26s} gain={r['gain_pct']:+.1f}% CI [{r['ci_lo']:+.1f},{r['ci_hi']:+.1f}] p={r['p_signflip']:.4f} holm={a:.4f} clusters={r['clusters']}")

print("\n=== secondary: screening volume ratio on gold storm vs every method (all, not only valid) ===")
for m in [x for x in vg.index if x != OURS and f"m|{x}" in g]:
    r = boot_ratio(st, OURS, m, n_boot=1000); print(f"{m:26s} ratio={r['ratio']:.3f} [{r['lo']:.3f},{r['hi']:.3f}]")
print("\n=== secondary: silver screening volume (storm, truth = later TLE), per seed ===")
for f in sorted(glob.glob("results/conf_silver_s*/samples_seed*.csv.gz")):
    d = pd.read_csv(f); d = d[d.kp_win >= 5.0]
    for r in PRIM:
        b = boot_ratio(d, OURS, r, n_boot=300); print(f.split('/')[1], r, f"ratio={b['ratio']:.3f} [{b['lo']:.3f},{b['hi']:.3f}] weeks={b['weeks']}")
