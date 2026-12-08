"""Post-confirmatory robustness for the extended panel (exploratory). Satellite-resampled bootstrap, leave-one-satellite-out,
deployable (nominal-level) miss/volume, cross-fitted matched-miss volume (k fitted on odd ISO weeks, applied to even and v.v.)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.cluster_stats import iso_week

d = pd.read_csv(sys.argv[1]); st = d[d.kp_win >= 5.0].reset_index(drop=True)
PAIRS = [(a, b) for a in ["DICP+bal|static", "DICP-ellip|static", "DICP-ellip|rolling"] for b in
         ["KpLookup+bal|rolling", "Lookup+bal|static", "Mahal|static", "MLVar|static", "CQR|static", "DICP+bal|static"] if a != b]
PAIRS = [(a, b) for a, b in PAIRS if f"m|{a}" in d and f"m|{b}" in d]


def lv(x, m, k=None):
    k = np.quantile(x[f"m|{m}"], .9) if k is None else k
    return float(np.mean(x[f"lv|{m}"] + 3 * np.log(k)))


sats = sorted(st.gold_sat.unique()) if "gold_sat" in st else None
unit = "gold_sat" if sats else "norad"
units = sorted(st[unit].unique()); by = {u: st[st[unit] == u] for u in units}
rng = np.random.default_rng(1)
wk = iso_week(st.t_k.to_numpy()); _u = {w: i for i, w in enumerate(sorted(set(wk)))}; odd = np.array([_u[w] % 2 == 1 for w in wk])
print(f"{'pair':48s} ratio  unit-boot95%      LOSO[min,max]  nominal: miss_a miss_b volratio | crossfit ratio, miss_a miss_b")
for a, b in PAIRS:
    r = np.exp(lv(st, a) - lv(st, b))
    bs = []
    for _ in range(500 if sats else 200):
        x = pd.concat([by[u] for u in rng.choice(units, len(units))]); bs.append(np.exp(lv(x, a) - lv(x, b)))
    lo, hi = np.quantile(bs, [.025, .975])
    loso = [np.exp(lv(st[st[unit] != u], a) - lv(st[st[unit] != u], b)) for u in units] if sats else [np.nan]
    nm = [float((st[f"m|{m}"] > 1).mean()) for m in (a, b)]; nv = np.exp(st[f"lv|{a}"].mean() - st[f"lv|{b}"].mean())
    # cross-fit: k from the other half of storm weeks
    cf_lv = {}; cf_miss = {}
    for m in (a, b):
        tot, miss = [], []
        for tr, te in ((odd, ~odd), (~odd, odd)):
            k = np.quantile(st[f"m|{m}"][tr], .9)
            tot.append(st[f"lv|{m}"][te] + 3 * np.log(k)); miss.append(st[f"m|{m}"][te] > k)
        cf_lv[m] = np.concatenate(tot).mean(); cf_miss[m] = np.concatenate(miss).mean()
    print(f"{a+' / '+b:48s} {r:.3f}  [{lo:.2f},{hi:.2f}]  [{min(loso):.2f},{max(loso):.2f}]   "
          f"{nm[0]:.3f} {nm[1]:.3f} {nv:.3f} | {np.exp(cf_lv[a]-cf_lv[b]):.3f} {cf_miss[a]:.3f} {cf_miss[b]:.3f}")
