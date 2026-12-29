"""Post hoc (2026-12-29, second review, S3): storm-block bootstrap intervals for storm-window coverage.
Spacecraft flying through the same storm share its error, so the resampling unit is the storm, not the forecast or the
satellite-year. A storm is a run of 3-hourly Kp >= 5, runs less than 24 h apart merged. A storm-window forecast belongs to
the strongest storm its window [t_k, t_k + tau] overlaps. Storms are resampled jointly over spacecraft and tests
(2000 draws, seed 2027). Intervals are percentile 95%.
python -I evaluation/storm_block_ci.py -> results/storm_block_ci.csv/.txt
"""
import sys
sys.argv = [sys.argv[0], "reg"]
exec(open("evaluation/tab_main.py").read().split("\ng = load()")[0])
sys.path.insert(0, ".")
from src.data.spaceweather import SpaceWeather
sw = SpaceWeather.from_celestrak_csv("data/raw/dicp_raw/spaceweather/SW-All.csv")
t, kp = np.asarray(sw.t), np.asarray(sw.kp)
ep = []
for x, k in zip(t[kp >= 4.99], kp[kp >= 4.99]):
    if ep and x - ep[-1][1] < 1.0 + 1e-9: ep[-1][1] = x + .125; ep[-1][2] = max(ep[-1][2], k)
    else: ep.append([x, x + .125, k])
g = load(); st = g[g.kp_win >= 5].reset_index(drop=True); del g
a, b = st.t_k.to_numpy(), (st.t_k + st.tau).to_numpy(); sid = np.full(len(st), -1)
for i in sorted(range(len(ep)), key=lambda i: ep[i][2]):
    sid[(a < ep[i][1]) & (b >= ep[i][0])] = i
out = []; P = lambda *z: (print(*z, flush=True), out.append(" ".join(map(str, z))))
P(f"storm forecasts {len(st)}, unassigned {(sid < 0).sum()}")
st["sid"] = sid; st = st[sid >= 0]
rows = []
SC = [(x, st.test == x) for x in TESTS] + [("pooled1-8", st.test.isin(TESTS[:8]))]
for sc, m in SC:
    for lab, sel in (("storm", m), ("kp7", m & (st.kp_win >= 7))):
        d = st[sel]; n = d.groupby("sid").size(); N = n.to_numpy(); S = len(N)
        if S < 2: continue
        rng = np.random.default_rng(2027); W = rng.multinomial(S, np.full(S, 1 / S), size=2000)
        cov = {}
        for q in MS:
            c = (d[f"m|{q}"] <= 1).groupby(d.sid).sum().reindex(n.index).to_numpy()
            bs = (W @ c) / (W @ N); cov[q] = bs; lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append(dict(scope=sc, win=lab, what=q, storms=S, n=int(N.sum()), est=c.sum() / N.sum(), lo=lo, hi=hi)); cov[q + "#"] = c.sum() / N.sum()
        for x, y in ((KG, KU), (DG, DU), (KF, KG), (DF, DG), (OG, KG)):
            lo, hi = np.percentile(cov[x] - cov[y], [2.5, 97.5])
            rows.append(dict(scope=sc, win=lab, what=f"{x} - {y}", storms=S, n=int(N.sum()), est=cov[x + "#"] - cov[y + "#"], lo=lo, hi=hi))
R = pd.DataFrame(rows); R.to_csv("results/storm_block_ci.csv", index=False)
for r in rows:
    if r["scope"] in ("pooled1-8", "t9", "t10") or " - " in r["what"]:
        P(f"{r['scope']:9s} {r['win']:5s} storms {r['storms']:3d}  {r['what']:52s} {100*r['est']:6.1f} [{100*r['lo']:.1f}, {100*r['hi']:.1f}]")
open("results/storm_block_ci.txt", "w").write("\n".join(out) + "\n")
