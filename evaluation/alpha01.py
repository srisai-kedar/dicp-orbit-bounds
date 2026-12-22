"""Post hoc (2026-12-23, review finding 5): 99% boxes (alpha = 0.01) on the test-9 data (plan v10 >= 300 rule).
Storm coverage per horizon band, with the storm-window sample size and the number of separate storms behind it.
A storm = a run of 3-hourly Kp >= 5 (5o and above, as in kp_win >= 5), runs less than 24 h apart merged. A storm-window
forecast is assigned every storm its window [t_k, t_k + tau] overlaps.
python -I evaluation/alpha01.py results/screen/a01/samples_seed0.csv.gz results/screen/alpha01.txt
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.spaceweather import SpaceWeather  # noqa: E402

S, OUT = sys.argv[1:3]
out = []; P = lambda *a: (print(*a), out.append(" ".join(map(str, a))))
s = pd.read_csv(S); n = s.gold_sat.value_counts(); s = s[s.gold_sat.isin(n[n >= 300].index)].reset_index(drop=True)
sw = SpaceWeather.from_celestrak_csv("data/raw/dicp_raw/spaceweather/SW-All.csv")
t, kp = sw.t, sw.kp
sel = (t >= 2460400.5) & (t < 2460680.5)   # 2024-03-31 .. 2025-01-05
tt, kk = t[sel], kp[sel]
hi = tt[kk >= 4.99]
ep = []
for x in hi:
    if ep and x - ep[-1][1] < 1.0 + 1e-9: ep[-1][1] = x + 0.125
    else: ep.append([x, x + 0.125])
ep = np.array(ep)
P(f"storms (Kp>=5 runs, merged within 24 h) 2024-04..12: {len(ep)}")
for a, b in ep:
    P(f"  {pd.Timestamp(a - 2440587.5, unit='D'):%Y-%m-%d %H:%M} .. {pd.Timestamp(b - 2440587.5, unit='D'):%m-%d %H:%M}  max Kp {kp[(t >= a) & (t < b)].max():.2f}")
st = s[s.kp_win >= 5].reset_index(drop=True)
t0, t1 = st.t_k.to_numpy(), st.t_k.to_numpy() + st.tau.to_numpy()
ov = (t0[:, None] < ep[None, :, 1]) & (t1[:, None] >= ep[None, :, 0])
hb = np.digitize(st.tau.to_numpy(), [0.5, 2.0])     # <12 h, 12 h-2 d, >2 d
M = [c[2:] for c in s.columns if c.startswith("c|")]
P(f"\n99% boxes, test 9 (2024-05-01..12-24): {len(s)} forecasts, {len(st)} storm-window, {st.gold_sat.nunique()} spacecraft")
P("  overall coverage / storm / Kp_win>=7:")
for m in M:
    P(f"    {m:28s} {s[f'c|{m}'].mean():.4f}  {st[f'c|{m}'].mean():.4f}  {st[f'c|{m}'][st.kp_win >= 7].mean():.4f}")
P("  storm-window volume, guarded / unguarded (geometric mean):")
for g_, u_ in (("KpLookup+bal|rolling+sg", "KpLookup+bal|rolling"), ("KpLookup+bal|rolling+sgF", "KpLookup+bal|rolling"),
               ("DecLookup+bal|rolling+sg", "DecLookup+bal|rolling"), ("DecLookup+bal|rolling+sgF", "DecLookup+bal|rolling")):
    q = s[s.kp_win < 5]
    P(f"    {g_:28s} storm x{np.exp((st[f'lv|{g_}'] - st[f'lv|{u_}']).mean()):.2f}  quiet x{np.exp((q[f'lv|{g_}'] - q[f'lv|{u_}']).mean()):.2f}")
for b, lab in enumerate(["tau < 12 h", "12 h - 2 d", "> 2 d"]):
    m_ = hb == b
    nst = int(ov[m_].any(0).sum())
    P(f"  {lab}: storm n = {m_.sum()}, separate storms {nst}, spacecraft {st.gold_sat[m_].nunique()}, forecasts needed for a finite 99% quantile 99")
    for m in M:
        P(f"    {m:28s} storm coverage {st[f'c|{m}'][m_].mean():.4f}")
P(f"  all storm-window forecasts touch {int(ov.any(0).sum())} storms; forecasts per storm: "
  + ", ".join(str(int(x)) for x in ov.sum(0)))
open(OUT, "w").write("\n".join(out) + "\n")
