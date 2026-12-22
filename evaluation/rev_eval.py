"""Post hoc review baselines (2026-12-22) vs the guarded lookups, tests 1-9 pooled and test 9 alone. Deployable boxes."""
import glob, numpy as np, pandas as pd
REV = ["KpLookup+bal|aci", "KpLookup+bal|agaci", "KpLookup+bal|pid", "KpLookup+bal|rolling+sgF", "DecLookup+bal|rolling+sgF",
       "MLVar+bal|rolling", "MLVar+bal|rolling+sg"]
BASE = ["KpLookup+bal|rolling", "KpLookup+bal|rolling+sg", "DecLookup+bal|rolling+sg", "Lookup+bal|static+sg"]
rows = []
for t in ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9"]:
    for f in sorted(glob.glob(f"results/rev/{t}/*/samples_seed0.csv.gz")):
        y = f.split("/")[-2]
        bf = "results/v10_qc/2024/samples_seed0.csv.gz" if t == "t9" else f"results/uni/{t}/{y}/samples_seed0.csv.gz"
        a, b = pd.read_csv(f), pd.read_csv(bf)
        assert len(a) == len(b) and np.allclose(a.t_k, b.t_k) and np.allclose(a.tau, b.tau)
        x = b[["gold_sat", "kp_win"] + [f"{p}|{m}" for m in BASE for p in ("m", "lv")]].copy()
        for m in REV:
            x[f"m|{m}"], x[f"lv|{m}"] = a[f"m|{m}"], a[f"lv|{m}"]
        if t == "t9":
            n = x.gold_sat.value_counts(); x = x[x.gold_sat.isin(n[n >= 300].index)]
        x["test"] = t; rows.append(x)
g = pd.concat(rows, ignore_index=True)
out = []; P = lambda *a: (print(*a), out.append(" ".join(map(str, a))))
REF = "KpLookup+bal|rolling+sg"
for scope, d in [("pooled tests 1-9", g), ("test 9 (2024)", g[g.test == "t9"])]:
    st, s7, q = d.kp_win >= 5, d.kp_win >= 7, d.kp_win < 5
    P(f"\n== {scope}: n={len(d)} storm={int(st.sum())}   (volume = geometric mean relative to guarded Kp-lookup)")
    for m in BASE + REV:
        P(f"  {m:28s} cov {(d['m|'+m]<=1).mean():.3f}  storm {(d.loc[st,'m|'+m]<=1).mean():.3f}  kp7 {(d.loc[s7,'m|'+m]<=1).mean():.3f}  quiet {(d.loc[q,'m|'+m]<=1).mean():.3f}"
          f"  vol all x{np.exp(d['lv|'+m].mean()-d['lv|'+REF].mean()):.3f}  storm x{np.exp(d.loc[st,'lv|'+m].mean()-d.loc[st,'lv|'+REF].mean()):.3f}"
          f"  quiet x{np.exp(d.loc[q,'lv|'+m].mean()-d.loc[q,'lv|'+REF].mean()):.3f}")
open("results/rev/rev_report.txt", "w").write("\n".join(out) + "\n")
