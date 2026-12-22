"""Apply experiments/sg2_selection/SELECTION_RULE.md: candidates (results/sg2) vs the current guard (results/uni, results/v10_qc)."""
import glob, numpy as np, pandas as pd
PAIRS = {"DecLookup+bal|rolling": ["sgM", "sgT4", "sgMT4"], "KpLookup+bal|rolling": ["sgM", "sgT4", "sgMT4"],
         "DICP+bal|r500hdk": ["sgM"], "KpLookup+bal|r500hdk": ["sgM"], "Lookup+bal|static": ["sgM"]}
REF = "KpLookup+bal|rolling+sg"
rows = []
for t in ["t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9"]:
    for f in sorted(glob.glob(f"results/sg2/{t}/*/samples_seed0.csv.gz")):
        y = f.split("/")[-2]
        base = f"results/v10_qc/2024/samples_seed0.csv.gz" if t == "t9" else f"results/uni/{t}/{y}/samples_seed0.csv.gz"
        a, b = pd.read_csv(f), pd.read_csv(base)
        assert len(a) == len(b) and np.allclose(a.t_k, b.t_k) and np.allclose(a.tau, b.tau)
        x = b[["gold_sat", "kp_win"] + [c for c in b if c.split("|", 1)[-1] in {k + "+sg" for k in PAIRS} | {k for k in PAIRS}]].copy()
        for c in a:
            if "|" in c and c.split("|", 1)[1] not in x: x[c] = a[c]
        if t == "t9":
            n = x.gold_sat.value_counts(); x = x[x.gold_sat.isin(n[n >= 300].index)]
        x["test"] = t; rows.append(x)
g = pd.concat(rows, ignore_index=True); st = g.kp_win >= 5; s7 = g.kp_win >= 7; q = ~st
def stats(d, m):
    s, s7_, qq = d.kp_win >= 5, d.kp_win >= 7, d.kp_win < 5
    return dict(storm=(d.loc[s, 'm|' + m] <= 1).mean(), kp7=(d.loc[s7_, 'm|' + m] <= 1).mean(), quiet=(d.loc[qq, 'm|' + m] <= 1).mean(),
                lv_all=d['lv|' + m].mean(), lv_storm=d.loc[s, 'lv|' + m].mean())
out = []; P = lambda *a: (print(*a), out.append(" ".join(map(str, a))))
for base, cands in PAIRS.items():
    cur = base + "+sg"
    for scope, d in [("pooled 1-9", g), ("test 9", g[g.test == "t9"])]:
        c0 = stats(d, cur)
        P(f"\n{base} [{scope}] current guard: storm {c0['storm']:.3f} kp7 {c0['kp7']:.3f} quiet {c0['quiet']:.3f}")
        for c in cands:
            m = base + "+" + c; s1 = stats(d, m); vol = np.exp(s1['lv_all'] - c0['lv_all'])
            ok = s1['storm'] >= c0['storm'] - 0.005 and s1['storm'] >= 0.89 and (scope == "test 9" or s1['kp7'] >= c0['kp7'] - 0.01) and vol <= 0.90
            extra = ""
            if base == "DICP+bal|r500hdk": extra = f"  storm vol vs guarded Kp-lookup {np.exp(s1['lv_storm'] - stats(d, REF)['lv_storm']):.3f}"
            P(f"   {c:6s} storm {s1['storm']:.3f} kp7 {s1['kp7']:.3f} quiet {s1['quiet']:.3f}  all-window volume x{vol:.3f}  storm volume x{np.exp(s1['lv_storm']-c0['lv_storm']):.3f}  {'meets' if ok else 'fails'} rule{extra}")
open("results/sg2/selection_output.txt", "w").write("\n".join(out) + "\n")
