"""Silver-truth confirmatory summary -> paper/numbers_silver.tex (secondary endpoints; truth = later TLE, correlated with forecast error)."""
import glob, json, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation.cluster_stats import cluster_compare
from evaluation.conf_stats import boot_ratio
from evaluation.screening import matched_logvol

O = "DICP+bal|static"; R = ["KpLookup+bal|rolling", "Lookup+bal|static"]; T = ["Kp", "Lk"]
sel = json.load(open("confirmatory/selected.json"))["chosen"]
info = {c["norad"]: c for c in sel}
mac = []; M = lambda n, v: mac.append(f"\\newcommand{{\\{n}}}{{{v}}}")  # noqa: E731
fs = sorted(glob.glob("results/conf_silver_s*/samples_seed*.csv.gz")); S = pd.concat([pd.read_csv(f.replace("samples_seed", "summary").rsplit("/", 1)[0] + "/summary.csv") for f in fs])
v = S[(S.method == O)]; M("SSeeds", len(fs)); M("SNtest", f"{int(v.n.mean()):,}".replace(",", "\\,"))
M("SCov", f"{100 * v.coverage.mean():.1f}"); M("SCovMin", f"{100 * v.coverage.min():.1f}"); M("SCovMax", f"{100 * v.coverage.max():.1f}")
M("SWorstMin", f"{100 * v.worst.min():.1f}"); M("SStormMean", f"{100 * v.storm_cov.mean():.1f}"); M("SStormMin", f"{100 * v.storm_cov.min():.1f}")
M("SNvalid", int(((v.coverage >= .88) & (v.worst >= .80)).sum()))
res = {t: [] for t in T}; gains = {t: [] for t in T}; sub = {k: [] for k in ["re", "nore", "RB", "DEB", "PAY"]}
for f in fs:
    d = pd.read_csv(f); st = d[d.kp_win >= 5.0]
    for r, t in zip(R, T):
        b = boot_ratio(st, O, r, n_boot=300); res[t].append((b["ratio"], b["lo"], b["hi"]))
        gains[t].append(cluster_compare(d, O, r, n_draws=20000, n_boot=500)["gain_pct"])
    if f == fs[0]:
        re = st.norad.map(lambda n: bool(info.get(n, {}).get("decay")))
        ty = st.norad.map(lambda n: info.get(n, {}).get("type"))
        def vr(x, r=R[0]):
            k = lambda m: matched_logvol(x[f"m|{m}"].to_numpy(), x[f"lv|{m}"].to_numpy())  # noqa: E731
            return float(np.exp(k(O) - k(r)))
        for key, msk in [("re", re), ("nore", ~re), ("RB", ty == "ROCKET BODY"), ("DEB", ty == "DEBRIS"), ("PAY", ty == "PAYLOAD")]:
            M(f"SSub{key}", f"{vr(st[msk]):.2f}"); M(f"SSub{key}N", f"{int(msk.sum()):,}".replace(",", "\\,"))
for t in T:
    a = np.array(res[t]); M(f"SVol{t}", f"{a[:, 0].mean():.2f}"); M(f"SVol{t}Lo", f"{a[:, 1].mean():.2f}"); M(f"SVol{t}Hi", f"{a[:, 2].mean():.2f}")
    M(f"SVol{t}Min", f"{a[:, 0].min():.2f}"); M(f"SVol{t}Max", f"{a[:, 0].max():.2f}"); M(f"SGain{t}", f"{np.mean(gains[t]):.1f}")
open("paper/numbers_silver.tex", "w").write("\n".join(mac) + "\n"); print("\n".join(mac))
