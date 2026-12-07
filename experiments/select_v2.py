"""Apply experiments/dev_selection/SELECTION_RULE_v2.txt to the development grid."""
import pandas as pd
rows = []
for P in ["dev_P", "dev_R"]:
    for part in ["base", "dev", "tune"]:
        try:
            s = pd.read_csv(f"results/v2_{P}/{part}/summary.csv"); s["protocol"] = P; rows.append(s)
        except FileNotFoundError:
            pass
S = pd.concat(rows)
S = S[S.alpha == 0.10]
t = S.groupby(["method", "protocol"])[["coverage", "worst", "storm_cov", "W_S", "W_S_storm", "W_R", "logvol"]].mean().unstack("protocol")
t.columns = [f"{a}_{b[-1]}" for a, b in t.columns]
ok = lambda c, w, st: (t.coverage_P >= c) & (t.coverage_R >= c) & (t.worst_P >= w) & (t.worst_R >= w) & \
    (t.storm_cov_P >= st) & (t.storm_cov_R >= st)
t["storm_W_mean_km"] = (t.W_S_storm_P + t.W_S_storm_R) / 2e3
t["W_mean_km"] = (t.W_S_P + t.W_S_R) / 2e3
t["eligible"] = ok(0.88, 0.80, 0.85)
t["eligible_relaxed"] = ok(0.88, 0.80, 0.0)
show = t[["coverage_P", "coverage_R", "worst_P", "worst_R", "storm_cov_P", "storm_cov_R", "storm_W_mean_km",
          "W_mean_km", "eligible", "eligible_relaxed"]]
show.columns = ["cov_P", "cov_R", "worst_P", "worst_R", "storm_P", "storm_R", "stormW", "allW", "elig", "elig_relax"]
show = show.sort_values("stormW")
pd.set_option("display.width", 200)
print(show.round(3).to_string())
show.to_csv("experiments/dev_selection/v2_selection_table.csv")
for fam in ["DICP", "Lookup", "KpLookup"]:
    f = show[[i.startswith(fam + "|") or i.startswith(fam + "+") or i.startswith(fam + "-") for i in show.index]]
    e = f[f.elig]
    print(f"\n{fam}: eligible {len(e)}; best ->", e.index[0] if len(e) else None, "| relaxed best ->",
          f[f.elig_relax].index[0] if f.elig_relax.any() else None)
