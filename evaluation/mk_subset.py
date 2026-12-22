"""Post hoc check (2026-12-23): every registered (maneuver-filtered) forecast should also be in the maneuver-kept build."""
import pandas as pd, sys
P = {"t1": ("data/processed_conf/gold_conf.csv.gz", "data/processed_mk/conf/gold_conf.csv.gz"),
     "t2/3 hist": ("data/processed_hist/gold_hist_qc.csv.gz", "data/processed_mk/gold_hist_qc.csv.gz"),
     "t3 v4": ("data/processed_v4/gold_v4_qc.csv.gz", "data/processed_mk/gold_v4_qc.csv.gz"),
     "t4": ("data/processed_v5/gold_v5_qc.csv.gz", "data/processed_mk/gold_v5_qc.csv.gz"),
     "t5": ("data/processed_c2/gold_c2_qc.csv.gz", "data/processed_mk/gold_c2_qc.csv.gz"),
     "t6": ("data/processed_v7/gold_v7_qc.csv.gz", "data/processed_mk/gold_v7_qc.csv.gz"),
     "t7": ("data/processed_v8/gold_v8_qc.csv.gz", "data/processed_mk/gold_v8_qc.csv.gz"),
     "t8": ("data/processed_v9/gold_v9_qc.csv.gz", "data/processed_mk/gold_v9_qc.csv.gz"),
     "t9": ("data/processed_v10/gold_v10_qc.csv.gz", "data/processed_mk/gold_v10_qc.csv.gz"),
     "t10": ("data/processed_v11/gold_v11_qc.csv.gz", "data/processed_mk/gold_v11_qc.csv.gz")}
for k, (a, b) in P.items():
    try:
        A = pd.read_csv(a, usecols=["norad", "t_k", "tau", "e_S"]); B = pd.read_csv(b, usecols=["norad", "t_k", "tau", "e_S"])
    except FileNotFoundError as e:
        print(k, "missing", e.filename); continue
    for d in (A, B): d["key"] = d.norad.astype(str) + ":" + (d.t_k * 1e6).round().astype("int64").astype(str) + ":" + (d.tau * 1e6).round().astype("int64").astype(str)
    dup = A.key.duplicated(keep=False) | A.key.isin(B.key[B.key.duplicated()])      # repeated TLE epochs: key not unique
    m = A[~dup].merge(B.drop_duplicates("key"), on="key", how="left", suffixes=("", "_k"))
    miss = m.e_S_k.isna().sum() + (~A[dup].key.isin(B.key)).sum(); same = ((m.e_S - m.e_S_k).abs() < 1e-3).mean()
    print(f"{k:10s} registered {len(A):8d}  kept-build {len(B):8d} (+{100*(len(B)/len(A)-1):.1f}%)  registered rows missing in kept build {miss}  identical errors (unique keys) {100*same:.3f}%")
