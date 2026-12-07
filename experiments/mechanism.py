"""Pre-registered mechanism test: KS distance between quiet-window and storm-window TEST score distributions,
DI-CP physics-normalised score vs the globally standardised raw score (SCP score), per seed.

Quiet = max Kp in the prediction window < 4; storm = max Kp >= 5 (configs/default.yaml data.storm_kp).
python experiments/mechanism.py --data data/processed/silver.csv.gz --out results/primary_final/mechanism.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.algorithms.dicp import AXES, DICP  # noqa: E402

DAYS = {"cal_end": "2024-10-01", "test_start": "2024-10-01", "test_end": "2025-04-01"}


def jd(s):
    return pd.Timestamp(s).to_julian_date()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    df = pd.read_csv(a.data).dropna(subset=["e_R", "e_S", "e_W", "adot_hat", "alt_km"]).reset_index(drop=True)
    objs = np.sort(df.norad.unique())
    lab = df.t_k + df.tau
    rows = []
    for seed in cfg["seed_list"]:
        perm = np.random.default_rng(seed).permutation(objs)
        nd, nc = int(0.2 * len(objs)), int(0.4 * len(objs))
        dev_o, cal_o, test_o = perm[:nd], perm[nd:nd + nc], perm[nd + nc:]
        early = lab < jd(DAYS["cal_end"])
        dev, cal = df[df.norad.isin(dev_o) & early], df[df.norad.isin(cal_o) & early]
        test = df[df.norad.isin(test_o) & (df.t_k >= jd(DAYS["test_start"])) & (df.t_k < jd(DAYS["test_end"]))]
        m = DICP(cfg, recal="static")
        m.norm.fit_floors(dev)
        s_dicp, _ = m.scores(test)
        rms = np.sqrt((cal[list(AXES)] ** 2).mean()).to_numpy()
        s_raw = (np.abs(test[list(AXES)].to_numpy()) / rms).max(1)
        quiet = test.kp_win.to_numpy() < cfg["data"]["active_kp"]
        storm = test.kp_win.to_numpy() >= cfg["data"]["storm_kp"]
        for name, s in [("DI-CP normalised", s_dicp), ("standardised raw", s_raw)]:
            r = ks_2samp(s[quiet], s[storm])
            rows.append(dict(seed=seed, score=name, ks=r.statistic, p=r.pvalue, n_quiet=int(quiet.sum()),
                             n_storm=int(storm.sum()), med_ratio_storm_quiet=float(np.median(s[storm]) / np.median(s[quiet]))))
        print(rows[-2], rows[-1], flush=True)
    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(out.groupby("score")[["ks", "med_ratio_storm_quiet"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
