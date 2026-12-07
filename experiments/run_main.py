"""Main experiment: all methods x seeds on object-disjoint and time-disjoint splits.

Split per seed: objects are randomly assigned to DEV (20 %), CAL (40 %), TEST (40 %).
DEV and CAL use prediction epochs before --cal-end; TEST uses epochs from --test-start on.
Results (per-seed summaries + per-object metrics) are written as JSON/CSV; nothing is hard-coded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.metrics import per_unit, summarize  # noqa: E402
from src.algorithms.dicp import DICP  # noqa: E402
from src.baselines.baselines import CGKF, CQR, SCP, FlohrerLookup, GPVariance  # noqa: E402


def methods(cfg, seed, include_gp=True):
    R = "rolling"   # amendment A2: primary recalibration
    m = [
        DICP(cfg, recal=R),
        DICP(cfg, recal="static", name="DI-CP (static)"),
        DICP(cfg, recal="aci", name="Abl: ACI (anti-windup)"),
        DICP(cfg, recal=R, use_objscale=True, name="Abl: + object scale"),
        DICP(cfg, recal=R, use_drag=False, name="Abl: no drag term"),
        DICP(cfg, recal=R, use_kp=False, name="Abl: fixed eps"),
        DICP(cfg, recal=R, use_groups=False, name="Abl: no groups"),
        FlohrerLookup(cfg),
        CGKF(cfg),
        CQR(cfg, seed=seed),
        SCP(cfg),
        SCP(cfg, groups=True, name="Group-SCP"),
        SCP(cfg, aci=True, name="ACI"),
        SCP(cfg, groups=True, rolling=True, name="Group-SCP (rolling)"),
    ]
    if include_gp:
        m.insert(6, GPVariance(cfg, seed=seed))
    return m


def jd(s):
    try:
        return float(s)
    except ValueError:
        return pd.Timestamp(s).to_julian_date()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--cal-start", default=None, help="ISO date; DEV/CAL prediction epochs on/after")
    ap.add_argument("--cal-end", required=True, help="ISO date; DEV/CAL LABEL times (t_k + tau) strictly before")
    ap.add_argument("--test-start", required=True, help="ISO date; TEST epochs on/after")
    ap.add_argument("--test-end", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-gp", action="store_true")
    ap.add_argument("--max-cal", type=int, default=200_000)
    ap.add_argument("--label", default="")
    ap.add_argument("--time-only-split", action="store_true",
                    help="gold mode: all objects in every split; DEV = first half of the calibration window by "
                         "label time, CAL = second half")
    ap.add_argument("--seeds", default=None, help="comma-separated subset of cfg seed_list (resume)")
    ap.add_argument("--only", default=None, help="comma-separated method names to run (others skipped)")
    ap.add_argument("--unit-col", default="norad", help="unit of inference for per-unit tests")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    df = pd.read_parquet(args.data) if args.data.endswith(".parquet") else pd.read_csv(args.data)
    df = df.dropna(subset=["e_R", "e_S", "e_W", "adot_hat", "alt_km"]).reset_index(drop=True)
    if args.unit_col == "week_sat" and "week_sat" not in df:
        wk = pd.to_datetime(df.t_k - 2440587.5, unit="D").dt.isocalendar()
        df["week_sat"] = df.get("gold_sat", df.norad).astype(str) + "|" + wk.year.astype(str) + "-W" + wk.week.astype(str).str.zfill(2)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    meta = {"data": args.data, "data_sha256": hashlib.sha256(open(args.data, "rb").read()).hexdigest(),
            "config_sha256": hashlib.sha256(open(args.config, "rb").read()).hexdigest(),
            "cal_start": args.cal_start, "cal_end": args.cal_end, "time_only_split": args.time_only_split,
            "unit_col": args.unit_col, "test_start": args.test_start, "test_end": args.test_end,
            "label": args.label, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    json.dump(meta, open(out / "meta.json", "w"), indent=2)

    objs = np.sort(df.norad.unique())
    t_cal, t_test = jd(args.cal_end), jd(args.test_start)
    t_cal0 = jd(args.cal_start) if args.cal_start else -np.inf
    t_label = df.t_k + df.tau
    t_end = jd(args.test_end) if args.test_end else np.inf
    summaries, units, samples = [], [], {}
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else cfg["seed_list"]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(objs)
        nd, nc = int(0.2 * len(objs)), int(0.4 * len(objs))
        dev_o, cal_o, test_o = perm[:nd], perm[nd:nd + nc], perm[nd + nc:]
        early = (df.t_k >= t_cal0) & (t_label < t_cal)
        if args.time_only_split:
            dev_o = cal_o = test_o = objs
            mid = 0.5 * (max(t_cal0, float(df.t_k.min())) + t_cal)
            dev = df[early & (t_label < mid)]
            cal = df[early & (df.t_k >= mid)]
        else:
            dev = df[df.norad.isin(dev_o) & early]
            cal = df[df.norad.isin(cal_o) & early]
        if len(cal) > args.max_cal:
            cal = cal.sample(args.max_cal, random_state=seed)
        test = df[df.norad.isin(test_o) & (df.t_k >= t_test) & (df.t_k < t_end)].reset_index(drop=True)
        print(f"seed {seed}: dev {len(dev)}  cal {len(cal)}  test {len(test)}", flush=True)
        for alpha in [cfg["alpha"]] + cfg["alpha_secondary"]:
            for m in methods(cfg, seed, include_gp=not args.no_gp):
                if args.only and m.name not in args.only.split(","):
                    continue
                if hasattr(m, "history"):
                    m.history = df   # causal per-object scale only reads labels observed before each forecast
                t0 = time.time()
                m.fit(dev, cal, alpha)
                t1 = time.time()
                res = m.predict(test)
                t2 = time.time()
                s = summarize(test, res, alpha, cfg)
                s.update(method=m.name, seed=seed, alpha=alpha, fit_s=t1 - t0,
                         predict_us_per_sample=1e6 * (t2 - t1) / max(len(test), 1))
                summaries.append(s)
                if seed == 0 and alpha == cfg["alpha"]:
                    samples[m.name] = res
                u = per_unit(test, res, alpha, unit_col=args.unit_col).reset_index()
                u["method"], u["seed"], u["alpha"] = m.name, seed, alpha
                units.append(u)
                print(f"  a={alpha:.2f} {m.name:22s} cov={s['coverage']:.3f} worst={s['worst_group_coverage']:.3f} "
                      f"W_S={s['winkler_S_km']:.2f}km  ({t2 - t0:.1f}s)", flush=True)
            pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
            pd.concat(units).to_csv(out / "per_object.csv", index=False)
        if samples:
            ps = test[["norad", "t_k", "tau", "alt_km", "kp_now", "e_S"] +
                      (["kp_win"] if "kp_win" in test else [])].copy()
            for name, r in samples.items():
                ps[f"cov|{name}"] = r["covered"]
                ps[f"wS|{name}"] = r["width_S"]
            ps.to_csv(out / "per_sample_seed0.csv.gz", index=False)
            samples = {}
    print("done ->", out)


if __name__ == "__main__":
    main()
