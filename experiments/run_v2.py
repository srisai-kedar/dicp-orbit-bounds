"""v2 runner: every method = (scale) x (groups) x (tracker); same splits, events and metrics for all.

python experiments/run_v2.py --data data/processed/silver.csv.gz --protocol dev_P --methods dev --out results/v2_dev_P
Protocols (development; all data up to Mar 2025 is development since the v2 plan):
  dev_P  calibration labels < 2024-10-01, test epochs 2024-10-01..2025-04-01 (causal)
  dev_R  calibration epochs >= 2024-10-01, test epochs 2024-05-01..2024-09-24 (reversed, non-causal)
  conf   confirmatory: given by --cal-end/--test-start/--test-end (frozen plan v2)
Outputs: summary.csv (per seed x alpha x method), per_unit.csv (per object x seed x alpha x method).
"""
from __future__ import annotations

import argparse, os
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.algorithms.v2 import CappedScale, DragScale, LookupScale, V2Method, winkler_axes  # noqa: E402

PROTOCOLS = {"dev_P": (None, "2024-10-01", "2024-10-01", "2025-04-01"),
             "dev_R": ("2024-10-01", "2025-04-01", "2024-05-01", "2024-09-24")}


def jd(s):
    return pd.Timestamp(s).to_julian_date()


def method_set(kind, cfg):
    fx = lambda: DragScale(cfg)                                     # noqa: E731
    if kind == "baselines":
        out = []
        for tr in ["static", "rolling", "nexcp", "aci", "agaci", "pid"]:
            for bal in (False, True):
                sfx = "+bal" if bal else ""
                out.append(V2Method(f"Lookup{sfx}|{tr}", LookupScale(False), "h", tr, balance=bal))
                out.append(V2Method(f"KpLookup{sfx}|{tr}", LookupScale(True), "h", tr, balance=bal))
        return out
    if kind == "post":   # post-hoc control (after the confirmatory result): lookup stratified by fitted decay rate
        return [V2Method(f"DecLookup{sfx}|{tr}", LookupScale(False, decay=True), "h", tr, balance=bal)
                for tr in ["static", "rolling"] for bal, sfx in ((False, ""), (True, "+bal"))]
    if kind == "robust":   # post hoc: robust (median-based) lookups
        return [V2Method("RKpLookup+bal|rolling", LookupScale(True, robust=True), "h", "rolling", balance=True),
                V2Method("RLookup+bal|static", LookupScale(False, robust=True), "h", "static", balance=True),
                V2Method("RKpLookup+bal|r500hdk", LookupScale(True, robust=True), "hdk", "rolling500", balance=True)]
    if kind == "v4":   # plan v4 candidates and fairness-matched baselines (2026-12-08)
        out = []
        for nm, gr, tr in [("ro", "h", "rolling"), ("r500", "h", "rolling500"), ("obj", "ho", "rolling500"),
                           ("r500hk", "hk", "rolling500"), ("r500hd", "hd", "rolling500"), ("r500hdk", "hdk", "rolling500")]:
            out.append(V2Method(f"DICP+bal|{nm}", fx(), gr, tr, balance=True))
            out.append(V2Method(f"KpLookup+bal|{nm}", LookupScale(True), gr, tr, balance=True))
        return out
    if kind == "learned":   # added 2026-12-08 (post-confirmatory): learned and ellipsoidal comparators + candidates
        from src.algorithms.learned import EllipMethod, LearnedScale
        return [V2Method("MLVar|static", LearnedScale("mlvar"), "h", "static"),
                V2Method("CQR|static", LearnedScale("cqr"), "h", "static"),
                V2Method("MLVar+phys|static", LearnedScale("mlvar", phys=fx()), "h", "static"),
                EllipMethod("Mahal|static", None, "h", "static"),
                EllipMethod("Mahal-Lookup|static", LookupScale(False), "h", "static"),
                EllipMethod("DICP-ellip|static", fx(), "h", "static"),
                EllipMethod("DICP-ellip|rolling", fx(), "h", "rolling"),
                EllipMethod("MLVar-ellip|static", LearnedScale("mlvar"), "h", "static")]
    if kind == "sg":   # plan v7: storm guard (chosen on already-seen data, experiments/v7_selection)
        return [V2Method("DICP+bal|r500hdk+sgB", fx(), "hdk", "rolling500", balance=True, storm_guard=True, sg_dev_seed=True),
                V2Method("DICP+bal|r500hdk+sgC", fx(), "hdk", "rolling500", balance=True, storm_guard=True, sg_dev_seed=True, sg_coarse="honly"),
                V2Method("DICP+bal|r500hdk+sg", fx(), "hdk", "rolling500", balance=True, storm_guard=True),
                V2Method("KpLookup+bal|rolling+sg", LookupScale(True), "h", "rolling", balance=True, storm_guard=True),
                V2Method("Lookup+bal|static+sg", LookupScale(False), "h", "static", balance=True, storm_guard=True),
                V2Method("KpLookup+bal|r500hdk+sg", LookupScale(True), "hdk", "rolling500", balance=True, storm_guard=True)]
    if kind == "uni":   # post hoc unified re-analysis (2026-12-22): frozen DI-CP v7 and simplified variants on all datasets
        return [V2Method("DICP-nokp+bal|r500hdk+sg", DragScale(cfg, use_kp=False), "hdk", "rolling500", balance=True, storm_guard=True),
                V2Method("DecLookup+bal|rolling+sg", LookupScale(False, decay=True), "h", "rolling", balance=True, storm_guard=True),
                V2Method("DecLookup+bal|r500hdk+sg", LookupScale(False, decay=True), "hdk", "rolling500", balance=True, storm_guard=True)]
    if kind == "sg2":   # 2026-12-22 guard candidates, developed on seen data (tests 1-9)
        out = []
        for nm, sc in [("DecLookup", lambda: LookupScale(False, decay=True)), ("KpLookup", lambda: LookupScale(True))]:
            out += [V2Method(f"{nm}+bal|rolling+sgM", sc(), "h", "rolling", balance=True, storm_guard=True, sg_mode="mult"),
                    V2Method(f"{nm}+bal|rolling+sgT4", sc(), "h", "rolling", balance=True, storm_guard=True, sg_trig_kp=4.0),
                    V2Method(f"{nm}+bal|rolling+sgMT4", sc(), "h", "rolling", balance=True, storm_guard=True, sg_mode="mult", sg_trig_kp=4.0)]
        out += [V2Method("DICP+bal|r500hdk+sgM", fx(), "hdk", "rolling500", balance=True, storm_guard=True, sg_mode="mult"),
                V2Method("KpLookup+bal|r500hdk+sgM", LookupScale(True), "hdk", "rolling500", balance=True, storm_guard=True, sg_mode="mult"),
                V2Method("Lookup+bal|static+sgM", LookupScale(False), "h", "static", balance=True, storm_guard=True, sg_mode="mult")]
        return out
    if kind == "rev":   # 2026-12-22 post hoc review baselines on all nine datasets (not confirmatory)
        from src.algorithms.learned import LearnedScale
        out = [V2Method(f"KpLookup+bal|{tr}", LookupScale(True), "h", tr, balance=True) for tr in ("aci", "agaci", "pid")]
        out += [V2Method("KpLookup+bal|rolling+sgF", LookupScale(True), "h", "rolling", balance=True, storm_guard=True, sg_mode="fixed"),
                V2Method("DecLookup+bal|rolling+sgF", LookupScale(False, decay=True), "h", "rolling", balance=True, storm_guard=True, sg_mode="fixed"),
                V2Method("MLVar+bal|rolling", LearnedScale("mlvar"), "h", "rolling", balance=True),
                V2Method("MLVar+bal|rolling+sg", LearnedScale("mlvar"), "h", "rolling", balance=True, storm_guard=True)]
        return out
    if kind == "msis":   # post hoc (2026-12-11): NRLMSIS density-stratified lookup, physics-density comparator
        from src.algorithms.v2 import MSISLookupScale
        return [V2Method("MSISLookup+bal|rolling+sg", MSISLookupScale(), "h", "rolling", balance=True, storm_guard=True),
                V2Method("MSISLookup+bal|rolling", MSISLookupScale(), "h", "rolling", balance=True)]
    if kind == "cap":   # plan v9 candidates: DI-CP v7 with the decay-rate estimate capped at its DEV q-quantile
        return [V2Method(f"DICP+bal|r500hdk+sg+cap{int(q*100)}", CappedScale(fx(), q), "hdk", "rolling500", balance=True, storm_guard=True)
                for q in (0.90, 0.95, 0.99)]
    if kind == "tune":   # tuning budget for the online baselines (development only)
        return [V2Method(f"KpLookup+bal|{tr}", LookupScale(True), "h", tr, balance=True)
                for tr in ["pid", "pid_lr001", "pid_lr003", "pid_lr03", "aci_g0005", "aci_g002"]]
    if kind == "dev":   # DI-CP design candidates (development only)
        out = []
        for tr in ["static", "rolling", "nexcp", "agaci", "pid"]:
            out.append(V2Method(f"DICP|{tr}", fx(), "h", tr))
            out.append(V2Method(f"DICP+bal|{tr}", fx(), "h", tr, balance=True))
            out.append(V2Method(f"DICP+bal|hd|{tr}", fx(), "hd", tr, balance=True))
        for tr in ["rolling", "static"]:
            out.append(V2Method(f"DICP+bal+obj|{tr}", fx(), "h", tr, objscale=True, balance=True))
            out.append(V2Method(f"DICP-fiteps+bal|{tr}", DragScale(cfg, fit_eps=True), "h", tr, balance=True))
            out.append(V2Method(f"DICP+bal|hk|{tr}", fx(), "hk", tr, balance=True))
            out.append(V2Method(f"DICP-nodrag+bal|{tr}", DragScale(cfg, use_drag=False), "h", tr, balance=True))
            out.append(V2Method(f"DICP-nokp+bal|{tr}", DragScale(cfg, use_kp=False), "h", tr, balance=True))
        return out
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--cal-start"); ap.add_argument("--cal-end"); ap.add_argument("--test-start"); ap.add_argument("--test-end")
    ap.add_argument("--methods", required=True, help="baselines | dev | comma list of names from a set")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--alphas", default="0.10")
    ap.add_argument("--out", required=True)
    ap.add_argument("--time-only", action="store_true", help="gold: all objects in every split; DEV = first half of "
                    "the calibration window by label time, CAL = second half")
    ap.add_argument("--conf", action="store_true", help="confirmatory protocol of plan v2: --data = development rows (DEV and "
                    "CAL), --test-data = confirmatory rows; test = t_k in [2025-04-15, last label - 7 d) (per gold satellite for gold)")
    ap.add_argument("--test-data"); ap.add_argument("--gold", action="store_true")
    ap.add_argument("--hist-year", type=int, help="plan v3: per-year DEV Jan-Mar, CAL Apr-May, TEST Jun 1-Dec 24")
    ap.add_argument("--hist-bounds", default="04,06", help="plan v10: months MM,MM where DEV ends and CAL ends (TEST starts); "
                    "default 04,06 = plans v3-v9; plan v10 uses 03,05 (DEV Jan-Feb, CAL Mar-Apr, TEST May 1-Dec 24)")
    ap.add_argument("--holdout-sat", help="gold --conf: fit DEV/CAL on the other satellites, test only on this one")
    ap.add_argument("--dump-samples", action="store_true", help="write per-sample scores for cluster statistics")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    df = pd.read_csv(a.data).dropna(subset=["e_R", "e_S", "e_W", "adot_hat", "alt_km"]).reset_index(drop=True)
    if a.conf:
        PROTOCOLS["conf"] = ("2024-10-01", "2025-04-01", "2025-04-15", "2100-01-01")
    c0, c1, t0, t1 = PROTOCOLS.get(a.protocol, (a.cal_start, a.cal_end, a.test_start, a.test_end))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a) | {"windows": [c0, c1, t0, t1]}, open(out / "meta.json", "w"), indent=1)
    lab = df.t_k + df.tau
    if a.conf:   # confirmatory: dev rows (labels < 2025-04-01 by construction) + a separate untouched test file
        tdf = pd.read_csv(a.test_data).dropna(subset=["e_R", "e_S", "e_W", "adot_hat", "alt_km"]).reset_index(drop=True)
        tl = tdf.t_k + tdf.tau
        if a.gold:   # complete horizons: per satellite, t_k < last label of that satellite - 7 d
            end = tl.groupby(tdf.gold_sat).transform("max")
            tdf = tdf[(tdf.t_k < end - 7.0)]
            # gold CAL also uses confirmatory-era gold rows with t_k < 2025-04-01 and label < 2025-04-15 (plan v2)
            extra = tdf[(tdf.t_k < jd("2025-04-01")) & (tdf.t_k + tdf.tau < jd("2025-04-15"))]
            df = pd.concat([df, extra], ignore_index=True)
        else:
            tdf = tdf[tdf.t_k < tl.max() - 7.0]
        lab = df.t_k + df.tau
    objs = np.sort(df.norad.unique())
    S, U = [], []
    for seed in [int(x) for x in a.seeds.split(",")]:
        perm = np.random.default_rng(seed).permutation(objs)
        nd, nc = (int(len(objs) / 3), len(objs) - int(len(objs) / 3)) if a.conf else (int(0.2 * len(objs)), int(0.4 * len(objs)))
        dev_o, cal_o, test_o = perm[:nd], perm[nd:nd + nc], perm[nd + nc:]
        early = ((df.t_k >= jd(c0)) if c0 else True) & (lab < jd(c1))
        if a.conf:
            early_dev = lab < jd(c1)
            if a.gold:
                dev, cal = df[early_dev & (lab < jd(c0))], df[(df.t_k >= jd(c0)) & (df.t_k < jd(c1)) & (lab < jd("2025-04-15"))]
            else:
                dev, cal = df[df.norad.isin(dev_o) & early_dev], df[df.norad.isin(cal_o) & (lab >= jd(c0)) & (lab < jd(c1))]
        elif a.time_only:
            dev_o = cal_o = test_o = objs
            lo = jd(c0) if c0 else float(df.t_k.min())
            mid = 0.5 * (lo + jd(c1))
            dev, cal = df[early & (lab < mid)], df[early & (df.t_k >= mid)]
        else:
            dev, cal = df[df.norad.isin(dev_o) & early], df[df.norad.isin(cal_o) & early]
        if len(cal) > 200_000:
            cal = cal.sample(200_000, random_state=seed)
        if a.conf and a.holdout_sat:
            hs = df.gold_sat == a.holdout_sat if "gold_sat" in df else df.norad == -1
            dev, cal = dev[~dev.gold_sat.eq(a.holdout_sat)], cal[~cal.gold_sat.eq(a.holdout_sat)]
        if a.conf:
            test = tdf[(tdf.t_k >= jd(t0))].reset_index(drop=True)
            if a.holdout_sat:
                test = test[test.gold_sat == a.holdout_sat].reset_index(drop=True)
        else:
            test = df[df.norad.isin(test_o) & (df.t_k >= jd(t0)) & (df.t_k < jd(t1))].reset_index(drop=True)
        if a.hist_year:
            Y = a.hist_year
            b1, b2 = a.hist_bounds.split(",")
            dev = df[(df.t_k >= jd(f"{Y}-01-01")) & (lab < jd(f"{Y}-{b1}-01"))]
            cal = df[(df.t_k >= jd(f"{Y}-{b1}-01")) & (lab < jd(f"{Y}-{b2}-01"))]
            test = df[(df.t_k >= jd(f"{Y}-{b2}-01")) & (df.t_k < jd(f"{Y}-12-24"))].reset_index(drop=True)
        storm = test.kp_win.to_numpy() >= 5.0
        quiet = test.kp_win.to_numpy() < 4.0
        hband = np.digitize(test.tau.to_numpy(), [1.0, 3.0]); aband = np.digitize(test.alt_km.to_numpy(), [450.0, 600.0])
        names = a.methods.split(",")
        ms = method_set(names[0], cfg) if names[0] in ("baselines", "dev", "tune", "post", "learned", "v4", "robust", "sg", "msis", "cap", "uni", "sg2", "rev") else \
            [m for k in ("baselines", "dev", "tune", "post", "learned", "v4", "robust", "sg", "msis", "cap", "uni", "sg2", "rev") for m in method_set(k, cfg) if m.name in names]
        samp = None
        if a.dump_samples:
            samp = test[["norad", "t_k", "tau", "kp_win"]].copy()
            if "gold_sat" in test:
                samp["gold_sat"] = test.gold_sat.to_numpy()
        for alpha in [float(x) for x in a.alphas.split(",")]:
            for m in ms:
                m = copy.deepcopy(m)
                m.history = df[lab < jd(t1)] if m.objscale else None
                t_a = time.time(); m.fit(dev, cal, alpha); t_b = time.time(); r = m.predict(test); t_c = time.time()
                w = winkler_axes(test, r, alpha)
                cov = r["covered"]
                grp = [cov[hband == i].mean() for i in range(3)] + [cov[aband == i].mean() for i in range(3) if (aband == i).any()] \
                    + [cov[quiet].mean(), cov[(~quiet) & (~storm)].mean(), cov[storm].mean()]
                S.append(dict(seed=seed, alpha=alpha, method=m.name, n=len(test), coverage=cov.mean(),
                              worst=np.nanmin(grp), storm_cov=cov[storm].mean(), quiet_cov=cov[quiet].mean(),
                              W_S=w[:, 1].mean(), W_R=w[:, 0].mean(), W_W=w[:, 2].mean(), W_S_storm=w[storm, 1].mean(),
                              logvol=r["log_volume"].mean(), fit_s=t_b - t_a, us=1e6 * (t_c - t_b) / len(test)))
                u = pd.DataFrame({"u": test.norad.to_numpy(), "wS": w[:, 1], "wR": w[:, 0], "wW": w[:, 2],
                                  "c": cov, "lv": r["log_volume"],
                                  "wS_storm": np.where(storm, w[:, 1], np.nan), "c_storm": np.where(storm, cov, np.nan),
                                  "lv_storm": np.where(storm, r["log_volume"], np.nan)})
                u = u.groupby("u").mean().reset_index(); u["seed"], u["alpha"], u["method"] = seed, alpha, m.name
                U.append(u)
                if samp is not None and alpha == float(os.environ.get("DUMP_ALPHA", "0.10")):   # 2026-12-23: DUMP_ALPHA picks the dumped alpha (default unchanged)
                    samp[f"wS|{m.name}"] = w[:, 1].astype("float32"); samp[f"c|{m.name}"] = cov
                    samp[f"lv|{m.name}"] = r["log_volume"].astype("float32")
                    if os.environ.get("DUMP_HALF"):   # 2026-12-23: optional half-widths of all three axes (screening study)
                        for k_, ax_ in enumerate("RSW"): samp[f"h{ax_}|{m.name}"] = r["half"][:, k_].astype("float32")
                    # multiplier the box needs to just cover this sample (for matched-miss-rate comparisons)
                    ee = np.abs(test[["e_R", "e_S", "e_W"]].to_numpy())
                    samp[f"m|{m.name}"] = (r["mult"] if "mult" in r else (ee / r["half"]).max(1)).astype("float32")
                s = S[-1]
                print(f"s{seed} a={alpha:.2f} {m.name:28s} cov={s['coverage']:.3f} worst={s['worst']:.3f} "
                      f"storm={s['storm_cov']:.3f} W_S={s['W_S']/1e3:7.1f} W_S_storm={s['W_S_storm']/1e3:7.1f} "
                      f"lv={s['logvol']:.2f} ({t_c - t_a:.0f}s)", flush=True)
            if samp is not None:
                samp.to_csv(out / f"samples_seed{seed}.csv.gz", index=False)
            pd.DataFrame(S).to_csv(out / "summary.csv", index=False)
            pd.concat(U).to_csv(out / "per_unit.csv", index=False)
    print("done ->", out)


if __name__ == "__main__":
    main()
