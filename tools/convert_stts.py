"""Convert SpaceTrack-TimeSeries (Figshare 10.6084/m9.figshare.29067764.v1) element records
into the raw layout experiments/build_data.py expects.

The dataset stores Space-Track element sets as numbers (angles in rad, mean motion in rad/min,
ndot/nddot in SGP4 internal units, epoch as UTC timestamp). We rebuild each record with
sgp4init and export it as a standard TLE, then check the rebuilt TLE propagates to the same
position as the sgp4init object (round-trip check, logged).

Object selection follows configs/analysis_plan.yaml (amendment A1): near-circular LEO,
no large constellations, full-period coverage, stratified by altitude band, rocket bodies
and debris prioritised. Deterministic (seed 2027).

python -I tools/convert_stts.py --merged stts_all.pkl --out data/raw/dicp_raw
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sgp4.api import WGS72, Satrec, jday
from sgp4.exporter import export_tle

MU_KM = 398600.4418
R_E_KM = 6378.137
JD_1949 = 2433281.5  # 1949-12-31 00:00 UTC
CONSTELLATIONS = ("STARLINK|ONEWEB|KUIPER|IRIDIUM|ORBCOMM|GLOBALSTAR|QIANFAN|G60|GUOWANG|FLOCK|LEMUR|"
                  "SPACEBEE|YAOGAN|JILIN|SKYSAT|SWARM|GRACE|SENTINEL|TIANQI|HONGYAN|ICEYE|CAPELLA|UMBRA|"
                  "LYNK|ASTROCAST|SATELLOGIC|NUSAT")
GOLD = {"Swarm-1": 39452, "Swarm-2": 39451, "Swarm-3": 39453, "GRACEFO-1": 43476, "GRACEFO-2": 43477,
        "Sentinel-3A": 41335}
BANDS = [0, 450, 600, 900]
LABELS = ["<450", "450-600", "600-900"]
TYPE_QUOTA = {"RB": 60, "DEB": 50, "PAY": 40}   # first pass per band, then top-up in this order


def satrec_from_row(r) -> Satrec:
    s = Satrec()
    t = r.Timestamp
    jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond * 1e-6)
    s.sgp4init(WGS72, "i", int(r.Satellite_Number), (jd - JD_1949) + fr, float(r.BSTAR_Drag_Term),
               float(r.First_Derivative_of_Mean_Motion), float(r.Second_Derivative_of_Mean_Motion),
               float(r.Eccentricity), float(r.Argument_of_Perigee), float(r.Inclination),
               float(r.Mean_Anomaly), float(r.Mean_Motion), float(r.Right_Ascension_of_Node))
    s.classification = "U"
    d = r.International_Designator
    s.intldesg = str(d).replace("-", "")[:8] if isinstance(d, str) else ""
    s.elnum = int(r.Element_Number) % 10000 if pd.notna(r.Element_Number) else 999
    s.revnum = int(r.Revolution_Number_at_Epoch) % 100000 if pd.notna(r.Revolution_Number_at_Epoch) else 0
    s.ephtype = 0
    return s


def to_records(df: pd.DataFrame, typ: dict, rng: np.random.Generator, check_n: int = 200):
    recs, errs = [], []
    check_idx = set(rng.choice(len(df), size=min(check_n, len(df)), replace=False).tolist())
    for i, r in enumerate(df.itertuples(index=False)):
        try:
            s = satrec_from_row(r)
            l1, l2 = export_tle(s)
        except Exception:
            continue
        if i in check_idx:  # round trip: rebuilt TLE vs sgp4init object at +1 day
            s2 = Satrec.twoline2rv(l1, l2, WGS72)
            e1, p1, _ = s.sgp4(s.jdsatepoch + 1.0, s.jdsatepochF)
            e2, p2, _ = s2.sgp4(s.jdsatepoch + 1.0, s.jdsatepochF)
            if e1 == 0 and e2 == 0:
                errs.append(float(np.linalg.norm(np.subtract(p1, p2))) * 1e3)
        recs.append({"TLE_LINE1": l1, "TLE_LINE2": l2, "OBJECT_NAME": r.Satellite_Name,
                     "OBJECT_TYPE": typ.get(int(r.Satellite_Number)), "RCS_SIZE": None})
    return recs, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-band", type=int, default=150)
    ap.add_argument("--min-tles", type=int, default=250)
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(2027)
    t = pd.read_pickle(a.merged)
    t = t[t.Satellite_Number < 100000]
    t["alt"] = (MU_KM / (t.Mean_Motion / 60.0) ** 2) ** (1 / 3) - R_E_KM
    t["rev"] = t.Mean_Motion * 1440 / (2 * np.pi)
    g = t.groupby("Satellite_Number").agg(name=("Satellite_Name", "last"), N=("Timestamp", "size"),
                                          t0=("Timestamp", "min"), t1=("Timestamp", "max"),
                                          rev=("rev", "median"), ecc=("Eccentricity", "median"),
                                          alt=("alt", "median"))
    c = g[g.rev.between(14.0, 16.2) & (g.ecc < 0.01) & (g.t0 < "2024-05-05") & (g.t1 > "2025-03-01")
          & (g.N >= a.min_tles) & ~g.name.str.upper().str.contains(CONSTELLATIONS, na=False)].copy()
    c["typ"] = np.where(c.name.str.contains("R/B"), "RB", np.where(c.name.str.contains("DEB"), "DEB", "PAY"))
    c["band"] = pd.cut(c.alt, BANDS, labels=LABELS)
    chosen = []
    for b in LABELS:
        cb = c[c.band == b]
        pick = []
        for ty, q in TYPE_QUOTA.items():
            ids = sorted(cb.index[cb.typ == ty]); rng.shuffle(ids); pick += ids[:q]
        for ty in TYPE_QUOTA:  # top-up
            rest = [i for i in sorted(cb.index[cb.typ == ty]) if i not in pick]; rng.shuffle(rest)
            pick += rest[: max(0, a.per_band - len(pick))]
        chosen += pick[: a.per_band]
    sel = c.loc[chosen]
    typ = {int(k): {"RB": "ROCKET BODY", "DEB": "DEBRIS", "PAY": "PAYLOAD"}[v] for k, v in sel.typ.items()}

    (out / "tle_silver").mkdir(parents=True, exist_ok=True)
    (out / "tle_gold").mkdir(parents=True, exist_ok=True)
    recs, errs = to_records(t[t.Satellite_Number.isin(chosen)].sort_values(["Satellite_Number", "Timestamp"]), typ, rng)
    json.dump(recs, open(out / "tle_silver" / "stts_selected.json", "w"))
    grecs, gerrs = to_records(t[t.Satellite_Number.isin(list(GOLD.values()))].sort_values(
        ["Satellite_Number", "Timestamp"]), {v: "PAYLOAD" for v in GOLD.values()}, rng)
    json.dump(grecs, open(out / "tle_gold" / "stts_gold.json", "w"))
    json.dump(GOLD, open(out / "gold_map.json", "w"), indent=1)
    sel.reset_index().to_csv(out / "selected_objects.csv", index=False)
    log = {"source": "SpaceTrack-TimeSeries, Figshare 10.6084/m9.figshare.29067764.v1 (TLE/full_data)",
           "candidates_by_band_type": {f"{b}|{ty}": int(n) for (b, ty), n in c.groupby(["band", "typ"], observed=True).size().items()},
           "selected_by_band_type": {f"{b}|{ty}": int(n) for (b, ty), n in sel.groupby(["band", "typ"], observed=True).size().items()},
           "silver_tles": len(recs), "gold_tles": len(grecs),
           "roundtrip_pos_diff_m_at_1d": {"n": len(errs + gerrs), "max": float(np.max(errs + gerrs)),
                                          "median": float(np.median(errs + gerrs))}}
    json.dump(log, open(out / "convert_log.json", "w"), indent=1)
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
