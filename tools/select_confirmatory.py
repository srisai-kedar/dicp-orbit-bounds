"""Frozen confirmatory object selection + extraction (plan v2, confirmatory_data.object_selection).

python3 tools/select_confirmatory.py --satcat satcat.csv --parquet tle_2025.parquet tle_2026.parquet --out conf
Needs pyarrow + numpy only. Writes:
  conf/manifest.json      sha256 of every input, counts, selection summary
  conf/selected.json      chosen objects (+ gold), with type, band, decay date
  conf/elements.csv.gz    all element sets of the chosen objects with epoch >= 2025-03-25
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow as _pa
import datetime as _dt


def _ts(y, m, d):  # tz-aware UTC scalar (bug fix: strptime returned tz-naive)
    return _pa.scalar(_dt.datetime(y, m, d, tzinfo=_dt.timezone.utc), type=_pa.timestamp('us', tz='UTC'))

import pyarrow.parquet as pq

CONSTELLATIONS = re.compile(r"STARLINK|ONEWEB|KUIPER|IRIDIUM|ORBCOMM|GLOBALSTAR|QIANFAN|G60|GUOWANG|FLOCK|LEMUR|"
                            r"SPACEBEE|YAOGAN|JILIN|SKYSAT|SWARM|GRACE|SENTINEL|TIANQI|HONGYAN|ICEYE|CAPELLA|"
                            r"UMBRA|LYNK|ASTROCAST|SATELLOGIC|NUSAT", re.I)
GOLD = {"Swarm-1": 39452, "Swarm-2": 39451, "Swarm-3": 39453, "GRACEFO-1": 43476, "GRACEFO-2": 43477,
        "Sentinel-1A": 39634, "Sentinel-1C": 62261, "Sentinel-2A": 40697, "Sentinel-2B": 42063,
        "Sentinel-2C": 60989, "Sentinel-3A": 41335, "Sentinel-3B": 43437}
TYPES = {"PAY": "PAYLOAD", "R/B": "ROCKET BODY", "DEB": "DEBRIS"}
QUOTA = [("ROCKET BODY", 80), ("DEBRIS", 70), ("PAYLOAD", 50)]
MU, RE = 398600.4418, 6378.137


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--satcat", required=True)
    ap.add_argument("--parquet", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = {"inputs": {Path(p).name: sha(p) for p in [a.satcat] + a.parquet}}

    sat = {}
    with open(a.satcat, newline="") as f:
        for r in csv.DictReader(f):
            try:
                nid = int(r["NORAD_CAT_ID"])
            except ValueError:
                continue
            sat[nid] = r

    # element sets in the selection window 2025-04-01..2025-04-14
    cols = ["norad_id", "epoch", "mean_motion", "eccentricity"]
    win_n, win_e = {}, {}
    for p in a.parquet:
        t = pq.read_table(p, columns=cols)
        m = pc.and_(pc.greater_equal(t["epoch"], _ts(2025, 4, 1)),
                    pc.less(t["epoch"], _ts(2025, 4, 15)))
        t = t.filter(m)
        ids = t["norad_id"].to_numpy(); mm = t["mean_motion"].to_numpy(); ee = t["eccentricity"].to_numpy()
        for i, n, e in zip(ids, mm, ee):
            win_n.setdefault(int(i), []).append(float(n)); win_e.setdefault(int(i), []).append(float(e))

    cand = []
    for nid, ns in win_n.items():
        r = sat.get(nid)
        if r is None or r["OBJECT_TYPE"] not in TYPES:
            continue
        if not r["LAUNCH_DATE"] or r["LAUNCH_DATE"] > "2025-03-01":
            continue
        if r["DECAY_DATE"] and r["DECAY_DATE"] < "2025-04-15":
            continue
        if CONSTELLATIONS.search(r["OBJECT_NAME"] or ""):
            continue
        n_med, e_med = float(np.median(ns)), float(np.median(win_e[nid]))
        if not (14.0 <= n_med <= 16.4) or e_med >= 0.01:
            continue
        n_rad_s = n_med * 2 * np.pi / 86400.0
        alt = (MU / n_rad_s ** 2) ** (1 / 3) - RE
        band = "<450" if alt < 450 else "450-600" if alt < 600 else "600-900" if alt < 900 else None
        if band:
            cand.append({"norad": nid, "name": r["OBJECT_NAME"], "type": TYPES[r["OBJECT_TYPE"]], "band": band,
                         "alt_km": round(alt, 1), "decay": r["DECAY_DATE"] or None})
    cand.sort(key=lambda c: c["norad"])
    rng = random.Random(2027)
    chosen = []
    for band in ("<450", "450-600", "600-900"):
        pick = []
        for ty, q in QUOTA:
            ids = [c for c in cand if c["band"] == band and c["type"] == ty]
            rng.shuffle(ids); pick += ids[:q]
        for ty, _ in QUOTA:
            rest = [c for c in cand if c["band"] == band and c["type"] == ty and c not in pick]
            rng.shuffle(rest); pick += rest[: max(0, 200 - len(pick))]
        chosen += pick[:200]
    keep = sorted({c["norad"] for c in chosen} | set(GOLD.values()))
    json.dump({"chosen": chosen, "gold": GOLD}, open(out / "selected.json", "w"), indent=1)

    allc = ["norad_id", "epoch", "inclination", "raan", "eccentricity", "arg_perigee", "mean_anomaly", "mean_motion",
            "mean_motion_dot", "bstar", "intl_designator"]
    n_rows = 0
    last_epoch = None
    with gzip.open(out / "elements.csv.gz", "wt") as f:
        w = csv.writer(f); w.writerow(allc)
        for p in a.parquet:
            pf = pq.ParquetFile(p)
            for g in range(pf.num_row_groups):  # stream row groups (memory-safe; same filter)
                t = pf.read_row_group(g, columns=allc)
                t = t.filter(pc.and_(pc.is_in(t["norad_id"], value_set=__import__("pyarrow").array(keep, "int32")),
                                     pc.greater_equal(t["epoch"], _ts(2025, 3, 25))))
                d = t.to_pydict()
                for row in zip(*[d[c] for c in allc]):
                    row = list(row); row[1] = row[1].strftime("%Y-%m-%dT%H:%M:%S.%f")
                    w.writerow(row); n_rows += 1
                    last_epoch = max(last_epoch or row[1], row[1])
    man.update({"candidates": len(cand), "chosen": len(chosen),
                "chosen_reentered_in_window": sum(1 for c in chosen if c["decay"]),
                "by_band_type": {f"{b}|{t}": sum(1 for c in chosen if c["band"] == b and c["type"] == t)
                                 for b in ("<450", "450-600", "600-900") for t in ("ROCKET BODY", "DEBRIS", "PAYLOAD")},
                "element_rows": n_rows, "last_epoch": last_epoch, "elements_sha256": sha(out / "elements.csv.gz")})
    json.dump(man, open(out / "manifest.json", "w"), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
