"""Build silver and gold error datasets from the folder produced by tools/fetch_data.py.

python experiments/build_data.py --raw data/raw/dicp_raw --out data/processed
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.build_dataset import gold_pairs, silver_pairs  # noqa: E402
from src.data.groops import gcrs_to_teme, read_orbit_dir  # noqa: E402
from src.data.spaceweather import SpaceWeather  # noqa: E402
from src.data.tle import load_tles  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--min-tles", type=int, default=50)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sw = SpaceWeather.from_celestrak_csv(raw / "spaceweather/SW-All.csv")
    log = {}

    tles = load_tles(sorted((raw / "tle_silver").glob("*.json")))
    counts = tles.groupby("norad").size()
    keep = counts[counts >= a.min_tles].index
    log["silver_objects_loaded"] = int(tles.norad.nunique()); log["silver_objects_kept"] = int(len(keep))
    rng = np.random.default_rng(12345)
    parts = []
    for i, (nid, g) in enumerate(tles[tles.norad.isin(keep)].groupby("norad")):
        parts.append(silver_pairs(g, sw, cfg, rng))
        if i % 50 == 0:
            print(f"silver {i}/{len(keep)}", flush=True)
    silver = pd.concat([p for p in parts if len(p)], ignore_index=True)
    silver.to_csv(out / "silver.csv.gz", index=False)
    log["silver_samples"] = int(len(silver))

    gmap = json.loads((raw / "gold_map.json").read_text())
    gt = load_tles(sorted((raw / "tle_gold").glob("*.json")))
    gparts = []
    for sat, nid in gmap.items():
        d = raw / "gold_orbits" / sat
        g = gt[gt.norad == nid]
        if not d.exists() or g.empty:
            log[f"gold_{sat}"] = "missing"
            continue
        names = set(g.object_name.dropna())
        T, P = read_orbit_dir(d)
        gp = gold_pairs(g, T, P, sw, cfg, to_teme=gcrs_to_teme)
        gp["gold_sat"] = sat
        gparts.append(gp)
        med = float(np.median(np.abs(gp.e_S[gp.tau < 0.25]))) if len(gp) else np.nan
        log[f"gold_{sat}"] = {"norad": nid, "names": sorted(names), "samples": int(len(gp)),
                              "median_abs_along_track_tau<6h_m": med}
        print(sat, log[f"gold_{sat}"], flush=True)
    if gparts:
        pd.concat(gparts, ignore_index=True).to_csv(out / "gold.csv.gz", index=False)
    json.dump(log, open(out / "build_log.json", "w"), indent=2)
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
