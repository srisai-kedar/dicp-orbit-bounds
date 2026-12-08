"""Confirmatory gold set: HF-mirror element sets of the 12 gold satellites vs TU Graz orbits (2025-03-25 onward).
python -I tools/build_gold_conf.py --elements conf_elements.csv.gz --orbits /home/claude/gold_conf --out data/processed_conf
"""
import argparse, json, sys
from pathlib import Path
import pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_confirmatory import to_records  # noqa: E402
from src.data.build_dataset import gold_pairs  # noqa: E402
from src.data.groops import gcrs_to_teme, read_orbit_dir  # noqa: E402
from src.data.spaceweather import SpaceWeather  # noqa: E402
from src.data.tle import load_tles  # noqa: E402

import os as _os
GOLD = json.loads(_os.environ["GOLD_SATS"]) if "GOLD_SATS" in _os.environ else {"Swarm-1": 39452, "Swarm-2": 39451, "Swarm-3": 39453, "GRACEFO-1": 43476, "GRACEFO-2": 43477,
        "Sentinel-1A": 39634, "Sentinel-1C": 62261, "Sentinel-2A": 40697, "Sentinel-2B": 42063,
        "Sentinel-2C": 60989, "Sentinel-3A": 41335, "Sentinel-3B": 43437}
ap = argparse.ArgumentParser(); ap.add_argument("--elements"); ap.add_argument("--orbits"); ap.add_argument("--out")
ap.add_argument("--sw", default="data/raw/dicp_raw/spaceweather/SW-All.csv"); a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load(open("configs/default.yaml"))
el = pd.read_csv(a.elements); el = el[el.norad_id.isin(list(GOLD.values()))].sort_values(["norad_id", "epoch"])
recs, bad = to_records(el, {}, {v: "PAYLOAD" for v in GOLD.values()})
p = out / ("tle_" + _os.environ.get("GOLD_OUT", "gold_conf.csv.gz").split(".")[0] + ".json"); json.dump(recs, open(p, "w"))
tl = load_tles([p]); sw = SpaceWeather.from_celestrak_csv(a.sw)
parts, log = [], {"unbuildable": bad}
for sat, nid in GOLD.items():
    d = Path(a.orbits) / sat; g = tl[tl.norad == nid]
    if not d.exists() or g.empty:
        log[sat] = "missing"; continue
    T, P = read_orbit_dir(d)
    gp = gold_pairs(g, T, P, sw, cfg, to_teme=gcrs_to_teme); gp["gold_sat"] = sat; parts.append(gp)
    log[sat] = {"tles": int(len(g)), "samples": int(len(gp)),
                "med_abs_eS_tau<6h_m": float(abs(gp.e_S[gp.tau < 0.25]).median()) if len(gp) else None}
    print(sat, log[sat], flush=True)
pd.concat(parts, ignore_index=True).to_csv(out / _os.environ.get("GOLD_OUT", "gold_conf.csv.gz"), index=False)
json.dump(log, open(out / (_os.environ.get("GOLD_OUT", "gold_conf.csv.gz").split(".")[0] + "_log.json"), "w"), indent=1)
