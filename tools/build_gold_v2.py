"""Build the 12-satellite gold dataset from SpaceTrack-TimeSeries element sets + TU Graz orbits (development era).
python -I tools/build_gold_v2.py --merged /home/claude/stts_all.pkl --orbits /home/claude/gold_raw --out data/processed_v2
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.convert_stts import to_records  # noqa: E402
from src.data.tle import load_tles  # noqa: E402
from src.data.build_dataset import gold_pairs  # noqa: E402
from src.data.groops import gcrs_to_teme, read_orbit_dir  # noqa: E402
from src.data.spaceweather import SpaceWeather  # noqa: E402

GOLD = {"Swarm-1": 39452, "Swarm-2": 39451, "Swarm-3": 39453, "GRACEFO-1": 43476, "GRACEFO-2": 43477,
        "Sentinel-1A": 39634, "Sentinel-1C": 62261, "Sentinel-2A": 40697, "Sentinel-2B": 42063,
        "Sentinel-2C": 60989, "Sentinel-3A": 41335, "Sentinel-3B": 43437}

ap = argparse.ArgumentParser(); ap.add_argument("--merged"); ap.add_argument("--orbits"); ap.add_argument("--out")
ap.add_argument("--sw", default="data/raw/dicp_raw/spaceweather/SW-All.csv"); a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load(open("configs/default.yaml"))
t = pd.read_pickle(a.merged); t = t[t.Satellite_Number.isin(list(GOLD.values()))].sort_values(["Satellite_Number", "Timestamp"])
recs, errs = to_records(t, {v: "PAYLOAD" for v in GOLD.values()}, np.random.default_rng(1))
p = out / "tle_gold_v2.json"; json.dump(recs, open(p, "w"))
tl = load_tles([p]); sw = SpaceWeather.from_celestrak_csv(a.sw)
parts, log = [], {}
for sat, nid in GOLD.items():
    d = Path(a.orbits) / sat; g = tl[tl.norad == nid]
    if not d.exists() or g.empty or not any(d.glob("*.gz")):
        log[sat] = "missing"; continue
    T, P = read_orbit_dir(d)
    gp = gold_pairs(g, T, P, sw, cfg, to_teme=gcrs_to_teme); gp["gold_sat"] = sat; parts.append(gp)
    log[sat] = {"samples": int(len(gp)), "med_abs_eS_tau<6h_m": float(np.median(np.abs(gp.e_S[gp.tau < 0.25]))) if len(gp) else None}
    print(sat, log[sat], flush=True)
pd.concat(parts, ignore_index=True).to_csv(out / "gold_v2.csv.gz", index=False)
json.dump(log | {"roundtrip_max_m": float(np.max(errs))}, open(out / "gold_v2_log.json", "w"), indent=1)
