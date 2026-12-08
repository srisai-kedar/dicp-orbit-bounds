"""Plan v6 rule: map each SP3 spacecraft id to a NORAD id per year (nearest SGP4 position at that id's first January orbit epoch)
and lay the orbit files out as <out>/<NAME>/ for the gold builder. usage: map_cosmic2.py elements.csv.gz gold_c2 out"""
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_confirmatory import to_records  # noqa: E402
from src.data.groops import gcrs_to_teme, read_orbit_dir  # noqa: E402
from sgp4.api import Satrec, WGS72  # noqa: E402
NAMES = {44349: "FORMOSAT7-1", 44351: "FORMOSAT7-2", 44343: "FORMOSAT7-3", 44350: "FORMOSAT7-4", 44358: "FORMOSAT7-5", 44353: "FORMOSAT7-6"}
el = pd.read_csv(sys.argv[1]); src = Path(sys.argv[2]); out = Path(sys.argv[3]); log = {}
recs, _ = to_records(el.sort_values(["norad_id", "epoch"]), {}, {})
sat = {}
for r in recs:
    s = Satrec.twoline2rv(r["TLE_LINE1"], r["TLE_LINE2"], WGS72); sat.setdefault(s.satnum, []).append(s)
for y in [2021, 2022, 2023, 2025]:
    for d in sorted(src.glob("C2-*")):
        fs = sorted(d.glob(f"*_{y}-01-*.csv.gz"))
        if not fs:
            continue
        tmp = out / "_tmp"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True); shutil.copy(fs[0], tmp)
        T, P = read_orbit_dir(tmp); P = gcrs_to_teme(T[:1], P[:1])[0] / 1e3
        dist = {}
        for nid, ss in sat.items():
            s = min(ss, key=lambda x: abs(x.jdsatepoch + x.jdsatepochF - T[0]))
            e, p, v = s.sgp4(T[0], 0.0); dist[nid] = float(np.linalg.norm(np.array(p) - P)) if e == 0 else 1e9
        nid = min(dist, key=dist.get); log[f"{y}|{d.name}"] = {"norad": nid, "km": round(dist[nid], 2), "second_km": round(sorted(dist.values())[1], 1)}
        dst = out / NAMES[nid]; dst.mkdir(parents=True, exist_ok=True)
        for f in d.glob(f"*_{y}-*.csv.gz"):
            shutil.copy(f, dst / f.name.replace(d.name, NAMES[nid]))
shutil.rmtree(out / "_tmp", ignore_errors=True)
json.dump(log, open(out / "sp3_norad_map.json", "w"), indent=1); print(json.dumps(log, indent=1))
