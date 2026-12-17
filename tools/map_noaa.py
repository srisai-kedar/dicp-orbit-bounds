"""Plan v8 rule: map each Spire SP3 id to a NORAD id per year: nearest SGP4 position (TLE epoch closest in time) among
LEMUR-2 SATCAT objects alive in that year, at the id's first orbit epoch of the year; mapped only if nearest < 50 km and
second nearest > 2x farther; silver-test NORAD ids excluded. Lays orbit files out as <out>/SP-<norad>/ for the gold builder.
usage: map_spire.py elements.csv.gz satcat.csv orbits_src out [NAME_REGEX YEARS SRC_PREFIX MAPFILE]"""
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_confirmatory import to_records  # noqa: E402
from src.data.groops import gcrs_to_teme, read_orbit_dir  # noqa: E402
from sgp4.api import Satrec, WGS72  # noqa: E402
el = pd.read_csv(sys.argv[1]); sc = pd.read_csv(sys.argv[2]); src = Path(sys.argv[3]); out = Path(sys.argv[4]); log = {}
silver = {int(o["norad"]) for o in json.load(open("confirmatory/selected.json"))["chosen"]}
recs, _ = to_records(el.sort_values(["norad_id", "epoch"]), {}, {})
sat = {}
for r in recs:
    s = Satrec.twoline2rv(r["TLE_LINE1"], r["TLE_LINE2"], WGS72); sat.setdefault(s.satnum, []).append(s)
NAMERX = sys.argv[5] if len(sys.argv) > 5 else "^LEMUR-2"
YEARS = [int(y) for y in sys.argv[6].split(",")] if len(sys.argv) > 6 else [2022, 2023, 2025, 2026]
SRCP = sys.argv[7] if len(sys.argv) > 7 else "SPID-"
MAPF = sys.argv[8] if len(sys.argv) > 8 else "confirmatory/spire_norad_map.json"
lem = sc[sc.OBJECT_NAME.str.contains(NAMERX, na=False, regex=True)]
for y in YEARS:
    alive = set(lem[(lem.LAUNCH_DATE < f"{y}-12-31") & (lem.DECAY_DATE.isna() | (lem.DECAY_DATE >= f"{y}-01-01"))].NORAD_CAT_ID.astype(int))
    for d in sorted(src.glob(SRCP + "*")):
        fs = sorted(d.glob(f"*_{y}-*.csv.gz"))
        if not fs:
            continue
        tmp = out / "_tmp"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True); shutil.copy(fs[0], tmp)
        T, P = read_orbit_dir(tmp); P = gcrs_to_teme(T[:1], P[:1])[0] / 1e3
        dist = {}
        for nid in alive & set(sat):
            s = min(sat[nid], key=lambda x: abs(x.jdsatepoch + x.jdsatepochF - T[0]))
            if abs(s.jdsatepoch + s.jdsatepochF - T[0]) > 5: continue
            e, p, v = s.sgp4(T[0], 0.0); dist[nid] = float(np.linalg.norm(np.array(p) - P)) if e == 0 else 1e9
        if len(dist) < 1:
            log[f"{y}|{d.name}"] = {"status": "no candidates"}; continue
        o = sorted(dist, key=dist.get); nid, d1 = o[0], dist[o[0]]; d2 = dist[o[1]] if len(o) > 1 else float("inf")   # one candidate (C/NOFS): distance test only
        ok = d1 < 50 and d2 > 2 * d1 and nid not in silver
        log[f"{y}|{d.name}"] = {"norad": int(nid), "km": round(d1, 2), "second_km": (round(d2, 1) if d2 < 1e12 else None), "mapped": bool(ok),
                                "reason": "" if ok else ("silver" if nid in silver else "distance")}
        if not ok:
            continue
        dst = out / f"SP-{nid}"; dst.mkdir(parents=True, exist_ok=True)
        for f in d.glob(f"*_{y}-*.csv.gz"):
            shutil.copy(f, dst / f.name.replace(d.name, f"SP-{nid}"))
shutil.rmtree(out / "_tmp", ignore_errors=True)
json.dump(log, open(MAPF, "w"), indent=1)
m = [v for v in log.values() if v.get("mapped")]
print(f"ids-years {len(log)}, mapped {len(m)}, spacecraft {len({v['norad'] for v in m})}")
