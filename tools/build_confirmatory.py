"""Build the confirmatory silver set from the Hugging Face element mirror (selected objects only).

python -I tools/build_confirmatory.py --elements conf/elements.csv.gz --selected confirmatory/selected.json \
       --out data/processed_conf [--workers 2]
Elements are rebuilt with sgp4init (angles in deg, mean motion in rev/day, mean_motion_dot is the TLE first-derivative
field in rev/day^2, nddot unavailable -> 0). Silver pairs follow src/data/build_dataset.silver_pairs unchanged, with a
per-object seed (12345 + NORAD id) so objects can be processed in parallel. Objects with < 50 element sets are dropped.
"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, yaml
from sgp4.api import WGS72, Satrec, jday
from sgp4.exporter import export_tle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.build_dataset import silver_pairs  # noqa: E402
from src.data.spaceweather import SpaceWeather  # noqa: E402
from src.data.tle import load_tles  # noqa: E402

JD_1949 = 2433281.5
X = 2 * np.pi / 1440.0


def to_records(df, names, types):
    recs, bad = [], 0
    for r in df.itertuples(index=False):
        t = pd.Timestamp(r.epoch)
        jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond * 1e-6)
        s = Satrec()
        try:
            s.sgp4init(WGS72, "i", int(r.norad_id), (jd - JD_1949) + fr, float(r.bstar),
                       float(r.mean_motion_dot) * X / 1440.0, 0.0, float(r.eccentricity),
                       np.radians(r.arg_perigee), np.radians(r.inclination), np.radians(r.mean_anomaly),
                       float(r.mean_motion) * X, np.radians(r.raan))
            s.classification = "U"; s.intldesg = str(r.intl_designator)[:8]; s.elnum = 999; s.revnum = 0; s.ephtype = 0
            l1, l2 = export_tle(s)
        except Exception:
            bad += 1; continue
        recs.append({"TLE_LINE1": l1, "TLE_LINE2": l2, "OBJECT_NAME": names.get(int(r.norad_id)),
                     "OBJECT_TYPE": types.get(int(r.norad_id)), "RCS_SIZE": None})
    return recs, bad


_G = {}


def _one(nid):
    g = _G["tl"][_G["tl"].norad == nid]
    if len(g) < 50:
        return nid, None, len(g)
    return nid, silver_pairs(g, _G["sw"], _G["cfg"], np.random.default_rng(12345 + int(nid))), len(g)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--elements"); ap.add_argument("--selected"); ap.add_argument("--out")
    ap.add_argument("--sw", default="data/raw/dicp_raw/spaceweather/SW-All.csv"); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sel = json.load(open(a.selected))
    names = {c["norad"]: c["name"] for c in sel["chosen"]}; types = {c["norad"]: c["type"] for c in sel["chosen"]}
    el = pd.read_csv(a.elements).sort_values(["norad_id", "epoch"])
    recs, bad = to_records(el, names, types)
    p = out / "tle_conf.json"; json.dump(recs, open(p, "w"))
    tl = load_tles([p]); print("TLEs", len(tl), "unbuildable", bad, flush=True)
    chosen = sorted(names)
    _G.update(tl=tl, sw=SpaceWeather.from_celestrak_csv(a.sw), cfg=yaml.safe_load(open("configs/default.yaml")))
    parts, log = [], {"unbuildable_records": bad, "tles": int(len(tl)), "dropped_lt50": []}
    with Pool(a.workers) as pool:
        for i, (nid, df, n) in enumerate(pool.imap_unordered(_one, chosen, chunksize=4)):
            if df is None:
                log["dropped_lt50"].append([int(nid), int(n)])
            elif len(df):
                parts.append(df)
            if i % 50 == 0:
                print(f"silver {i}/{len(chosen)}", flush=True)
    s = pd.concat(parts, ignore_index=True).sort_values(["norad", "t_pred"] if "t_pred" in parts[0] else ["norad"])
    s.to_csv(out / "silver_conf.csv.gz", index=False)
    log.update(samples=int(len(s)), objects=int(s.norad.nunique()))
    json.dump(log, open(out / "build_log.json", "w"), indent=1); print(log)
