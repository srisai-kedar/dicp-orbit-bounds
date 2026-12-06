#!/usr/bin/env python3
"""Download the raw data for the DI-CP study. RUN THIS ON YOUR OWN COMPUTER (not in the cloud workspace).

Requires only the Python 3.9+ standard library.

What it fetches
  1. Space-Track (free account; YOU type the credentials - they are never stored or printed):
       - a stratified list of LEO objects (rocket bodies, large debris, payloads; mega-constellations excluded)
       - their full TLE history 2023-01-01 .. 2025-07-07 (gp_history)
       - TLE history of the precise-orbit (gold) satellites
  2. CelesTrak SW-All.csv (Kp, Ap, F10.7) - public.
  3. TU Graz ITSG reduced-dynamic orbits (public, no registration), thinned to 60 s to keep files small.

Usage
  python fetch_data.py --out dicp_raw            # everything
  python fetch_data.py --out dicp_raw --skip-gold
  Credentials: set SPACETRACK_USER / SPACETRACK_PASS in your shell, or you will be prompted.

Then upload the whole output folder (or connect it to the Claude desktop app with "Add folder").
"""
from __future__ import annotations

import argparse
import getpass
import gzip
import http.cookiejar
import io
import json
import os
import random
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

ST = "https://www.space-track.org"
SW_URL = "https://celestrak.org/SpaceData/SW-All.csv"
TUG = "https://ftp.tugraz.at/pub/ITSG/satelliteOrbitProducts/operational"

START, END = "2023-01-01", "2025-07-07"

# Precise-orbit satellites available at TU Graz -> NORAD id (verified against OBJECT_NAME after download)
GOLD = {
    "Swarm-1": 39452,      # SWARM A
    "Swarm-2": 39451,      # SWARM B
    "Swarm-3": 39453,      # SWARM C
    "GRACEFO-1": 43476,
    "GRACEFO-2": 43477,
    "TerraSAR-X": 31698,
    "TanDEM-X": 36605,
    "Sentinel-3A": 41335,
}

EXCLUDE_NAMES = ("STARLINK", "ONEWEB", "KUIPER", "QIANFAN", "GUOWANG", "LEMUR", "FLOCK", "SPIRE",
                 "ISS", "CSS", "TIANHE", "WENTIAN", "MENGTIAN", "HULIANWANG", "YAOGAN", "IRIDIUM", "ORBCOMM",
                 "GLOBALSTAR", "SKYSAT", "ICEYE", "CAPELLA")

FIELDS = "NORAD_CAT_ID,OBJECT_NAME,OBJECT_TYPE,RCS_SIZE,EPOCH,TLE_LINE1,TLE_LINE2"


class SpaceTrack:
    def __init__(self):
        self.cj = http.cookiejar.CookieJar()
        self.op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cj))
        self.last = 0.0

    def login(self):
        user = os.environ.get("SPACETRACK_USER") or input("Space-Track username (email): ")
        pw = os.environ.get("SPACETRACK_PASS") or getpass.getpass("Space-Track password: ")
        data = urllib.parse.urlencode({"identity": user, "password": pw}).encode()
        r = self.op.open(ST + "/ajaxauth/login", data, timeout=60).read().decode()
        if "Failed" in r:
            sys.exit("Space-Track login failed.")
        print("Space-Track login OK")

    def get(self, path):
        # Space-Track limits: < 30 requests/min and < 300/hour
        wait = 3.0 - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        url = ST + "/basicspacedata/query/" + urllib.parse.quote(path, safe="/,<>-:")
        for attempt in range(4):
            try:
                r = self.op.open(url, timeout=600).read()
                self.last = time.time()
                return json.loads(r)
            except Exception as e:  # noqa: BLE001
                print("  retry", attempt + 1, e)
                time.sleep(20 * (attempt + 1))
        raise RuntimeError("Space-Track request failed: " + url)


def select_objects(st, per_band, seed):
    q = ("class/gp/EPOCH/>now-10/MEAN_MOTION/14.0--16.2/ECCENTRICITY/<0.01/RCS_SIZE/LARGE/"
         "orderby/NORAD_CAT_ID asc/format/json")
    cat = st.get(q)
    mu = 398600.4418
    bands = {"<450": [], "450-600": [], "600-900": []}
    for r in cat:
        name = (r.get("OBJECT_NAME") or "").upper()
        if any(x in name for x in EXCLUDE_NAMES):
            continue
        if r.get("OBJECT_TYPE") not in ("ROCKET BODY", "DEBRIS", "PAYLOAD"):
            continue
        n = float(r["MEAN_MOTION"]) * 2 * 3.141592653589793 / 86400
        alt = (mu / n ** 2) ** (1 / 3) - 6378.137
        key = "<450" if alt < 450 else "450-600" if alt < 600 else "600-900" if alt < 900 else None
        if key:
            bands[key].append((int(r["NORAD_CAT_ID"]), r.get("OBJECT_TYPE"), round(alt, 1), name))
    rnd = random.Random(seed)
    chosen = []
    for k, lst in bands.items():
        # prefer non-manoeuvring objects: rocket bodies and debris first, then payloads
        rb = [x for x in lst if x[1] != "PAYLOAD"]
        pl = [x for x in lst if x[1] == "PAYLOAD"]
        rnd.shuffle(rb); rnd.shuffle(pl)
        pick = (rb + pl)[:per_band]
        print(f"  band {k}: {len(lst)} candidates, {len(pick)} selected")
        chosen += pick
    return chosen


def fetch_history(st, ids, out_dir, chunk=20):
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(ids), chunk):
        part = ids[i:i + chunk]
        f = out_dir / f"gp_history_{i // chunk:03d}.json"
        if f.exists():
            continue
        q = (f"class/gp_history/NORAD_CAT_ID/{','.join(map(str, part))}/EPOCH/{START}--{END}/"
             f"orderby/NORAD_CAT_ID asc,EPOCH asc/predicates/{FIELDS}/format/json")
        recs = st.get(q)
        f.write_text(json.dumps(recs))
        print(f"  {f.name}: {len(recs)} TLEs for {len(part)} objects")


def fetch_sw(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    data = urllib.request.urlopen(SW_URL, timeout=120).read()
    (out_dir / "SW-All.csv").write_bytes(data)
    print("  SW-All.csv", len(data), "bytes")


def fetch_gold(out_dir, sats, thin_s=60):
    d0, d1 = date.fromisoformat(START), date.fromisoformat(END)
    for sat in sats:
        sd = out_dir / sat
        sd.mkdir(parents=True, exist_ok=True)
        d = d0
        n_ok = n_miss = 0
        while d <= d1:
            fn = f"{sat}_reducedDynamicOrbit_{d.isoformat()}.txt.gz"
            dst = sd / fn.replace(".txt.gz", f"_{thin_s}s.csv.gz")
            if not dst.exists():
                url = f"{TUG}/{sat}/reducedDynamicOrbit/{d.year}/{fn}"
                try:
                    raw = gzip.decompress(urllib.request.urlopen(url, timeout=120).read()).decode()
                    rows = []
                    for line in raw.splitlines():
                        p = line.split()
                        if len(p) < 4:
                            continue
                        try:
                            mjd = float(p[0]); x, y, z = float(p[1]), float(p[2]), float(p[3])
                        except ValueError:
                            continue
                        sec = round((mjd % 1) * 86400.0, 3)
                        if abs(sec / thin_s - round(sec / thin_s)) < 1e-3:
                            rows.append(f"{p[0]},{p[1]},{p[2]},{p[3]}")
                    buf = io.BytesIO()
                    with gzip.GzipFile(fileobj=buf, mode="wb") as g:
                        g.write(("mjd_gps,x_m,y_m,z_m\n" + "\n".join(rows)).encode())
                    dst.write_bytes(buf.getvalue())
                    n_ok += 1
                except Exception:  # noqa: BLE001
                    n_miss += 1
            d += timedelta(days=1)
        print(f"  {sat}: {n_ok} new days, {n_miss} unavailable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dicp_raw")
    ap.add_argument("--per-band", type=int, default=150)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--skip-gold", action="store_true")
    ap.add_argument("--skip-tle", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    print("[1/3] CelesTrak space weather")
    fetch_sw(out / "spaceweather")

    if not args.skip_tle:
        print("[2/3] Space-Track TLE histories")
        st = SpaceTrack(); st.login()
        objs = select_objects(st, args.per_band, args.seed)
        (out / "selected_objects.json").write_text(json.dumps(objs, indent=1))
        fetch_history(st, [o[0] for o in objs], out / "tle_silver")
        fetch_history(st, list(GOLD.values()), out / "tle_gold", chunk=10)
        (out / "gold_map.json").write_text(json.dumps(GOLD, indent=1))

    if not args.skip_gold:
        print("[3/3] TU Graz precise orbits (thinned to 60 s)")
        fetch_gold(out / "gold_orbits", list(GOLD))
    print("Done. Upload or connect the folder:", out.resolve())


if __name__ == "__main__":
    main()
