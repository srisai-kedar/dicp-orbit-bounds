"""Fetch the CONFIRMATORY TLE data (pre-registered plan v2) from Space-Track. Standard library only.

Run on your own computer:   python fetch_spacetrack_v2.py
It asks for your Space-Track username and password (typed by you; nothing is stored or sent anywhere else).
Output folder: ./dicp_confirmatory/ (zip it or leave it in the shared folder; Claude takes it from there).

Selection rule (frozen in configs/analysis_plan_v2.yaml):
  1. SATCAT: OBJECT_TYPE in {PAYLOAD, ROCKET BODY, DEBRIS}; PERIOD 88.0-103.0 min (about 14.0-16.4 rev/day);
     PERIGEE >= 150 km and APOGEE <= 1300 km; (APOGEE - PERIGEE) / (2 a) < 0.01;
     LAUNCH <= 2025-03-01; DECAY empty or DECAY >= 2025-04-15  (=> objects that RE-ENTERED in the window are kept);
     names matching the constellation list below are excluded.
  2. Altitude band by mean altitude (<450, 450-600, 600-900 km); objects above 900 km are dropped.
  3. Within each band: random sample with seed 2027 of up to 80 rocket bodies, 70 debris, 50 payloads, topped up in
     that order to 200 objects per band (600 total).
  4. Plus the 12 gold satellites.
  5. gp_history EPOCH 2025-03-25 -- 2026-11-01 for all selected objects (20 IDs per request, 3.5 s apart,
     well under the 30/min and 300/h limits).
"""
from __future__ import annotations

import getpass
import hashlib
import http.cookiejar
import json
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://www.space-track.org"
OUT = Path("dicp_confirmatory")
EPOCH = "2025-03-25--2026-11-01"
CONSTELLATIONS = re.compile(r"STARLINK|ONEWEB|KUIPER|IRIDIUM|ORBCOMM|GLOBALSTAR|QIANFAN|G60|GUOWANG|FLOCK|LEMUR|"
                            r"SPACEBEE|YAOGAN|JILIN|SKYSAT|SWARM|GRACE|SENTINEL|TIANQI|HONGYAN|ICEYE|CAPELLA|"
                            r"UMBRA|LYNK|ASTROCAST|SATELLOGIC|NUSAT", re.I)
GOLD = {"Swarm-1": 39452, "Swarm-2": 39451, "Swarm-3": 39453, "GRACEFO-1": 43476, "GRACEFO-2": 43477,
        "Sentinel-1A": 39634, "Sentinel-1C": 62261, "Sentinel-2A": 40697, "Sentinel-2B": 42063,
        "Sentinel-2C": 60989, "Sentinel-3A": 41335, "Sentinel-3B": 43437}
QUOTA = [("ROCKET BODY", 80), ("DEBRIS", 70), ("PAYLOAD", 50)]
R_E = 6378.137


def opener():
    cj = http.cookiejar.CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))


def login(op):
    user = input("Space-Track username (email): ").strip()
    pw = getpass.getpass("Space-Track password (not shown): ")
    data = urllib.parse.urlencode({"identity": user, "password": pw}).encode()
    r = op.open(BASE + "/ajaxauth/login", data=data, timeout=120).read().decode()
    if "Failed" in r:
        raise SystemExit("Login failed - check username/password.")
    print("Logged in.")


def get(op, path, tries=4):
    for k in range(tries):
        try:
            return op.open(BASE + path, timeout=600).read()
        except Exception as e:  # transient errors: back off
            print("  retry", k + 1, e)
            time.sleep(30 * (k + 1))
    raise SystemExit("Failed: " + path)


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "tle").mkdir(exist_ok=True)
    op = opener()
    login(op)
    sel_path = OUT / "selected_objects.json"
    if not sel_path.exists():
        q = ("/basicspacedata/query/class/satcat/OBJECT_TYPE/PAYLOAD,ROCKET%20BODY,DEBRIS/PERIOD/88.0--103.0/"
             "PERIGEE/%3E150/APOGEE/%3C1300/LAUNCH/%3C2025-03-02/orderby/NORAD_CAT_ID/format/json")
        cat = json.loads(get(op, q))
        (OUT / "satcat_raw.json").write_text(json.dumps(cat))
        cand = []
        for r in cat:
            try:
                apo, per = float(r["APOGEE"]), float(r["PERIGEE"])
            except (TypeError, ValueError):
                continue
            a = R_E + 0.5 * (apo + per)
            if (apo - per) / (2 * a) >= 0.01 or CONSTELLATIONS.search(r.get("SATNAME") or ""):
                continue
            dec = r.get("DECAY")
            if dec and dec < "2025-04-15":
                continue
            alt = 0.5 * (apo + per)
            band = "<450" if alt < 450 else "450-600" if alt < 600 else "600-900" if alt < 900 else None
            if band:
                cand.append({"norad": int(r["NORAD_CAT_ID"]), "name": r.get("SATNAME"), "type": r["OBJECT_TYPE"],
                             "band": band, "alt": alt, "decay": dec})
        rng = random.Random(2027)
        chosen = []
        for band in ("<450", "450-600", "600-900"):
            pick = []
            for ty, qn in QUOTA:
                ids = sorted([c for c in cand if c["band"] == band and c["type"] == ty], key=lambda c: c["norad"])
                rng.shuffle(ids); pick += ids[:qn]
            for ty, _ in QUOTA:
                rest = sorted([c for c in cand if c["band"] == band and c["type"] == ty and c not in pick],
                              key=lambda c: c["norad"])
                rng.shuffle(rest); pick += rest[: max(0, 200 - len(pick))]
            chosen += pick[:200]
        sel_path.write_text(json.dumps({"candidates": len(cand), "chosen": chosen, "gold": GOLD}, indent=1))
        print(f"{len(cand)} candidates, {len(chosen)} chosen, "
              f"{sum(1 for c in chosen if c['decay'])} of them re-entered in the window")
    sel = json.loads(sel_path.read_text())
    ids = sorted({c["norad"] for c in sel["chosen"]} | set(GOLD.values()))
    chunks = [ids[i:i + 20] for i in range(0, len(ids), 20)]
    for i, ch in enumerate(chunks):
        f = OUT / "tle" / f"gp_history_{i:03d}.json"
        if f.exists():
            continue
        q = (f"/basicspacedata/query/class/gp_history/NORAD_CAT_ID/{','.join(map(str, ch))}/EPOCH/{EPOCH}/"
             "orderby/NORAD_CAT_ID,EPOCH/format/json")
        data = get(op, q)
        f.write_bytes(data)
        print(f"chunk {i + 1}/{len(chunks)}: {len(data) / 1e6:.1f} MB")
        time.sleep(3.5)
    man = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((OUT / "tle").glob("*.json"))}
    (OUT / "manifest_sha256.json").write_text(json.dumps(man, indent=1))
    print("Done. Folder:", OUT.resolve())


if __name__ == "__main__":
    main()
