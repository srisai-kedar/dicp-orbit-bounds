"""Fetch the TLEs for pre-registered test 9 (plan v10, calendar year 2024) from Space-Track. Standard library only.

Run it on your own computer, in this folder:   python fetch_spacetrack_v10.py
It asks for your Space-Track username and password (you type them; nothing is stored or sent anywhere else).
Output: ./dicp_v10_tle/ (gp_history JSON files + manifest_sha256.json). Claude takes the files from there.
Query: gp_history, EPOCH 2023-12-01 -- 2025-01-10, for the 119 NORAD ids listed in confirmatory/v10_norad_ids.csv
(Spire LEMUR-2 payloads alive in 2024, COSMIC-2/FORMOSAT 7-1..6, TerraSAR-X, TanDEM-X, MetOp-B, PAZ, KOMPSAT-5),
20 ids per request, 3.5 s apart (well under the 30/min and 300/h limits).
"""
import getpass, hashlib, http.cookiejar, json, time, urllib.parse, urllib.request
from pathlib import Path

BASE = "https://www.space-track.org"
OUT = Path("dicp_v10_tle")
EPOCH = "2023-12-01--2025-01-10"
IDS = [44343, 44349, 44350, 44351, 44353, 44358, 39227, 38771, 43215, 40932, 40933, 40934, 40935, 41873, 42781, 42837, 42838, 42839, 42840, 42841, 42842, 42845, 43182, 43183, 43184, 43185, 43882, 43883, 43884, 43885, 43886, 43887, 43888, 43889, 44396, 44402, 44403, 44405, 44407, 44409, 44411, 44413, 44855, 44860, 44861, 44863, 46298, 46299, 46500, 46501, 46502, 46503, 46908, 46909, 46910, 46911, 47450, 47493, 47511, 47529, 47538, 48269, 48273, 48885, 48923, 48927, 48929, 51021, 51022, 51036, 51054, 51058, 52732, 52733, 52736, 52740, 52769, 55013, 55014, 55017, 55037, 55038, 55088, 56182, 56187, 56206, 56970, 56974, 56977, 57390, 57391, 58259, 58260, 58263, 58267, 58332, 58333, 58335, 58336, 58337, 58340, 58697, 58899, 58900, 58902, 58903, 59115, 59116, 59146, 59147, 60471, 60533, 60536, 60576, 60577, 60578, 60579, 36605, 31698]


def opener():
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))


def login(op):
    user = input("Space-Track username (email): ").strip()
    pw = getpass.getpass("Space-Track password (not shown): ")
    r = op.open(BASE + "/ajaxauth/login", data=urllib.parse.urlencode({"identity": user, "password": pw}).encode(),
                timeout=120).read().decode()
    if "Failed" in r:
        raise SystemExit("Login failed - check username/password.")
    print("Logged in.")


def get(op, path, tries=4):
    for k in range(tries):
        try:
            return op.open(BASE + path, timeout=600).read()
        except Exception as e:
            print("  retry", k + 1, e); time.sleep(30 * (k + 1))
    raise SystemExit("Failed: " + path)


def main():
    OUT.mkdir(exist_ok=True)
    op = opener(); login(op)
    chunks = [IDS[i:i + 20] for i in range(0, len(IDS), 20)]
    for i, ch in enumerate(chunks):
        f = OUT / f"gp_history_{i:03d}.json"
        if f.exists():
            continue
        q = (f"/basicspacedata/query/class/gp_history/NORAD_CAT_ID/{','.join(map(str, ch))}/EPOCH/{EPOCH}/"
             "orderby/NORAD_CAT_ID,EPOCH/format/json")
        data = get(op, q); f.write_bytes(data)
        print(f"chunk {i + 1}/{len(chunks)}: {len(data) / 1e6:.1f} MB"); time.sleep(3.5)
    man = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("gp_history_*.json"))}
    (OUT / "manifest_sha256.json").write_text(json.dumps(man, indent=1))
    print("Done. Folder:", OUT.resolve())


if __name__ == "__main__":
    main()
