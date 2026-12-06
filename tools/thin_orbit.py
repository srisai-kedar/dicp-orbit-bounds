"""Download one TU Graz reduced-dynamic orbit day and thin it to 60 s.

Usage: python -I thin_orbit.py <sat> <YYYY-MM-DD> <out_root>
Writes <out_root>/<sat>/<sat>_<date>.csv.gz with columns mjd_gps,x_m,y_m,z_m
(the format src/data/groops.py reads). Skips files already present.
"""
import gzip, io, os, sys, urllib.request

BASE = "https://ftp.tugraz.at/pub/ITSG/satelliteOrbitProducts/operational"


def main(sat, day, root):
    out = os.path.join(root, sat, f"{sat}_{day}.csv.gz")
    if os.path.exists(out):
        return "skip"
    url = f"{BASE}/{sat}/reducedDynamicOrbit/{day[:4]}/{sat}_reducedDynamicOrbit_{day}.txt.gz"
    try:
        raw = urllib.request.urlopen(url, timeout=120).read()
    except Exception as e:  # missing day or network error: logged, not fatal
        return f"fail {e}"
    rows = []
    for line in io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(raw)), encoding="ascii"):
        p = line.split()
        if len(p) < 4 or line.startswith(("#", "groops")):
            continue
        try:
            mjd = float(p[0])
        except ValueError:
            continue
        sec = round((mjd - int(mjd)) * 86400.0)
        if sec % 60 == 0:
            rows.append(f"{p[0]},{p[1]},{p[2]},{p[3]}")
    if len(rows) < 1000:
        return f"fail short {len(rows)}"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with gzip.open(tmp, "wt") as f:
        f.write("mjd_gps,x_m,y_m,z_m\n" + "\n".join(rows) + "\n")
    os.replace(tmp, out)
    return "ok"


if __name__ == "__main__":
    print(sys.argv[1], sys.argv[2], main(*sys.argv[1:4]), flush=True)
