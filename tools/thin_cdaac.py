"""Plan v7: one day of UCAR CDAAC postProc precise orbits (leoOrb SP3, ITRF/IGS20, GPS time) for a single-spacecraft
mission (kompsat5, paz); same merge and ITRS -> GCRS conversion as tools/thin_cosmic2.py. Writes
<out>/<NAME>/<NAME>_<date>.csv.gz (mjd_gps,x_m,y_m,z_m). usage: thin_cdaac.py MISSION NAME YYYY-MM-DD OUTDIR"""
import gzip, io, sys, tarfile, urllib.request, datetime as dt
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.groops import gps_minus_utc  # noqa: E402


def mjd(y, mo, d, h, mi, s):
    return (dt.datetime(y, mo, d, h, mi) - dt.datetime(1858, 11, 17)).total_seconds() / 86400 + s / 86400


def main(mission, name, day, out):
    d = dt.date.fromisoformat(day); doy = d.timetuple().tm_yday
    url = f"https://data.cosmic.ucar.edu/gnss-ro/{mission}/postProc/level1b/{d.year}/{doy:03d}/leoOrb_postProc_{d.year}_{doy:03d}.tar.gz"
    try:
        raw = urllib.request.urlopen(url, timeout=120).read()
    except Exception as e:
        print(day, "fail", str(e)[:60]); return
    sats = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            sid = name                          # single spacecraft per mission
            t = None
            for line in tf.extractfile(m).read().decode().splitlines():
                if line.startswith("*  "):
                    p = line.split(); t = mjd(int(p[1]), int(p[2]), int(p[3]), int(p[4]), int(p[5]), float(p[6]))
                elif line.startswith("P") and t is not None:
                    p = line.split(); xyz = [float(p[1]), float(p[2]), float(p[3])]
                    if abs(xyz[0]) < 1e5:
                        sats.setdefault(sid, {})[round(t * 86400)] = xyz   # exact epoch (bug fix: no rounding to the minute)
    if not sats:
        print(day, "fail empty"); return
    from astropy import units as u
    from astropy.coordinates import GCRS, ITRS, CartesianRepresentation
    from astropy.time import Time
    for sid, rec in sats.items():
        k = np.array(sorted(rec)); T = k / 86400.0
        T = T[(T >= mjd(d.year, d.month, d.day, 0, 0, 0)) & (T < mjd(d.year, d.month, d.day, 0, 0, 0) + 1)]
        if len(T) < 600:  # need most of the day
            continue
        P = np.array([rec[int(round(x * 86400))] for x in T]) * 1e3
        tu = Time(T - gps_minus_utc(T), format="mjd", scale="utc")
        it = ITRS(CartesianRepresentation(P[:, 0] * u.m, P[:, 1] * u.m, P[:, 2] * u.m), obstime=tu)
        g = it.transform_to(GCRS(obstime=tu)).cartesian
        o = Path(out) / sid; o.mkdir(parents=True, exist_ok=True)
        with gzip.open(o / f"{sid}_{day}.csv.gz", "wt") as f:
            f.write("mjd_gps,x_m,y_m,z_m\n")
            for a, x, y, z in zip(T, g.x.to_value(u.m), g.y.to_value(u.m), g.z.to_value(u.m)):
                f.write(f"{a:.12f},{x:.3f},{y:.3f},{z:.3f}\n")
    print(day, "ok", len(sats))


if __name__ == "__main__":
    main(*sys.argv[1:5])
