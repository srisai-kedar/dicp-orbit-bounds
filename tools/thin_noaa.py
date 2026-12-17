"""Plan v9 (any CDAAC mission path, e.g. planetiq/noaa/nrt, geoopt/noaa/nrt, cnofs/postProc; usage: thin_noaa.py PATH PREFIX YYYY-MM-DD OUTDIR). From plan v8 (Spire NRT; identical to tools/thin_cosmic2.py except URL and names). Download one day of COSMIC-2 NRT precise orbits (UCAR CDAAC leoOrb SP3, ITRF/IGS08, GPS time), merge the arcs per
spacecraft, convert ITRS -> GCRS with astropy, and write <out>/C2-<id>/C2-<id>_<date>.csv.gz in the TU Graz thinned
format (mjd_gps,x_m,y_m,z_m; 60 s). usage: thin_cosmic2.py YYYY-MM-DD OUTDIR"""
import gzip, io, sys, tarfile, urllib.request, datetime as dt
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.groops import gps_minus_utc  # noqa: E402


def mjd(y, mo, d, h, mi, s):
    return (dt.datetime(y, mo, d, h, mi) - dt.datetime(1858, 11, 17)).total_seconds() / 86400 + s / 86400


def main(path, prefix, day, out):
    d = dt.date.fromisoformat(day); doy = d.timetuple().tm_yday
    url = f"https://data.cosmic.ucar.edu/gnss-ro/{path}/level1b/{d.year}/{doy:03d}/leoOrb_{path.rstrip("/").split("/")[-1]}_{d.year}_{doy:03d}.tar.gz"
    try:
        raw = urllib.request.urlopen(url, timeout=120).read()
    except Exception as e:
        print(day, "fail", str(e)[:60]); return
    sats = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            sid = m.name.split(".")[2]          # leoOrb_YYYY.DDD.SSS.AA_...
            t = None; arc = {}
            for line in tf.extractfile(m).read().decode().splitlines():
                if line.startswith("*  "):
                    p = line.split(); t = mjd(int(p[1]), int(p[2]), int(p[3]), int(p[4]), int(p[5]), float(p[6]))
                elif line.startswith("P") and t is not None:
                    try:
                        xyz = [float(line[4:18]), float(line[18:32]), float(line[32:46])]   # amendment J1: SP3 fixed-width fields
                    except ValueError:   # amendment K1: an unparseable position line invalidates its arc (arc sanity rule)
                        arc = None; break
                    if abs(xyz[0]) < 1e5:
                        arc[round(t * 86400)] = xyz   # exact epoch (bug fix: no rounding to the minute)
            # plan v9 arc sanity rule (pre-specified): keep an arc only if every epoch is 150-1500 km above a 6378.137 km
            # sphere and every step of <= 120 s implies a speed of 6.5-8.5 km/s; otherwise drop the whole arc
            if arc:   # None when an unparseable line invalidated the arc (K1)
                kk = np.array(sorted(arc)); X = np.array([arc[x] for x in kk]); r = np.linalg.norm(X, axis=1) - 6378.137
                dts = np.diff(kk); v = np.linalg.norm(np.diff(X, axis=0), axis=1) / np.maximum(dts, 1)
                ok = (r.min() > 150) and (r.max() < 1500) and np.all((dts > 120) | ((v > 6.5) & (v < 8.5)))
                if ok:
                    sats.setdefault(sid, {}).update(arc)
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
        o = Path(out) / f"{prefix}{sid}"; o.mkdir(parents=True, exist_ok=True)
        with gzip.open(o / f"{prefix}{sid}_{day}.csv.gz", "wt") as f:
            f.write("mjd_gps,x_m,y_m,z_m\n")
            for a, x, y, z in zip(T, g.x.to_value(u.m), g.y.to_value(u.m), g.z.to_value(u.m)):
                f.write(f"{a:.12f},{x:.3f},{y:.3f},{z:.3f}\n")
    print(day, "ok", len(sats))


if __name__ == "__main__":
    main(*sys.argv[1:5])
