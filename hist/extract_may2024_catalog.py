# Post hoc (2026-12-23, review finding 5): every catalogue element set with epoch 2024-05-05..2024-05-20 and mean motion
# 13.5-16.0 rev/day (roughly 250-1000 km), from the public mirror's tle_2024.parquet, for an illustrative screening study.
import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa, sys
cols = ["norad_id","epoch","inclination","raan","eccentricity","arg_perigee","mean_anomaly","mean_motion","mean_motion_dot","bstar","intl_designator","altitude_km"]
pf = pq.ParquetFile(sys.argv[1]); parts = []
lo, hi = pa.scalar(pa.array(["2024-05-05"]).cast(pa.timestamp("us"))[0]), None
for g in range(pf.num_row_groups):
    t = pf.read_row_group(g, columns=cols)
    ep = t["epoch"]
    m = pc.and_(pc.and_(pc.greater_equal(ep, pa.scalar(__import__("datetime").datetime(2024,5,5), ep.type)), pc.less(ep, pa.scalar(__import__("datetime").datetime(2024,5,20), ep.type))),
                pc.and_(pc.greater_equal(t["mean_motion"], 13.5), pc.less_equal(t["mean_motion"], 16.0)))
    t = t.filter(m)
    if t.num_rows: parts.append(t)
T = pa.concat_tables(parts); import pyarrow.csv as pcsv
d = T.to_pandas(); d["epoch"] = d.epoch.dt.strftime("%Y-%m-%dT%H:%M:%S.%f"); d.to_csv("hist/catalog_may2024.csv.gz", index=False)
print(len(d), d.norad_id.nunique())
