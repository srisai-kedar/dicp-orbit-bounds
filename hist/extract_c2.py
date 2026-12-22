import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa, csv, gzip, sys
ids = pa.array([44349,44351,44343,44350,44358,44353], "int32")
cols = ["norad_id","epoch","inclination","raan","eccentricity","arg_perigee","mean_anomaly","mean_motion","mean_motion_dot","bstar","intl_designator","altitude_km"]
n = 0
with gzip.open("hist/elements_c2.csv.gz", "wt", newline="") as f:
    w = csv.writer(f); w.writerow(cols)
    for y in [2021,2022,2023,2025,2026]:
        pf = pq.ParquetFile(f"tle_{y}.parquet")
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=cols); t = t.filter(pc.is_in(t["norad_id"], value_set=ids))
            d = t.to_pydict()
            for row in zip(*[d[c] for c in cols]):
                row = list(row); row[1] = row[1].strftime("%Y-%m-%dT%H:%M:%S.%f"); w.writerow(row); n += 1
        print(y, n, flush=True)
