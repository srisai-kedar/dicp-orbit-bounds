import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa, csv, gzip, sys
# plan v10 (test 9): same extraction as extract_v9y.py, restricted to confirmatory/v10_norad_ids.csv
y = int(sys.argv[1]); ids = pa.array([int(x) for x in open("hist/v10_ids.txt").read().split(",")], "int32")
src = sys.argv[2] if len(sys.argv) > 2 else f"tle_{y}.parquet"
cols = ["norad_id","epoch","inclination","raan","eccentricity","arg_perigee","mean_anomaly","mean_motion","mean_motion_dot","bstar","intl_designator","altitude_km"]
n = 0
with gzip.open(f"hist/el_v10_{y}.csv.gz", "wt", newline="") as f:
    w = csv.writer(f); w.writerow(cols)
    pf = pq.ParquetFile(src)
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=cols); t = t.filter(pc.is_in(t["norad_id"], value_set=ids))
        d = t.to_pydict()
        for row in zip(*[d[c] for c in cols]):
            row = list(row); row[1] = row[1].strftime("%Y-%m-%dT%H:%M:%S.%f"); w.writerow(row); n += 1
print(y, n, flush=True)
