"""Plan v10: Space-Track gp_history JSON files -> element CSV in the public-mirror layout used by all earlier tests
(norad_id, epoch, inclination, raan, eccentricity, arg_perigee, mean_anomaly, mean_motion, mean_motion_dot, bstar,
intl_designator, altitude_km). Duplicate (norad, epoch) rows keep the latest GP_ID. usage: gp_to_elements.py DIR OUT.csv.gz"""
import glob, json, sys
import pandas as pd
rows = []
for f in sorted(glob.glob(sys.argv[1] + "/gp_history_*.json")):
    rows += json.load(open(f))
d = pd.DataFrame(rows)
R = 6378.137
o = pd.DataFrame({"norad_id": d.NORAD_CAT_ID.astype(int), "epoch": d.EPOCH, "inclination": d.INCLINATION.astype(float),
                  "raan": d.RA_OF_ASC_NODE.astype(float), "eccentricity": d.ECCENTRICITY.astype(float),
                  "arg_perigee": d.ARG_OF_PERICENTER.astype(float), "mean_anomaly": d.MEAN_ANOMALY.astype(float),
                  "mean_motion": d.MEAN_MOTION.astype(float), "mean_motion_dot": d.MEAN_MOTION_DOT.astype(float),
                  "bstar": d.BSTAR.astype(float),
                  "intl_designator": d.OBJECT_ID.fillna("").str.replace(r"^\d\d(\d\d)-", r"\1", regex=True),
                  "altitude_km": d.SEMIMAJOR_AXIS.astype(float) - R, "gp_id": d.GP_ID.astype(int)})
o = o.sort_values(["norad_id", "epoch", "gp_id"]).drop_duplicates(["norad_id", "epoch"], keep="last").drop(columns="gp_id")
o.to_csv(sys.argv[2], index=False)
print(len(rows), "records ->", len(o), "elements,", o.norad_id.nunique(), "objects")
