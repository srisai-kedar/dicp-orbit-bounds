# Plan v9 build and run (written before any test-8 result). Orbits: tools/thin_noaa.py -> /home/claude/raw_v9/{PQ-,GO-,CN-}*/
set -e
cd /home/claude/dicp
export INTERP_LOCAL_GAP=1
rm -rf /home/claude/gold_v9
python3 -I tools/map_noaa.py data/raw/elements_v9.csv.gz data/raw/satcat.csv /home/claude/raw_v9 /home/claude/gold_v9 "^GNOMES" 2025,2026 PQ- confirmatory/v9_map_planetiq.json
python3 -I tools/map_noaa.py data/raw/elements_v9.csv.gz data/raw/satcat.csv /home/claude/raw_v9 /home/claude/gold_v9 "CICERO" 2021 GO- confirmatory/v9_map_geoopt.json
python3 -I tools/map_noaa.py data/raw/elements_v9.csv.gz data/raw/satcat.csv /home/claude/raw_v9 /home/claude/gold_v9 "^C/NOFS" 2011 CN- confirmatory/v9_map_cnofs.json
S=$(python3 -c "
import json,glob;d={}
for f in glob.glob('confirmatory/v9_map_*.json'):
    for v in json.load(open(f)).values():
        if v.get('mapped'): d[f'SP-{v[\"norad\"]}']=v['norad']
print(json.dumps(d))")
echo "$S"
mkdir -p data/processed_v9
GOLD_SATS="$S" GOLD_OUT=gold_v9.csv.gz python3 -I tools/build_gold_hist.py --elements data/raw/elements_v9.csv.gz --orbits /home/claude/gold_v9 --out data/processed_v9
python3 -I tools/truth_qc.py data/processed_v9/tle_gold_v9.json /home/claude/gold_v9 "$S" data/processed_v9/truth_qc_v9.csv
python3 -I tools/apply_truth_qc.py data/processed_v9/gold_v9.csv.gz data/processed_v9/truth_qc_v9.csv data/processed_v9/gold_v9_qc.csv.gz
sha256sum data/processed_v9/gold_v9.csv.gz data/processed_v9/gold_v9_qc.csv.gz >> confirmatory/v9_inputs_sha256.txt
M="DICP+bal|r500hdk+sg,DICP+bal|r500hdk+sg+cap90,KpLookup+bal|rolling+sg,Lookup+bal|static+sg,KpLookup+bal|r500hdk+sg,KpLookup+bal|rolling,Lookup+bal|static,DecLookup+bal|rolling,MSISLookup+bal|rolling+sg,RKpLookup+bal|rolling,RLookup+bal|static,DICP-nodrag+bal|static,DICP+bal|static"
for V in v9_qc v9_noqc; do
D=data/processed_v9/gold_v9_qc.csv.gz; [ $V = v9_noqc ] && D=data/processed_v9/gold_v9.csv.gz
for Y in 2011 2021 2025 2026; do
python3 -I experiments/run_v2.py --data $D --hist-year $Y --protocol dev_P --time-only --methods "$M" --seeds 0 --alphas 0.10 --dump-samples --out results/$V/$Y > results/${V}_$Y.log 2>&1 || echo "run failed $V $Y"
done
python3 -I -c "
import pandas as pd; d=pd.read_csv('$D',usecols=['gold_sat','t_k','alt_km']); m=pd.to_datetime(d.t_k-2440587.5,unit='D').dt.month
d[m>=6].groupby('gold_sat').alt_km.mean().rename('alt').rename_axis('sat').to_csv('results/$V/sat_alt.csv')"
done
python3 -I evaluation/v9_analysis.py results/v9_qc
python3 -I evaluation/v9_analysis.py results/v9_qc --cap
python3 -I evaluation/v9_analysis.py results/v9_noqc > results/v9_noqc_summary.txt
python3 -I evaluation/false_alerts.py
