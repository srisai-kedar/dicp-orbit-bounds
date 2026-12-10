# Plan v8 build and run (written before any test-7 result). Orbits: tools/thin_spire.py -> /home/claude/spire_raw/SPID-*/
set -e
cd /home/claude/dicp
export INTERP_LOCAL_GAP=1
python3 -I tools/map_spire.py data/raw/elements_v8.csv.gz data/raw/satcat.csv /home/claude/spire_raw /home/claude/gold_v8
S=$(python3 -c "import json;m=json.load(open('confirmatory/spire_norad_map.json'));print(json.dumps({f'SP-{v[\"norad\"]}':v['norad'] for v in m.values() if v.get('mapped')}))")
mkdir -p data/processed_v8
GOLD_SATS="$S" GOLD_OUT=gold_v8.csv.gz python3 -I tools/build_gold_hist.py --elements data/raw/elements_v8.csv.gz --orbits /home/claude/gold_v8 --out data/processed_v8
python3 -I tools/truth_qc.py data/processed_v8/tle_gold_v8.json /home/claude/gold_v8 "$S" data/processed_v8/truth_qc_v8.csv
python3 -I tools/apply_truth_qc.py data/processed_v8/gold_v8.csv.gz data/processed_v8/truth_qc_v8.csv data/processed_v8/gold_v8_qc.csv.gz
sha256sum data/processed_v8/gold_v8.csv.gz data/processed_v8/gold_v8_qc.csv.gz >> confirmatory/v8_inputs_sha256.txt
M="DICP+bal|r500hdk+sg,KpLookup+bal|rolling+sg,Lookup+bal|static+sg,KpLookup+bal|r500hdk+sg,DICP+bal|r500hdk,KpLookup+bal|rolling,Lookup+bal|static,KpLookup+bal|r500hdk,DecLookup+bal|rolling,DICP-nodrag+bal|static,DICP+bal|static,RKpLookup+bal|rolling,RLookup+bal|static,RKpLookup+bal|r500hdk"
for V in v8_qc v8_noqc; do
D=data/processed_v8/gold_v8_qc.csv.gz; [ $V = v8_noqc ] && D=data/processed_v8/gold_v8.csv.gz
for Y in 2022 2023 2025 2026; do
python3 -I experiments/run_v2.py --data $D --hist-year $Y --protocol dev_P --time-only --methods "$M" --seeds 0 --alphas 0.10 --dump-samples --out results/$V/$Y > results/${V}_$Y.log 2>&1 || echo "run failed $V $Y"
done
python3 -I -c "
import pandas as pd; d=pd.read_csv('$D',usecols=['gold_sat','t_k','alt_km']); m=pd.to_datetime(d.t_k-2440587.5,unit='D').dt.month
d[m>=6].groupby('gold_sat').alt_km.mean().rename('alt').rename_axis('sat').to_csv('results/$V/sat_alt.csv')"
done
python3 -I evaluation/v8_analysis.py results/v8_qc
python3 -I evaluation/false_alerts.py
