#!/bin/bash
# Plan v10 (test 9, 2024) build and run, written before any 2024 TLE was available. Orbits: /home/claude/raw_v10/<mission>/
set -e
cd /home/claude/dicp
export INTERP_LOCAL_GAP=1
R=/home/claude/raw_v10; G=/home/claude/gold_v10; rm -rf $G; mkdir -p $G data/processed_v10
# amendment L1: elements from the public mirror (hist/extract_v10y.py on tle_2023/2024/2025.parquet), 2023-12-01..2025-01-10
sha256sum data/raw/elements_v10.csv.gz > confirmatory/v10_inputs_sha256.txt
python3 -I tools/map_noaa.py data/raw/elements_v10.csv.gz data/raw/satcat.csv $R/spire $G "^LEMUR-2" 2024 SP- confirmatory/v10_map_spire.json
python3 -I tools/map_noaa.py data/raw/elements_v10.csv.gz data/raw/satcat.csv $R/cosmic2 $G "^FORMOSAT 7-[1-6]$" 2024 C2- confirmatory/v10_map_cosmic2.json
# single-spacecraft missions: NORAD ids fixed in plan v10
for p in "tsx TSX- 31698" "tdx TDX- 36605" "metopb MB- 38771" "paz PZ- 43215" "kompsat5 K5- 39227"; do set -- $p
  for d in $R/$1/$2*; do [ -d "$d" ] || continue; mkdir -p $G/SP-$3; for f in $d/*.csv.gz; do b=$(basename $f); cp $f $G/SP-$3/SP-$3_${b##*_}; done; done
done
S=$(python3 -c "
import json,glob,os;d={}
for f in glob.glob('confirmatory/v10_map_*.json'):
    for v in json.load(open(f)).values():
        if v.get('mapped'): d[f'SP-{v[\"norad\"]}']=v['norad']
for n in (31698,36605,38771,43215,39227):
    if os.path.isdir(f'/home/claude/gold_v10/SP-{n}'): d[f'SP-{n}']=n
print(json.dumps(d))")
echo "$S"
GOLD_SATS="$S" GOLD_OUT=gold_v10.csv.gz python3 -I tools/build_gold_hist.py --elements data/raw/elements_v10.csv.gz --orbits $G --out data/processed_v10
python3 -I tools/truth_qc.py data/processed_v10/tle_gold_v10.json $G "$S" data/processed_v10/truth_qc_v10.csv
python3 -I tools/apply_truth_qc.py data/processed_v10/gold_v10.csv.gz data/processed_v10/truth_qc_v10.csv data/processed_v10/gold_v10_qc.csv.gz
sha256sum data/processed_v10/gold_v10.csv.gz data/processed_v10/gold_v10_qc.csv.gz >> confirmatory/v10_inputs_sha256.txt
M="DecLookup+bal|rolling+sg,DICP+bal|r500hdk+sg,KpLookup+bal|rolling+sg,Lookup+bal|static+sg,KpLookup+bal|r500hdk+sg,DICP-nokp+bal|r500hdk+sg,DecLookup+bal|r500hdk+sg,DICP+bal|r500hdk,KpLookup+bal|rolling,Lookup+bal|static,KpLookup+bal|r500hdk,DecLookup+bal|rolling"
for V in v10_qc v10_noqc; do
D=data/processed_v10/gold_v10_qc.csv.gz; [ $V = v10_noqc ] && D=data/processed_v10/gold_v10.csv.gz
python3 -I experiments/run_v2.py --data $D --hist-year 2024 --hist-bounds 03,05 --protocol dev_P --time-only --methods "$M" --seeds 0 --alphas 0.10 --dump-samples --out results/$V/2024 > results/${V}_2024.log 2>&1 || echo "run failed $V"
done
python3 -I evaluation/v10_analysis.py results/v10_qc data/processed_v10/gold_v10_qc.csv.gz > /dev/null
python3 -I evaluation/v10_analysis.py results/v10_noqc data/processed_v10/gold_v10.csv.gz > /dev/null
echo V10DONE
