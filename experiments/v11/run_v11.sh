#!/bin/bash
# Plan v11 (test 10) build and run (amendment N1 spacecraft-years). Orbits: /home/claude/raw_v11/<mission>_<year>/
set -e
cd /home/claude/dicp
export INTERP_LOCAL_GAP=1
R=/home/claude/raw_v11; G=/home/claude/gold_v11; rm -rf $G; mkdir -p $G data/processed_v11
python3 - <<'P'
import pandas as pd
U = '/mnt/user-data/uploads/IEEE SPACE - SGP/hist/'
ids = {31698, 36605, 38771, 44349, 44351, 44343, 44350, 44358, 44353}
fs = [U + 'elements_v4.csv.gz', U + 'elements_hist.csv.gz', U + 'el_v10_2023.csv.gz', U + 'el_v10_2024.csv.gz', U + 'el_v10_2025.csv.gz', U + 'elements_c2.csv.gz']
d = pd.concat([pd.read_csv(f) for f in fs]); d = d[d.norad_id.isin(ids)]
keep = ((d.norad_id.isin([31698, 36605]) & (((d.epoch >= '2016-12-01') & (d.epoch < '2018-01-11')) | ((d.epoch >= '2023-01-01') & (d.epoch < '2024-01-11')) | ((d.epoch >= '2024-12-01') & (d.epoch < '2026-01-11'))))
        | ((d.norad_id == 38771) & (d.epoch >= '2024-12-01') & (d.epoch < '2026-01-11'))
        | (d.norad_id.isin([44349, 44351, 44343, 44350, 44358, 44353]) & (d.epoch >= '2025-12-01')))
d = d[keep].drop_duplicates(['norad_id', 'epoch']).sort_values(['norad_id', 'epoch'])
d.to_csv('data/raw/elements_v11.csv.gz', index=False); print(len(d), 'elements', d.groupby('norad_id').size().to_dict())
P
sha256sum data/raw/elements_v11.csv.gz > confirmatory/v11_inputs_sha256.txt
mkdir -p $R/cosmic2_all; cp -r $R/cosmic2_2026/* $R/cosmic2_all/ 2>/dev/null || true
python3 -I tools/map_noaa.py data/raw/elements_v11.csv.gz data/raw/satcat.csv $R/cosmic2_all $G "^FORMOSAT 7-[1-6]$" 2026 C2- confirmatory/v11_map_cosmic2.json
for p in "tsx TSX- 31698" "tdx TDX- 36605" "metopb MB- 38771"; do set -- $p
  for d in $R/$1_*/$2*; do [ -d "$d" ] || continue; mkdir -p $G/SP-$3; for f in $d/*.csv.gz; do b=$(basename $f); cp $f $G/SP-$3/SP-$3_${b##*_}; done; done
done
S=$(python3 -c "
import json,glob,os;d={}
for v in json.load(open('confirmatory/v11_map_cosmic2.json')).values():
    if v.get('mapped'): d[f'SP-{v[\"norad\"]}']=v['norad']
for n in (31698,36605,38771):
    if os.path.isdir(f'/home/claude/gold_v11/SP-{n}'): d[f'SP-{n}']=n
print(json.dumps(d))")
echo "$S"
GOLD_SATS="$S" GOLD_OUT=gold_v11.csv.gz python3 -I tools/build_gold_hist.py --elements data/raw/elements_v11.csv.gz --orbits $G --out data/processed_v11
python3 -I tools/truth_qc.py data/processed_v11/tle_gold_v11.json $G "$S" data/processed_v11/truth_qc_v11.csv
python3 -I tools/apply_truth_qc.py data/processed_v11/gold_v11.csv.gz data/processed_v11/truth_qc_v11.csv data/processed_v11/gold_v11_qc.csv.gz
sha256sum data/processed_v11/gold_v11.csv.gz data/processed_v11/gold_v11_qc.csv.gz >> confirmatory/v11_inputs_sha256.txt
M="KpLookup+bal|rolling+sgF,KpLookup+bal|rolling+sg,DecLookup+bal|rolling+sgF,DecLookup+bal|rolling+sg,KpLookup+bal|rolling,DecLookup+bal|rolling,Lookup+bal|static+sg,KpLookup+bal|aci,DICP+bal|r500hdk+sg"
for V in v11_qc v11_noqc; do
  D=data/processed_v11/gold_v11_qc.csv.gz; [ $V = v11_noqc ] && D=data/processed_v11/gold_v11.csv.gz
  for Y in 2017 2023 2025 2026; do
    python3 -I experiments/run_v2.py --data $D --hist-year $Y --protocol dev_P --time-only --methods "$M" --seeds 0 --alphas 0.10 --dump-samples --out results/$V/$Y > results/${V}_$Y.log 2>&1 || echo "run failed $V $Y"
  done
  python3 -I evaluation/v11_analysis.py results/$V > /dev/null
done
echo V11DONE
