#!/bin/bash
# Post hoc (2026-12-23, review finding 12): every dataset rebuilt with maneuver windows KEPT (MANEUVER_SIGMA=1e9),
# same orbits, elements, truth QC lists and runner as the registered analyses; main methods only. Usage: maneuver_all.sh PART
# PART a = tests 1,2,3,6,9 ; PART b = tests 4,5,7,8,10. Not confirmatory: the registered results keep the maneuver filter.
cd /home/claude/dicp
export INTERP_LOCAL_GAP=1 MANEUVER_SIGMA=1e9
O=data/processed_mk; mkdir -p $O results/mk
U="/mnt/user-data/uploads/IEEE SPACE - SGP/hist"
M="KpLookup+bal|rolling+sg,KpLookup+bal|rolling,DecLookup+bal|rolling+sg,DecLookup+bal|rolling,Lookup+bal|static+sg,Lookup+bal|static,DICP+bal|r500hdk+sg,KpLookup+bal|r500hdk+sg,KpLookup+bal|rolling+sgF,DecLookup+bal|rolling+sgF"
run(){ python3 -I experiments/run_v2.py "$@" --methods "$M" --seeds 0 --alphas 0.10 --dump-samples > /dev/null 2>&1 || echo "FAIL $*"; }
HIST='{"CHAMP": 26405, "GRACE-1": 27391, "GRACE-2": 27392, "MetOp-B": 38771, "TanDEM-X": 36605, "TerraSAR-X": 31698}'
V5='{"GRACEFO-1": 43476, "GRACEFO-2": 43477, "MetOp-B": 38771, "Sentinel-1A": 39634, "Sentinel-1B": 41456, "Sentinel-3A": 41335, "Sentinel-3B": 43437, "Swarm-1": 39452, "Swarm-2": 39451, "Swarm-3": 39453}'
C2='{"FORMOSAT7-1": 44349, "FORMOSAT7-2": 44351, "FORMOSAT7-3": 44343, "FORMOSAT7-4": 44350, "FORMOSAT7-5": 44358, "FORMOSAT7-6": 44353}'
sats(){ python3 -c "
import json,sys
d={}
for f in sys.argv[2:]:
    for v in json.load(open(f)).values():
        if v.get('mapped', True) and 'norad' in v: d[f'SP-{v[\"norad\"]}']=v['norad']
for n in sys.argv[1].split(','):
    if n: d[f'SP-{n}']=int(n)
print(json.dumps(d))" "$@"; }
build(){ # name elements orbits sats qc
  GOLD_SATS="$4" GOLD_OUT=gold_$1.csv.gz python3 -I tools/build_gold_hist.py --elements "$2" --orbits $3 --out $O > results/mk/build_$1.log 2>&1
  python3 -I tools/apply_truth_qc.py $O/gold_$1.csv.gz $5 $O/gold_$1_qc.csv.gz >> results/mk/build_$1.log 2>&1; }
if [ "$1" = a ]; then
  python3 -I tools/build_gold_conf.py --elements /home/claude/conf_elements.csv.gz --orbits /home/claude/gold_conf --out $O/conf > results/mk/build_conf.log 2>&1
  run --data data/processed_v2/gold_v2.csv.gz --test-data $O/conf/gold_conf.csv.gz --protocol conf --conf --gold --out results/mk/t1/all
  build hist "$U/elements_hist.csv.gz" /home/claude/gold_hist "$HIST" confirmatory/qc_hist.csv
  for Y in 2003 2004 2005 2009 2012 2015 2017; do run --data $O/gold_hist_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/mk/t2/$Y; done
  build v4 "$U/elements_v4.csv.gz" /home/claude/gold_v4 "$HIST" confirmatory/qc_v4.csv
  for Y in 2006 2007 2008 2010 2011 2013 2014 2016; do run --data $O/gold_v4_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/mk/t3/$Y; done
  build v7 data/raw/elements_v7.csv.gz /home/claude/gold_v7 '{"KOMPSAT-5": 39227, "PAZ": 43215}' data/processed_v7/truth_qc_v7.csv
  for Y in 2016 2017 2018 2019 2020 2021 2022 2023 2025; do run --data $O/gold_v7_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/mk/t6/$Y; done
  build v10 data/raw/elements_v10.csv.gz /home/claude/gold_v10 "$(sats 31698,36605,38771,43215,39227 confirmatory/v10_map_spire.json confirmatory/v10_map_cosmic2.json)" data/processed_v10/truth_qc_v10.csv
  run --data $O/gold_v10_qc.csv.gz --hist-year 2024 --hist-bounds 03,05 --protocol dev_P --time-only --out results/mk/t9/2024
fi
if [ "$1" = b ]; then
  build v5 "$U/elements_v5.csv.gz" /home/claude/gold_v5 "$V5" confirmatory/qc_v5.csv
  for Y in 2018 2019 2020 2021 2022 2023; do run --data $O/gold_v5_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/mk/t4/$Y; done
  build c2 "$U/elements_c2.csv.gz" /home/claude/gold_c2n "$C2" confirmatory/qc_c2.csv
  for Y in 2021 2022 2023 2025; do run --data $O/gold_c2_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/mk/t5/$Y; done
  build v8 data/raw/elements_v8.csv.gz /home/claude/gold_v8 "$(sats '' confirmatory/spire_norad_map.json)" data/processed_v8/truth_qc_v8.csv
  for Y in 2022 2023 2025 2026; do run --data $O/gold_v8_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/mk/t7/$Y; done
  build v9 data/raw/elements_v9.csv.gz /home/claude/gold_v9 "$(sats '' confirmatory/v9_map_planetiq.json confirmatory/v9_map_geoopt.json confirmatory/v9_map_cnofs.json)" data/processed_v9/truth_qc_v9.csv
  for Y in 2011 2021 2025 2026; do run --data $O/gold_v9_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/mk/t8/$Y; done
  build v11 data/raw/elements_v11.csv.gz /home/claude/gold_v11 "$(sats 31698,36605,38771 confirmatory/v11_map_cosmic2.json)" data/processed_v11/truth_qc_v11.csv
  for Y in 2017 2023 2025 2026; do run --data $O/gold_v11_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/mk/t10/$Y; done
fi
if [ "$1" = c ]; then   # tests 7-8 rerun after the IERS-A table was refreshed (astropy-iers-data 0.2026.12.21); same inputs
  build v8 data/raw/elements_v8.csv.gz /home/claude/gold_v8 "$(sats '' confirmatory/spire_norad_map.json)" data/processed_v8/truth_qc_v8.csv
  for Y in 2022 2023 2025 2026; do run --data $O/gold_v8_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/mk/t7/$Y; done
  build v9 data/raw/elements_v9.csv.gz /home/claude/gold_v9 "$(sats '' confirmatory/v9_map_planetiq.json confirmatory/v9_map_geoopt.json confirmatory/v9_map_cnofs.json)" data/processed_v9/truth_qc_v9.csv
  for Y in 2011 2021 2025 2026; do run --data $O/gold_v9_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/mk/t8/$Y; done
fi
echo "PART $1 DONE"
