# Post hoc sensitivity (2026-12-11): maneuver windows kept (MANEUVER_SIGMA=1e9). Tests 6 and 7, primary methods only.
set -e
cd /home/claude/dicp
export INTERP_LOCAL_GAP=1 MANEUVER_SIGMA=1e9
M="DICP+bal|r500hdk+sg,KpLookup+bal|rolling+sg,Lookup+bal|static+sg,KpLookup+bal|r500hdk+sg"
mkdir -p data/processed_man
S6='{"KOMPSAT-5": 39227, "PAZ": 43215}'
GOLD_SATS="$S6" GOLD_OUT=gold_v7man.csv.gz python3 -I tools/build_gold_hist.py --elements data/raw/elements_v7.csv.gz --orbits /home/claude/gold_v7 --out data/processed_man > results/man_build6.log 2>&1
python3 -I tools/apply_truth_qc.py data/processed_man/gold_v7man.csv.gz data/processed_v7/truth_qc_v7.csv data/processed_man/gold_v7man_qc.csv.gz
for Y in 2016 2017 2018 2019 2020 2021 2022 2023 2025; do
python3 -I experiments/run_v2.py --data data/processed_man/gold_v7man_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --methods "$M" --seeds 0 --alphas 0.10 --dump-samples --out results/man_v7/$Y > /dev/null 2>&1 || echo "fail v7 $Y"
done
S8=$(python3 -c "import json;m=json.load(open('confirmatory/spire_norad_map.json'));print(json.dumps({f'SP-{v[\"norad\"]}':v['norad'] for v in m.values() if v.get('mapped')}))")
GOLD_SATS="$S8" GOLD_OUT=gold_v8man.csv.gz python3 -I tools/build_gold_hist.py --elements data/raw/elements_v8.csv.gz --orbits /home/claude/gold_v8 --out data/processed_man > results/man_build8.log 2>&1
python3 -I tools/apply_truth_qc.py data/processed_man/gold_v8man.csv.gz data/processed_v8/truth_qc_v8.csv data/processed_man/gold_v8man_qc.csv.gz
for Y in 2022 2023 2025 2026; do
python3 -I experiments/run_v2.py --data data/processed_man/gold_v8man_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --methods "$M" --seeds 0 --alphas 0.10 --dump-samples --out results/man_v8/$Y > /dev/null 2>&1 || echo "fail v8 $Y"
done
cp results/v8_qc/sat_alt.csv results/man_v8/ 2>/dev/null || true
echo ALLDONE
