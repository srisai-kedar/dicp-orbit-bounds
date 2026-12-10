# Plan v7 build and run (written before any test-6 result). Orbits: tools/thin_cdaac.py -> /home/claude/gold_v7/<NAME>/
set -e
cd /home/claude/dicp
export INTERP_LOCAL_GAP=1
S='{"KOMPSAT-5": 39227, "PAZ": 43215}'
mkdir -p data/processed_v7
GOLD_SATS="$S" GOLD_OUT=gold_v7.csv.gz python3 -I tools/build_gold_hist.py --elements data/raw/elements_v7.csv.gz --orbits /home/claude/gold_v7 --out data/processed_v7
python3 -I tools/truth_qc.py data/processed_v7/tle_gold_v7.json /home/claude/gold_v7 "$S" data/processed_v7/truth_qc_v7.csv
python3 -I tools/apply_truth_qc.py data/processed_v7/gold_v7.csv.gz data/processed_v7/truth_qc_v7.csv data/processed_v7/gold_v7_qc.csv.gz
sha256sum data/processed_v7/gold_v7.csv.gz data/processed_v7/gold_v7_qc.csv.gz >> confirmatory/v7_inputs_sha256.txt
M="DICP+bal|r500hdk+sg,KpLookup+bal|rolling+sg,Lookup+bal|static+sg,KpLookup+bal|r500hdk+sg,DICP+bal|r500hdk,KpLookup+bal|rolling,Lookup+bal|static,KpLookup+bal|r500hdk,DICP+bal|r500,DICP+bal|static,DecLookup+bal|rolling,MLVar|static,CQR|static,DICP-nodrag+bal|static,RKpLookup+bal|rolling,RLookup+bal|static,RKpLookup+bal|r500hdk"
for V in v7_qc v7_noqc; do
D=data/processed_v7/gold_v7_qc.csv.gz; [ $V = v7_noqc ] && D=data/processed_v7/gold_v7.csv.gz
for Y in 2016 2017 2018 2019 2020 2021 2022 2023 2025; do
python3 -I experiments/run_v2.py --data $D --hist-year $Y --protocol dev_P --time-only --methods "$M" --seeds 0 --alphas 0.10 --dump-samples --out results/$V/$Y > results/${V}_$Y.log 2>&1 || echo "run failed $V $Y"
done; done
python3 -I evaluation/v7_analysis.py results/v7_qc
python3 -I evaluation/v7_analysis.py results/v7_qc --no2025
