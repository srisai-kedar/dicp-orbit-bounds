# Post hoc (2026-12-11): NRLMSIS density-stratified lookup on tests 6 and 7 (exploratory comparator)
cd /home/claude/dicp; export INTERP_LOCAL_GAP=1
M="DICP+bal|r500hdk+sg,KpLookup+bal|rolling+sg,MSISLookup+bal|rolling+sg,MSISLookup+bal|rolling,DecLookup+bal|rolling"
for Y in 2016 2017 2018 2019 2020 2021 2022 2023 2025; do python3 -I experiments/run_v2.py --data data/processed_v7/gold_v7_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --methods "$M" --seeds 0 --alphas 0.10 --dump-samples --out results/msis_v7/$Y > results/msis_v7_$Y.log 2>&1 || echo fail7 $Y; done
for Y in 2022 2023 2025 2026; do python3 -I experiments/run_v2.py --data data/processed_v8/gold_v8_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --methods "$M" --seeds 0 --alphas 0.10 --dump-samples --out results/msis_v8/$Y > results/msis_v8_$Y.log 2>&1 || echo fail8 $Y; done
echo ALLDONE
