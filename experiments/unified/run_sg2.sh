#!/bin/bash
# 2026-12-22 guard-candidate development on seen data (tests 1-9). Not confirmatory.
cd /home/claude/dicp
M="DecLookup+bal|rolling+sgM,DecLookup+bal|rolling+sgT4,DecLookup+bal|rolling+sgMT4,KpLookup+bal|rolling+sgM,KpLookup+bal|rolling+sgT4,KpLookup+bal|rolling+sgMT4,DICP+bal|r500hdk+sgM,KpLookup+bal|r500hdk+sgM,Lookup+bal|static+sgM"
run(){ python3 -I experiments/run_v2.py "$@" --methods "$M" --seeds 0 --alphas 0.10 --dump-samples > /dev/null 2>&1 || echo "FAIL $*"; }
run --data data/processed_v2/gold_v2.csv.gz --test-data data/processed_conf/gold_conf.csv.gz --protocol conf --conf --gold --out results/sg2/t1/all
for Y in 2003 2004 2005 2009 2012 2015 2017; do run --data data/processed_hist/gold_hist_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/sg2/t2/$Y; done
for Y in 2006 2007 2008 2010 2011 2013 2014 2016; do run --data data/processed_v4/gold_v4_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/sg2/t3/$Y; done
for Y in 2018 2019 2020 2021 2022 2023; do run --data data/processed_v5/gold_v5_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/sg2/t4/$Y; done
for Y in 2021 2022 2023 2025; do run --data data/processed_c2/gold_c2_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/sg2/t5/$Y; done
for Y in 2016 2017 2018 2019 2020 2021 2022 2023 2025; do run --data data/processed_v7/gold_v7_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/sg2/t6/$Y; done
for Y in 2022 2023 2025 2026; do run --data data/processed_v8/gold_v8_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/sg2/t7/$Y; done
for Y in 2011 2021 2025 2026; do run --data data/processed_v9/gold_v9_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/sg2/t8/$Y; done
run --data data/processed_v10/gold_v10_qc.csv.gz --hist-year 2024 --hist-bounds 03,05 --protocol dev_P --time-only --out results/sg2/t9/2024
echo DONE
