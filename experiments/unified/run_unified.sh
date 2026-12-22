#!/bin/bash
# Post hoc unified re-analysis (2026-12-22): one frozen method set on all eight datasets. Not confirmatory for tests 1-5.
cd /home/claude/dicp
M="DICP+bal|r500hdk+sg,DICP-nokp+bal|r500hdk+sg,DecLookup+bal|rolling+sg,DecLookup+bal|r500hdk+sg,KpLookup+bal|rolling+sg,Lookup+bal|static+sg,KpLookup+bal|r500hdk+sg,DICP+bal|r500hdk,KpLookup+bal|rolling,Lookup+bal|static,KpLookup+bal|r500hdk,DecLookup+bal|rolling"
run(){ python3 -I experiments/run_v2.py "$@" --methods "$M" --seeds 0 --alphas 0.10 --dump-samples > /dev/null 2>&1 || echo "FAIL $*"; }
run --data data/processed_v2/gold_v2.csv.gz --test-data data/processed_conf/gold_conf.csv.gz --protocol conf --conf --gold --out results/uni/t1/all
for Y in 2003 2004 2005 2009 2012 2015 2017; do run --data data/processed_hist/gold_hist_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/uni/t2/$Y; done
for Y in 2006 2007 2008 2010 2011 2013 2014 2016; do run --data data/processed_v4/gold_v4_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/uni/t3/$Y; done
for Y in 2018 2019 2020 2021 2022 2023; do run --data data/processed_v5/gold_v5_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/uni/t4/$Y; done
for Y in 2021 2022 2023 2025; do run --data data/processed_c2/gold_c2_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/uni/t5/$Y; done
for Y in 2016 2017 2018 2019 2020 2021 2022 2023 2025; do run --data data/processed_v7/gold_v7_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/uni/t6/$Y; done
for Y in 2022 2023 2025 2026; do run --data data/processed_v8/gold_v8_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/uni/t7/$Y; done
for Y in 2011 2021 2025 2026; do run --data data/processed_v9/gold_v9_qc.csv.gz --hist-year $Y --protocol dev_P --time-only --out results/uni/t8/$Y; done
echo DONE
