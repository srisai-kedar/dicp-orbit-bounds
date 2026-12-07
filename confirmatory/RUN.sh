#!/bin/sh
# Single confirmatory run (plan v2). Resumable per seed; nothing here is tuned.
cd /home/claude/dicp
M="DICP+bal|static,DICP+bal|rolling,DICP|rolling,DICP|static,DICP-nodrag+bal|static,DICP-nokp+bal|static,KpLookup+bal|rolling,Lookup+bal|static,KpLookup|rolling,Lookup|static,KpLookup+bal|nexcp,KpLookup+bal|agaci,KpLookup+bal|pid_lr001,KpLookup+bal|aci_g0005"
python3 -I experiments/run_v2.py --data data/processed_v2/gold_v2.csv.gz --test-data data/processed_conf/gold_conf.csv.gz --conf --gold --protocol conf --methods "$M" --seeds 0 --alphas 0.10,0.05,0.01 --dump-samples --out results/conf_gold > /tmp/conf_gold.log 2>&1
for S in 0 1 2 3 4; do
python3 -I experiments/run_v2.py --data data/processed/silver.csv.gz --test-data data/processed_conf/silver_conf.csv.gz --conf --protocol conf --methods "$M" --seeds $S --alphas 0.10 --dump-samples --out results/conf_silver_s$S > /tmp/conf_silver_$S.log 2>&1
done
