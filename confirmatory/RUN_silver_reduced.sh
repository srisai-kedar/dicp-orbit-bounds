#!/bin/sh
# Amendment B2: silver arm run with a reduced method list (compute); gold arm already run with the full panel (RUN.sh).
cd /home/claude/dicp
M="DICP+bal|static,Lookup+bal|static,DICP|static,DICP-nodrag+bal|static,DICP+bal|rolling,KpLookup+bal|rolling"
for S in 0 1 2 3 4; do
python3 -I experiments/run_v2.py --data data/processed/silver.csv.gz --test-data data/processed_conf/silver_conf.csv.gz --conf --protocol conf --methods "$M" --seeds $S --alphas 0.10 --dump-samples --out results/conf_silver_s$S > /tmp/conf_silver_$S.log 2>&1
done
