cd /home/claude/dicp
M="DICP+bal|r500hdk,KpLookup+bal|rolling,Lookup+bal|static,KpLookup+bal|r500hdk,DICP+bal|r500,DICP+bal|static,KpLookup+bal|r500,DecLookup+bal|rolling,MLVar|static,CQR|static,DICP-nodrag+bal|static"
for V in c2_qc c2; do
D=data/processed_c2/gold_c2_qc.csv.gz; [ $V = c2 ] && D=data/processed_c2/gold_c2.csv.gz
for Y in 2021 2022 2023 2025; do
python3 -I experiments/run_v2.py --data $D --hist-year $Y --protocol dev_P --time-only --methods "$M" --seeds 0 --alphas 0.10 --dump-samples --out results/$V/$Y > /tmp/${V}_$Y.log 2>&1
done; done
