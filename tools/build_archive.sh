#!/bin/bash
# Builds the complete archive package (review finding 1). Nothing is uploaded or published; the authors deposit it.
# Usage: tools/build_archive.sh OUTDIR   (run from the repository root after the final commit)
set -e
OUT=${1:-/home/claude/pkg}; D=$OUT/dicp_archive_$(date -u +%Y%m%d); rm -rf $D; mkdir -p $D/provenance $D/results
HEAD=$(git rev-parse HEAD)
git bundle create $D/dicp-orbit-bounds_full_history.bundle --all            # every commit, plan, amendment, script and result ever committed
git archive --format=zip -o $D/snapshot_${HEAD:0:7}.zip HEAD                # tree at HEAD
git log --all --reverse --stat --format='commit %H%nauthor %an <%ae> %aI%ncommitter %cn <%ce> %cI%n%n    %s%n' > $D/provenance/git_history.txt
for f in configs/analysis_plan_v2.yaml configs/analysis_plan_v3_replication.yaml $(ls configs/analysis_plan_v[4-9].yaml) configs/analysis_plan_v10.yaml configs/analysis_plan_v11.yaml; do v=$f
  echo "$f: $(git log --diff-filter=A --format='%H %cI' -- $f | tail -1)  sha256 $(sha256sum $f | cut -c1-64)"; done > $D/provenance/plan_commits.txt
cp archive/provenance/* $D/provenance/
# results: every report, summary and table, plus the per-forecast scores behind the paper's numbers (no element sets)
find results -type f \( -name "*.txt" -o -name "*.json" -o -name "*.csv" \) -size -50M -print0 | xargs -0 zip -q $D/results/results_reports.zip
find results/uni results/rev results/v10_qc results/v10_noqc results/v11_qc results/v11_noqc results/mk results/screen -name "samples_seed0.csv.gz" -print0 \
  | xargs -0 zip -q -0 $D/results/results_per_forecast_scores.zip
cp README_ARCHIVE.md $D/README.md
(cd $D && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
echo "$D"; du -sh $D/*
