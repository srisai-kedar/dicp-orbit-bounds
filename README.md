# DI-CP — drag-invariant conformal bounds for TLE-based LEO orbit prediction (IEEE SPACE 2027)

```
configs/            default.yaml (all constants), analysis_plan.yaml (pre-registered plan + lock + amendments)
src/data/           tle.py (SGP4, RSW), spaceweather.py, groops.py (TU Graz orbits), sp3.py, build_dataset.py, synthetic.py (smoke test only)
src/algorithms/     dicp.py (drag normaliser, DI-CP), conformal.py (Mondrian, causal ACI)
src/baselines/      Lookup-Cov, ML-Var (GP), CGKF, CQR, SCP, Group-SCP, ACI
experiments/        build_data.py, run_main.py
evaluation/         metrics.py (coverage, Winkler, sign-flip, Holm), aggregate.py (LaTeX tables, 300-dpi figures)
tools/fetch_data.py run on your own computer to download raw data
tests/              unit tests (pytest -q tests)
```

Pipeline:
1. `python tools/fetch_data.py --out dicp_raw` (your computer) → put the folder at `data/raw/dicp_raw`
2. `python experiments/build_data.py --raw data/raw/dicp_raw --out data/processed`
3. fill `lock` in `configs/analysis_plan.yaml`, commit
4. `python experiments/run_main.py --data data/processed/silver.csv.gz --cal-end 2024-04-01 --test-start 2024-04-01 --test-end 2025-07-01 --out results/silver_main`
5. `python evaluation/aggregate.py --run results/silver_main --out paper_assets`

Anything under `results/SYNTHETIC_*` comes from the synthetic smoke-test generator and is never reported.
