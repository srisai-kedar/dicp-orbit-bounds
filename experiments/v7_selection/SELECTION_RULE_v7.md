# Plan v7 storm-guard selection rule (written 2026-12-10, before running candidates B and C on any data)

Problem (test 5): DI-CP's storm-window coverage was 84.9% (Kp >= 7: 71.6%) against a 90% target, because forecasts issued
in quiet conditions whose window later hits a storm are calibrated on quiet-time scores (Kp at issue time cannot see the
storm). Fix family: a storm guard, i.e. the base threshold raised where needed to the conformal quantile of past
storm-window scores (Kp_win >= 5, used only after their labels arrive) of the same coarse group.

Disclosure: candidate A was run once on the test-5 (COSMIC-2) data before this rule was written
(pooled storm coverage 0.893, Kp>=7 0.790, matched-miss ratios 0.72-0.75). Candidates B and C have not been run.

Candidates (all keep the frozen DI-CP v6 method DICP+bal|r500hdk underneath):
  A  storm buffer seeded from CAL storm scores; coarse group = horizon x altitude band; min 30 storm scores, else pooled
  B  as A, but the storm buffer is also seeded with DEV storm scores (DEV precedes CAL in time; causal)
  C  as B, with coarse group = horizon only (more storm scores per group)

Development data (all already seen; none of it is used by plan v7's test): test 2 (2003-17, results/hist_qc years),
test 4 (2018-23, plan v5 data) and test 5 (COSMIC-2 2021-23, 2025).

Rule: for each candidate compute DI-CP's pooled storm (Kp_win >= 5) coverage in each of the three development tests.
Pick the candidate whose smallest of the three is largest, provided its pooled all-window coverage stays <= 0.96 in every
test (to stop a guard that simply inflates everything). Ties within 0.005: the simpler candidate (A < B < C).
The matched-miss volume ratios are reported but play no role in the choice.
