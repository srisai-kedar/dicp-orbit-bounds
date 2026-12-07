# DI-CP v2 development decision (2026-12-07)

All data up to 2025-03-31 is **development**. Nothing in this file uses confirmatory data (2025-04-01 onward), which
has not been downloaded for any object's TLEs.

## What the committed rule (SELECTION_RULE_v2.txt) selected
Rule: eligible on both development protocols (coverage >= 0.88, worst >= 0.80, storm coverage >= 0.85), then lowest
storm-window along-track Winkler on SILVER truth. Outcome (experiments/dev_selection/v2_selection_table.csv):
- Best eligible DI-CP variant: `DICP-nodrag+bal|static` (509 km), i.e. WITHOUT the drag term.
- Best baseline: `KpLookup+bal|rolling` (494 km), eligible; it ties or beats every DI-CP variant on this endpoint.
We report this outcome in the paper.

## What we learned afterwards (still development data)
1. Silver truth is a later TLE propagated with SGP4; its noise is correlated with forecast errors (review item 19).
   On GOLD truth (12 TU Graz satellites, ISO-week clusters) the drag-normalised DI-CP beats every lookup on storm
   along-track Winkler (dev_P 78 vs 93 km; dev_R 54 vs 67 km) and removing the drag term loses the gain.
2. Along-track Winkler ignores two of three axes. Operators screen conjunctions with 3-D keep-out regions; at a
   matched 10 % storm miss rate the screening volume of `DICP+bal|static` relative to `KpLookup+bal|rolling` is
   0.60 / 0.43 (silver dev_P / dev_R) and 0.52 / 0.89 (gold), all 95 % week-cluster CIs below 1. Without the drag
   term: 1.07 / 0.78 / 0.69 / 1.23.

## Decision for the confirmatory study (plan v2)
- Method frozen as **DI-CP v2 = drag normaliser (fixed priors eps0 = 0.15, beta = 0.30) + axis balancing fitted on
  DEV + Mondrian horizon x altitude groups + static split-conformal calibration** (`DICP+bal|static`).
  Rolling recalibration (`DICP+bal|rolling`) is pre-registered as a secondary arm.
- Primary endpoint changes from silver along-track Winkler to the operational endpoint on GOLD truth: storm-window
  3-D screening volume at a matched 10 % miss rate. This change is made before any confirmatory data exists and is
  disclosed in the paper together with the committed rule's outcome above.
- Comparators: the strongest empirical baselines from development, chosen by the same rule
  (`KpLookup+bal|rolling`, `Lookup+bal|static`), plus the full panel (Kp-lookup unbalanced, NexCP, AgACI,
  tuned PID, ACI, CQR, Gaussian-process variance, conformal Mahalanobis ellipsoid).
