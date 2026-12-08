# Plan v6 storm-coverage fix: selection rule (committed 2026-12-09 BEFORE running the candidates and before any
# COSMIC-2 orbit beyond one format-inspection day (2021-060, not used in any analysis) was downloaded)

Selection data = everything already analysed: test 1 (2025-26 gold), test 2 (2003-17), test 3 (2006-16, D1 QC), test 4 (2018-23, D1 QC).
DI-CP scales and axis balancing unchanged; candidates differ only in the Mondrian groups of the W=500 rolling recalibration:
  DICP+bal|r500      horizon x altitude                       (= DI-CP v4)
  DICP+bal|r500hk    horizon x altitude x issue-time Kp regime (<4, 4-5, >=5)
  DICP+bal|r500hd    horizon x altitude x decay-rate tertile
  DICP+bal|r500hdk   horizon x altitude x decay tertile x Kp regime
Each with the Kp-lookup carrying the same calibration as fairness control.

Rule (mechanical): low-orbit = satellites <= 520 km (Swarm, GRACE, GRACE-FO, CHAMP, TerraSAR-X, TanDEM-X).
 1. Eligible if pooled low-orbit storm coverage (Kp_win >= 5, all four tests pooled) >= 0.88 AND pooled overall coverage >= 0.88.
 2. Among eligible, choose the smallest pooled low-orbit storm screening volume (matched 10% miss) relative to KpLookup+bal|rolling,
    computed per test and averaged in log over the four tests.
 3. If none is eligible, choose the highest pooled low-orbit storm coverage, and the paper says the fix did not reach 0.88.
