# Plan v4 method selection rule (committed 2026-12-08 BEFORE running the candidates, and before any data from
# 2006, 2007, 2008, 2010, 2011, 2013, 2014, 2016 was opened)

Development data for selection = everything already analysed: historical gold 2003/04/05/09/12/15/17 (plan v3 splits)
and 2025-26 confirmatory gold (plan v2 split). No other data.

Candidates (DI-CP v2 scale model and axis balancing unchanged; only calibration changes):
  DICP+bal|ro    rolling buffer W=2000 per horizon x altitude group (= v2 secondary arm)
  DICP+bal|r500  rolling buffer W=500 per horizon x altitude group
  DICP+bal|obj   rolling buffer W=500 per object x horizon group (per-object recalibration)
Each is compared with the Kp-lookup carrying the SAME calibration (KpLookup+bal|ro / r500 / obj).

Rule, applied mechanically:
 1. Valid = worst plan-defined group >= 0.80 in at least 6 of the 8 development test sets (7 historical years + 2025-26)
    and pooled coverage >= 0.88 on both the historical pool and 2025-26.
 2. Among valid candidates choose the smallest pooled historical storm screening volume (matched 10% miss) relative to
    KpLookup+bal|rolling; ties within 0.02 broken by higher minimum worst group.
 3. If no candidate is valid, choose the one with the highest minimum worst group, and the paper says so.
The chosen method's comparators in plan v4 are KpLookup+bal|rolling and Lookup+bal|static (as before) plus the
Kp-lookup with the same calibration as the chosen method (fairness control).
