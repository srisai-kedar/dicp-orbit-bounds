# Storm-guard candidate selection rule (written 2026-12-22, before any candidate result was computed)

Data: tests 1-9 (all already seen). Candidates (experiments/run_v2.py kind "sg2"):
  sgM  multiplicative guard (ratio score/q0, per horizon x altitude group);
  sgT4 current absolute guard applied only when issue-time Kp >= 4;
  sgMT4 multiplicative guard applied only when issue-time Kp >= 4.
Reference: the current guard (+sg) on the same scale and calibration.

A candidate REPLACES the current guard for a scale only if, pooled over all forecasts of tests 1-9:
  (a) storm-window coverage >= current guard's - 0.005, and >= 0.89;
  (b) Kp_win >= 7 coverage >= current guard's - 0.01;
  (c) all-window geometric-mean volume <= 0.90 x the current guard's;
and in test 9 (2024) alone, (a) and (c) also hold.
For DI-CP (sgM only): additionally its test-9 storm volume must be < 1.0 x the guarded Kp-lookup (current guard).
If no candidate passes, no new test is run and the paper keeps the current guard.
If one passes, its exact definition is frozen in a new plan (v11) and tested on untouched spacecraft-years before
any claim is made.
