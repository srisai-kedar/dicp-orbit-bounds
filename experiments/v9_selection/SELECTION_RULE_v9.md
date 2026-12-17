# Plan v9 tail-cap selection rule (written 2026-12-17 before any capped candidate was run on any data)

Problem (test 7): on 59 Spire cubesats DI-CP v7's storm boxes had a heavy tail: arithmetic-mean storm volume ratios
1.06-1.28 and about 2x the expected false alerts of guarded lookups, although most spacecraft favored DI-CP.
Fix family: cap the decay-rate estimate |adot_hat| at its q-quantile on DEV before the drag term (src CappedScale).

Candidates: q = 0.90, 0.95, 0.99, and "none" (DI-CP v7 unchanged).
Development data (all already seen): test 7 (results/v8_qc data, Spire 2022-26) and test 6 (KOMPSAT-5, PAZ).

Rule: for each candidate compute, on test 7 storm windows, the arithmetic-mean matched-miss (10%) volume ratio
DI-CP-candidate / KpLookup+bal|rolling+sg (the false-alert proxy). Keep only candidates whose geometric matched-miss ratio
vs the same comparator is not worse than DI-CP v7's by more than 0.02 on test 7 AND on test 6, and whose storm coverage is
>= 0.88 on both. Pick the kept candidate with the smallest test-7 arithmetic ratio; if none beats "none" by >= 0.05, keep
"none" (no capped arm in plan v9). Ties within 0.01: larger q (milder cap).
