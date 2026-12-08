# DI-CP — independent evaluation and roadmap (8 Dec 2026)

**Verdict: about 6.5/10 today.** An 8 is reachable, but only with new data and one method change; editing alone will not get there.

All numbers below come from result files in the repo (paths given). Anything marked **post hoc** reuses the confirmatory test set and is exploratory.

---

## 1. What I checked

**Code audit (src/, experiments/, evaluation/)**
- No look-ahead in model inputs.
  - `adot_hat` uses only TLEs at or before t_k (`src/data/tle.py:decay_rate_history`).
  - `kp_now` is the Kp before t_k.
  - `kp_win` (the realised window Kp) is used only to stratify evaluation.
- Same score, groups and event loop for every method (`src/algorithms/v2.py`), so the comparisons are like-for-like.
- **Problem A — paper vs code.** The paper says the decay rate comes from a "robust linear fit". The code uses ordinary least squares (`np.linalg.lstsq`). Either fix the wording or use a Huber/Theil–Sen fit.
- **Problem B — manoeuvre exclusion.** Windows that contain a manoeuvre are removed using later TLEs (`maneuver_steps`). This is a look-ahead filter on the evaluation set. It is applied to all methods, so comparisons stay fair, but operational coverage is overstated. It is not disclosed in the paper.
- **Problem C — gold split.** DEV, CAL and TEST for gold are the same 12 satellites, split in time. The paper never tested unseen objects (now done; see §3).
- **Problem D — oracle volume metric.** The matched-miss volume rescales on the test storm windows themselves. Cross-fitting on alternate storm weeks now reproduces every ratio within 0.012 (`confirmatory/results/post_robust_gold.txt`), so this does not drive the result.
- **Problem E — wrong sentence in the paper (fixed today).** The paper said the no-axis-balancing variant needs 51% of the volume. It actually needs **1.96×**. I also repeated this error to you yesterday. Both independent reviewers missed it. Axis balancing is therefore what makes the 3-D box efficient.
- Eq. (1) units check out: n·ε·|ȧ|·τ² gives metres.

---

## 2. Comparison with competing methods

Confirmatory gold truth (12 satellites, 15 Apr 2025 onward), α = 0.10. Volume is storm-window 3-D screening volume at a matched 10% miss rate, relative to DI-CP v2. Below 1 needs less volume than DI-CP; above 1 needs more.

Column key:
- **Sat. 95%:** satellite-resampled bootstrap interval.
- **LOSO min cov.:** worst coverage on a satellite left out of fitting and calibration.
- **Silver:** TLE-derived truth, 580 unseen catalogue objects; seed 0, except the ablation rows, which are 5-seed means.

| Method | Coverage | Storm cov. | Storm along-track W (km) | Volume vs DI-CP [sat. 95%] | LOSO min cov. | Silver cov. | Silver vol. | Verdict |
|---|---|---|---|---|---|---|---|---|
| **DI-CP v2 box (ours, frozen primary)** | 89.8 | **87.96** ✗(bar 88) | 44.5 | 1 | **84.7** ✗ | 91.0 | 1 | Wins volume; storm cov. and unseen-object cov. short |
| DI-CP v2 box, rolling (ours) | 89.8 | 87.86 | 44.9 | **0.83** | – | 89.0 | 1.10 | Better than primary on gold, worse on silver |
| DI-CP ellipsoid (ours, dev-selected, post hoc) | 88.5 | 87.5 | (n/a) | **0.84 [0.75,0.93]** | 79.9 ✗ | 92.1 | **5.08** ✗ | Wins gold on all 12 sats vs Kp-lookup; **fails on silver** |
| DI-CP without drag term (ablation) | 92.6 | 92.8 | 52.7 | 1.31 | – | 94.8 | 1.80 | Drag model matters |
| DI-CP without Kp term (ablation) | 90.0 | 87.7 | 43.1 | 0.99 | – | – | – | **Kp term useless** |
| DI-CP without axis balancing (ablation) | 90.6 | 89.1 | 42.2 | 1.96 | – | 93.0 | 1.68 | Balancing matters |
| Kp-lookup, balanced, rolling (main baseline) | 90.0 | 88.8 | 51.5 | 1.16 [0.93,1.48] | **88.5** ✓ | 89.1 | 3.06 | Most uniform validity |
| Lookup, balanced, static | 91.7 | 91.0 | 52.0 | 1.15 [0.95,1.45] | 85.1 | 93.0 | 1.94 | Safe, wide |
| Flohrer-style lookup, static | 91.9 | 91.7 | 57.1 | 1.28 | – | – | – | Classic baseline |
| Decay-rate-stratified lookup, rolling (post hoc) | 90.0 | 88.3 | 49.0 | 1.09 [1.04,1.15] | – | – | – | Recovers ~40% of our gain |
| Kp-lookup + NexCP / AgACI / PID / ACI | 90.0–90.1 | 88.8–89.1 | 51.4–52.5 | 1.14–1.20 | – | – | – | Online CP does not close the gap |
| Conformal Mahalanobis (post hoc) | 91.2 | 91.2 | (n/a) | 1.05 [0.84,1.36] | 79.6 | 94.8 | 20.5 ✗ | Heavy tails wreck covariance |
| Learned variance, GBT, same features (post hoc) | 88.9 | 87.6 | **39.6** ✓ | 1.45 [1.12,2.01] ✗ | 77.7 ✗ | **80.5** ✗ | 1.41 | **Beats us on along-track width; loses on volume and validity** |
| Learned variance + physics features (post hoc) | 87.3 | 85.1 | **39.3** ✓ | 1.84 [1.37,2.53] ✗ | – | – | – | Physics as a feature does not help |
| CQR, GBT quantile (post hoc) | 86.3 ✗ | 82.9 ✗ | **38.6** ✓ | 0.99 [0.79,1.34] | – | 82.7 ✗ | **0.69** ✓ | Better shape on silver but invalid |

Sources:
- `results/conf_gold`, `conf_gold_post`, `x_conf_gold`, `x_loso`, `x_conf_silver_s0`
- `paper/tab_conf_gold.tex`, `paper/tab_post.tex`

**Published methods we could not run directly** (no public code, or different data such as VCMs, proprietary orbit determination or simulation):

| Work | What it does | Their strength vs us | Our strength vs them |
|---|---|---|---|
| Flohrer et al. 2008 | Lookup tables of TLE errors | Simple, operational | We implement it; DI-CP needs 0.78× its volume |
| Levit & Marshall 2011 | Fit numerical orbits to TLE histories | Removes mean error (≈15× better 30-day predictions) | Gives no calibrated region; complementary |
| Peng & Bai 2018; Moody et al. 2026 (IEEE Aero) | ML error/variance models (NN, GP; VCM-based) | Narrower along-track | Our GBT stand-in loses validity on new objects/periods; no coverage guarantee |
| Escribano et al. SDC9 2025 | Statistically consistent synthetic covariance from TLE series | Full 6×6 covariance, operational | Proprietary, no finite-sample coverage, not storm-tested |
| SDC9 paper 173 (2025); Verhaeghe et al. SmallSat 2025 (TTM) | ML / transformer TLE covariance | Learns correlations; transfers to unseen satellites (claimed) | Their evaluation is pairwise-differencing truth, not precise orbits; no coverage test |
| Weisman et al. 2026 | Conformalised Kalman filter | Formal CP inside the filter | Simulation only; needs a filter state, not TLEs |

**Bottom line of the comparison**
- **Where we clearly win:** 3-D storm screening volume against every validity-preserving baseline on gold (12–22% less volume). Lower along-track width than all lookup and online-conformal baselines. Stays valid on the silver test period, where the learned models drop to 80–83% coverage.
- **Where we lose:** learned GBT models give 11–13% narrower along-track intervals. CQR's shape is better on silver at matched miss. Kp-lookup has more uniform coverage across unseen satellites.
- **Where we fail:** storm coverage just below the bar (87.96%). Coverage on four of the five held-out Swarm/GRACE-FO satellites is 84.7–85.7% (storm down to 80.2%). The ellipsoid variant collapses on heavy-tailed silver data. The Kp term contributes nothing.

---

## 3. What I implemented and ran today

1. **Learned and ellipsoid comparators** (`src/algorithms/learned.py`): GBT variance, GBT + physics features, GBT-CQR, conformal Mahalanobis, DI-CP-normalised ellipsoid.
   - Run on gold development data first.
   - Choice of candidate recorded before touching the test set (`experiments/post_conf/DECISION_2026-12-08.md`).
   - Then run on confirmatory gold and silver seed 0.
2. **Leave-one-satellite-out** (`--holdout-sat`, `evaluation/loso_summary.py`). 12 runs, each fit on 11 satellites and tested on the 12th.
3. **Satellite-resampled bootstrap and cross-fitted volumes** (`evaluation/post_conf_robust.py`).
4. **Tested fix for unseen-object under-coverage:** a per-object scale warm-started from the satellite's own pre-2025 residuals. **Negative result:** coverage fell to 0.69–0.75 on 3 of 4 satellites (`results/x_loso_obj`).
5. **Paper updated.**
   - Fixed the axis-balancing direction error.
   - Added the post-hoc Sec. V-D and Table IV.
   - Updated limitations.
   - Added amendment B3 to the plan.
   - Committed and pushed (commit 6f67a60).

---

## 4. Weaknesses reviewers will raise (ranked)

1. **Generality.** 12 gold satellites, gain concentrated in five low-altitude ones. Satellite-resampled CI of the main H2 ratio is 0.61–1.09.
2. **Unseen-object validity.** Under LOSO, DI-CP under-covers the satellites where it saves the most volume.
3. **Primary-endpoint switch.** Disclosed, but it favoured our method.
4. **Storm robustness.** Not achieved (87.96% < 88%), and storms are the paper's motivation.
5. **Learned baselines win on along-track width.** Reviewers from the ML side will prefer them unless validity is shown to fail more broadly.
6. **Novelty is moderate.** First-order drag normalisation plus Mondrian split-conformal is a combination of known parts. A decay-stratified lookup recovers about 40% of the gain.
7. **Screening volume is a proxy.** No conjunction / Pc / false-alert study.
8. **Manoeuvre windows are removed with look-ahead,** and this is not disclosed.
9. **No guarantee under delayed labels;** static conformal is not valid under shift.
10. **Same-day pre-registration.** Deposit, download, run and amendments all happened on 7 Dec. This is honest, but reviewers will question it.

## 5. Claims that need stronger evidence

| Claim | Status | What would establish it |
|---|---|---|
| DI-CP reduces screening volume in storms | Holds on 12 satellites (week CI); not across satellites | ≥25 precise-orbit objects incl. other altitudes/eras; satellite-level CI excluding 1 |
| The gain comes from the drag model | Ablation supports the model, not the mechanism; decay lookup gets 40% | Ablate the τ² term and ε separately; compare with fitted-ε |
| Valid coverage | Pooled yes; storm and unseen-object no | Online per-object recalibration with silver labels (see roadmap #2) |
| Operational benefit | Proxy only | Conjunction simulation with real secondaries and Pc thresholds |
| Kp helps | Refuted | Drop from the method or replace with forecast Kp / density proxy |

## 6. Code-level fixes

- **Done:**
  - `learned.py` comparators.
  - LOSO runner option.
  - Cross-fit volume.
  - Paper direction fix.
  - Post-hoc tables generated from files (`evaluation/post_tables.py`).
- **To do:**
  1. Make the decay fit robust (Huber/Theil–Sen), or fix the paper wording.
  2. Add an evaluation mode that **keeps** manoeuvre windows and report coverage with them.
  3. Use a robust covariance (MCD or Tyler) in `EllipMethod` so the ellipsoid survives heavy tails.
  4. Make silver runs memory-safe in parallel. The parallel seeds were OOM-killed; stream test rows in chunks.
  5. Add unit tests for `regions` / ellipsoid volume / `mult`, and a CI job.
  6. A single `make paper` target that regenerates all numbers.

---

## 7. Roadmap to 8+/10 (prioritised)

| # | Task | Why it matters | Effort | Needs from you |
|---|---|---|---|---|
| 1 | **Historical out-of-time replication**: TU Graz precise orbits exist for CHAMP (2002–2010), GRACE-1/2 (2002–2017), TerraSAR-X/TanDEM-X (2007–2017), MetOp-B (2013–2022). Freeze the method now, pre-register (Zenodo v3), run on solar cycles 23/24 including the 2003 Halloween storms | Adds 7 satellites at 300–820 km and many independent storms. Directly attacks weakness #1 with untouched data | 2–3 days | Download yearly `tle_YYYY.parquet` from the same Hugging Face dataset (2003, 2004, 2005, 2012, 2015, 2017 to start; I'll give the exact list) |
| 2 | **Fix unseen-object validity**: per-object online recalibration that uses the object's own *silver* residuals as they arrive (labels exist for every catalogue object), dev-selected, then tested on the historical set | Turns failure #2 into a contribution: a method that is valid on new objects | 2 days | – |
| 3 | **Robust ellipsoid** (MCD/Tyler) selected on dev; keep only if it wins on both gold and silver | Possible 15–25% further volume cut, only if heavy-tail failure is fixed | 1 day | – |
| 4 | **Conjunction study**: real secondaries from the catalogue around the gold satellites, screening with each method's region, count false alerts and misses | Replaces the proxy; the TAES audience will ask for it | 2 days | – |
| 5 | **Drop the Kp term**, or test forecast Kp properly | Removes an unsupported claim | 0.5 day | Optional: allow `www.ngdc.noaa.gov` |
| 6 | **Manoeuvre-inclusive evaluation + robust decay fit** | Closes audit problems A and B | 0.5 day | – |
| 7 | **Reframe the paper**: "a drag-normalised conformal region that cuts screening volume for low-altitude objects; where it fails and why", with the historical replication as the confirmatory test | Honest, narrower claim that reviewers can accept | 1 day | Author names / affiliations |
| 8 | Fresh independent review after 1–7 | Quality gate | 0.5 day | – |

**Realistic outcomes:**
- If #1 confirms the gold result across the 7 historical satellites and #2 restores validity, the paper is a solid 8.
- If #1 does not confirm it, the honest paper is a 6.5–7 negative/qualified result. That is still publishable at IEEE SPACE, but not a TAES highlight.
