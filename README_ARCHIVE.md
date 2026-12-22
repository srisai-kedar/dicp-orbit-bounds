# DI-CP / storm-guarded conformal TLE regions: complete archive package

This package accompanies the paper "Storm-Guarded Conformal Error Regions for TLE Forecasts: Coverage Gains and
Their Cost on 16 LEO Missions" (K Srisai Kedar, Aashrita Das, Mallellu Sai Prashanth, Rajanikanth Aluvalu).

## Contents

| File | What it holds |
|---|---|
| `dicp-orbit-bounds_full_history.bundle` | The whole git repository with every commit: analysis plans v2-v11 (`configs/analysis_plan_v*.yaml` and their `.sha256`), amendments, selection rules, code, input checksums (`confirmatory/*sha256*`), committed results and the paper source. Restore with `git clone dicp-orbit-bounds_full_history.bundle dicp`. |
| `snapshot_<commit>.zip` | The same tree at the final commit, without history. |
| `provenance/git_history.txt` | Every commit with its hash, author date, committer date and changed files. |
| `provenance/plan_commits.txt` | For each plan: the commit that added it, its committer date and the file's SHA-256. |
| `provenance/github_activity_log.json` | GitHub's server-side push log for the repository (REST `GET /repos/{owner}/{repo}/activity`), retrieved 2026-12-23. |
| `provenance/plan_first_push_times.txt` | For each plan, the first push in that log whose head contains the plan's commit. |
| `provenance/plan_push_vs_data_arrival.txt` | Each plan's first push beside the modification times of the first orbit and element files of its test on the analysis machine. Those times are the machine's own records, not independent evidence. Test 1's orbit files predate the push of plan v2; its element sets do not. |
| `results/results_reports.zip` | Every report, summary and table under `results/`. |
| `results/results_per_forecast_scores.zip` | Per-forecast scores and coverage flags behind the paper's numbers (NORAD id, TLE epoch, horizon, Kp, scores; no element sets). |
| `SHA256SUMS` | Checksums of every file in this package. |

## What the timing evidence does and does not show

* Plans v2-v7 and their selection records were deposited earlier on Zenodo (10.5281/zenodo.25042403, file
  `dicp_plans_v2_v7.zip`); plan v2 alone in 10.5281/zenodo.24942139.
* Plans v8-v11 and the amendments are deposited for the first time in this package. **This deposit cannot show when
  those plans were written.** Their timing rests on the git history and on GitHub's push log.
* Git commit dates are set by whoever makes the commit and are not independent evidence.
* GitHub's push log is recorded by GitHub's servers when a push arrives, so commit dates cannot change it. It shows when
  a plan reached GitHub, not when data were first read; data-read times rest on the run scripts and logs in the
  repository. The repository was private when this package was built, so the log could be inspected only by people
  with access; GitHub keeps this log for a limited period, which is why a copy is included.

## Not included (third-party data)

Element sets (Space-Track histories via the public mirror `juliensimon/space-track-tle-history`), the SATCAT
catalogue, and precise orbits (TU Graz IfG, UCAR CDAAC) are not redistributed; Space-Track's user agreement limits
redistribution of element sets. Derived datasets that contain element values are also excluded. The repository's
`confirmatory/*sha256*` files hold the checksums of every input as it arrived, and the scripts under `tools/`,
`experiments/` and `hist/` rebuild every dataset from the public sources.

## Checks made before packaging

Every blob in every commit of the repository, and the archive zips committed in it, were scanned for access tokens,
keys, passwords, credentials in URLs and two-line element lines; none were found.
