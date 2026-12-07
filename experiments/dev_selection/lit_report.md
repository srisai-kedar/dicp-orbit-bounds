# Literature / source report (fork, 2026-12-07)

## 1. refs.bib verification
Status: V = confirmed online this pass; M = consistent with memory/secondary refs, not confirmed against the publisher page.

| key | status | notes / correction |
|---|---|---|
| levit2011 | M | Authors Creon Levit, William Marshall (NASA Ames), arXiv:1002.2277. The vol/pages (ASR 47(7):1107-1115, 2011) are not confirmed (publisher pages were blocked). Add `note={arXiv:1002.2277}` as a fallback. |
| vallado2006 | M | AIAA 2006-6753; correct as written. |
| hoots1980 | M | Correct. |
| vovk2005 | M | Correct. |
| lei2018 | M | JASA 113(523):1094-1111; correct. |
| romano2019 | V | NeurIPS 32 (2019). Add volume and pages (3543-3553, from memory). |
| gibbs2021 | V | NeurIPS 34, pp. 1660-1672. **Add volume and pages.** |
| barber2023 | V | Ann. Statist. 51(2):816-845, DOI 10.1214/23-AOS2276. Correct; add DOI. |
| angelopoulos2023 | V | NeurIPS 36 (2023). Add the volume. |
| zaffran2022 | V | PMLR 162:25834-25866. **Add pages.** "Feron" is spelled without the accent on PMLR; either spelling is fine. |
| gneiting2007 | M | Correct. |
| winkler1972 | M | Correct. |
| holm1979 | M | Correct. |
| phipson2010 | M | SAGMB 9(1), Article 39. Add `pages={Article 39}`. |
| kinghele1987 | M | Correct (Blackie, Glasgow). |
| flohrer2008 | M | Pages 513-524, as cited in Levit & Marshall's reference list. OK. |

Corrected BibTeX (only the entries that change):
```
@inproceedings{gibbs2021, author={I. Gibbs and E. J. Cand{\`e}s}, title={Adaptive conformal inference under distribution shift}, booktitle={Advances in Neural Information Processing Systems (NeurIPS)}, volume={34}, pages={1660--1672}, year={2021}}
@inproceedings{zaffran2022, author={M. Zaffran and O. F{\'e}ron and Y. Goude and J. Josse and A. Dieuleveut}, title={Adaptive conformal predictions for time series}, booktitle={Proc. 39th Int. Conf. Machine Learning (ICML)}, series={PMLR}, volume={162}, pages={25834--25866}, year={2022}}
@inproceedings{romano2019, author={Y. Romano and E. Patterson and E. J. Cand{\`e}s}, title={Conformalized quantile regression}, booktitle={Advances in Neural Information Processing Systems (NeurIPS)}, volume={32}, pages={3543--3553}, year={2019}}
@inproceedings{angelopoulos2023, author={A. N. Angelopoulos and E. J. Cand{\`e}s and R. J. Tibshirani}, title={Conformal {PID} control for time series prediction}, booktitle={Advances in Neural Information Processing Systems (NeurIPS)}, volume={36}, year={2023}}
@article{barber2023, ..., doi={10.1214/23-AOS2276}}
@article{levit2011, author={C. Levit and W. Marshall}, title={Improved orbit predictions using two-line elements}, journal={Adv. Space Res.}, volume={47}, number={7}, pages={1107--1115}, year={2011}, note={arXiv:1002.2277}}
```

## 2. Barber et al. 2023 theorem
The relevant result is **Theorem 2, Section 4.1 ("Lower bounds on coverage")**. It is stated for nonexchangeable full conformal with fixed weights, and the paper says the same bound holds for the split-conformal version. Cite it as "[Barber et al., Thm. 2]". The earlier deletion of "Thm. 2" from the draft can be undone.

## 3. Archived Kp forecasts
- **NOAA NCEI archive of SWPC daily products** (best option):
  - `https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/geomag_forecast/YYYY/MM/YYYYMMDDgeomag_forecast.txt`
  - Coverage runs from 2022 (2024 starts in March) through Nov 2026.
  - Each file is issued at about 22:00 UTC. It holds the observed Ap (D-1), the estimated Ap (D), predicted Ap for D+1 to D+3, storm probabilities, and **Kp forecasts in eight 3-h bins for each of the next 3 days**.
  - There is a parallel folder, `.../daily_reports/3day_forecast/YYYY/MM/`, with the same layout (I did not check its file names).
- **Hostname to allowlist: `www.ngdc.noaa.gov`.** Of the SWPC hosts, `services.swpc.noaa.gov` only serves the current forecast, so it is not needed for history.
- Alternative: GFZ Kp/Hpo forecasts (`spaceweather.gfz.de`, `kp.gfz.de`; nowcast file `https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_nowcast.txt`). I did not confirm whether GFZ offers a public archive of past forecasts.

## 4. Sources for the drag-uncertainty priors (ε0 ≈ 0.15 and storm growth)
- Vallado, D. A., and Finkleman, D., "A critical assessment of satellite drag and atmospheric density modeling," *Acta Astronautica*, 2014, DOI 10.1016/j.actaastro.2013.10.005 (a revision of AIAA 2008-6442). Volume 95, pp. 141-165 is from memory; check it.
  - Its Table 2 gives an inherent density-model inaccuracy of **about 10-15% "or more"**. This directly supports ε0 = 0.15.
- Emmert, J. T., "Thermospheric mass density: A review," *Adv. Space Res.*, 56(5):773-824, 2015, DOI 10.1016/j.asr.2015.05.038. It is the standard review of empirical model errors and of how they grow during storms.
- Parker & Linares (2024, already cited): storm-time density can rise by more than an order of magnitude, and Ap was poorly forecast. This supports the β > 0 storm inflation.
- Suggested wording: "ε0 = 0.15 matches the ~10–15% quiet-time density-model error [Vallado & Finkleman 2014; Emmert 2015]; β = 0.3 per Kp unit above 3 is a prior, not fitted."

## 5. Related work a reviewer would expect (2022-2026)
- Caldas, F., and Soares, C., "Machine learning in orbit estimation: A survey," *Acta Astronautica*, 2024, DOI 10.1016/j.actaastro.2024.03.072 (arXiv:2207.08993). A survey of ML for orbit prediction and estimation, including uncertainty.
- Vanslette, K., Lay, A., Kusterer, D., and Schroeder, K., "Rapid and uncertainty quantified orbital propagation using uncertainty-aware AI," *AMOS Conf.* 2024. A deep ensemble with Gaussian negative log-likelihood that outputs multi-time covariances; no conformal guarantee.
- Escribano, G., Rajasekar, P., Khatri, Y., Sanjurjo-Rivo, M., and Setty, S., "Statistically consistent synthetic covariance to quantify operational uncertainty," *Proc. 9th European Conf. on Space Debris*, 2025 (SDC9 paper 350). Builds covariance from TLE time series with adaptive noise estimation and checks containment. **This is the closest operational competitor to cite.**
- Peng, H., and Bai, X., "Improving orbit prediction accuracy through supervised machine learning," *Adv. Space Res.*, 2018 (arXiv:1801.04856). Older than 2022, but it is the classic ML-correction baseline (volume and issue not confirmed).
- Ma et al. 2025 (arXiv:2511.06060) and Moody et al. 2026 are already cited.

## 6. Space-Track gp_history usage
- Rate limits, as quoted from Space-Track guidelines by the `spacetrack` Python library docs: **fewer than 30 requests per minute and 300 per hour**. Stream large responses to disk.
- Query form (standard REST pattern):
  `https://www.space-track.org/basicspacedata/query/class/gp_history/NORAD_CAT_ID/<id1>,<id2>,.../EPOCH/2025-04-01--2026-11-01/orderby/NORAD_CAT_ID,EPOCH/format/json`
  - Comma-separated ID lists and `A--B` ranges work for both NORAD_CAT_ID and EPOCH.
  - Pull in chunks of about 20-50 IDs per request and sleep at least 3 s between requests.
  - The existing `tools/fetch_data.py` design (20 IDs, 3 s sleep) fits within these limits.
- Login: POST to `https://www.space-track.org/ajaxauth/login`, then reuse the session cookie.
- I found no 2026-specific change; docs: https://spacetrack.readthedocs.io/en/latest/usage.html.
