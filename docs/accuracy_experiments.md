# Forecast accuracy experiments

## Method

This is a synthetic correctness check. Accuracy comparisons use the existing buffered folds on TRAIN outcomes through 2021. The objective is the mean of fold PR-AUC and top-10% capture. The 2021-to-2024, 2022-to-2025 and 2023-to-2026 TEST periods did not select any setting. The only later fitting was the explicitly requested forecast refit after the clean reports were written.

All rows below use the same development settings and seed 42. Start with the control command below. For each experiment, choose a new output directory and append the flags in the table.

```powershell
python forecast_pipeline.py --mode synthetic --samples 600 --fast --n-jobs 1 --output .cache/forecast-experiments/fast-control
```

| TRAIN run | Model | PR-AUC | Top-10% capture | Objective | Flags | Wall time (s) |
|---|---|---:|---:|---:|---|---:|
| Fast control | multi_horizon_rf | 0.7337 | 0.1661 | 0.4499 | None | 25.92 |
| Fast control | three_year_only_rf | 0.7276 | 0.1692 | 0.4484 | None | 25.92 |
| Persistence | multi_horizon_rf | 0.7337 | 0.1661 | 0.4499 | --persistent-labels | 24.77 |
| Persistence | three_year_only_rf | 0.7276 | 0.1692 | 0.4484 | --persistent-labels | 24.77 |
| Built probability | multi_horizon_rf | 0.5820 | 0.1746 | 0.3783 | --built-prob-threshold .75 | 17.60 |
| Built probability | three_year_only_rf | 0.5811 | 0.1500 | 0.3655 | --built-prob-threshold .75 | 17.60 |
| Neighborhood/NDVI/source | multi_horizon_rf | 0.7358 | 0.1676 | 0.4517 | --extra-features | 31.58 |
| Neighborhood/NDVI/source | three_year_only_rf | 0.7050 | 0.1603 | 0.4327 | --extra-features | 31.58 |
| 3:1 negative ratio | multi_horizon_rf | 0.5046 | 0.2525 | 0.3785 | --neg-ratio 3 | 33.19 |
| 3:1 negative ratio | three_year_only_rf | 0.5386 | 0.2668 | 0.4027 | --neg-ratio 3 | 33.19 |
| RF + HGB | multi_horizon_rf | 0.7337 | 0.1661 | 0.4499 | --ensemble | 33.45 |
| RF + HGB | three_year_only_rf | 0.7276 | 0.1692 | 0.4484 | --ensemble | 33.45 |
| RF + HGB | rf_hgb_ensemble | 0.7199 | 0.1639 | 0.4419 | --ensemble | 33.45 |
| Forecast-only refit | multi_horizon_rf | 0.7337 | 0.1661 | 0.4499 | --refit-final | 43.37 |
| Forecast-only refit | three_year_only_rf | 0.7276 | 0.1692 | 0.4484 | --refit-final | 43.37 |
| All accuracy options | multi_horizon_rf | 0.3387 | 0.2092 | 0.2740 | --persistent-labels --built-prob-threshold .75 --extra-features --neg-ratio 3 --ensemble --refit-final | 57.83 |
| All accuracy options | three_year_only_rf | 0.3685 | 0.2207 | 0.2946 | --persistent-labels --built-prob-threshold .75 --extra-features --neg-ratio 3 --ensemble --refit-final | 57.83 |
| All accuracy options | rf_hgb_ensemble | 0.3230 | 0.1818 | 0.2524 | --persistent-labels --built-prob-threshold .75 --extra-features --neg-ratio 3 --ensemble --refit-final | 57.83 |

Timings for the two or three rows in one run refer to the same end-to-end execution. The fast run caps CV candidates at 75 trees and the final forest at 100 trees. The ensemble CV mixes a full 100-tree fast RF with HGB. It is an additional comparison and does not replace the primary RF in the forecast. Run times overlapped with other checks and are indicative only.

The standalone full-size Phase 0 baseline is included for reference because it uses different tree counts:

- `multi_horizon_rf` used 500 selected trees and had PR-AUC 0.7342, top-10% capture 0.1653, and objective 0.4498.
- `three_year_only_rf` used 500 selected trees and had PR-AUC 0.7245, top-10% capture 0.1653, and objective 0.4449.

## Label diagnostics and forecast refit

- `persistent` changed 0 labels among jointly observed pixels and excluded 0 original labels, adding 0. Individual rule counts and follow-up years are in the run's `forecast_training_cohorts.csv`. Synthetic built land stays built, so persistence alone produces the expected zero change. The persistence unit test supplies temporary built classifications and missing follow-up data.
- `probability` changed 2,073 labels among jointly observed pixels and excluded 0 original labels, adding 0. Individual rule counts and follow-up years are in the run's `forecast_training_cohorts.csv`. Synthetic built land stays built, so persistence alone produces the expected zero change. The persistence unit test supplies temporary built classifications and missing follow-up data.
- `combined-cv` changed 2,073 labels among jointly observed pixels and excluded 0 original labels, adding 0. Individual rule counts and follow-up years are in the run's `forecast_training_cohorts.csv`. Synthetic built land stays built, so persistence alone produces the expected zero change. The persistence unit test supplies temporary built classifications and missing follow-up data.

A change to the label rule or the negative ratio also changes the meaning or class balance of the CV rows. The experimental scores describe their respective data, so compare the options on common validation observations and labels before choosing a real-data configuration.

The refit-only run and the control had identical TEST cohort and pooled metrics, clean calibration and CV results. The production model used the frozen hyperparameters and spatial block size on 27 labeled transitions with endpoints through 2026. It has its own calibration and sample digest. The manifest identifies it as `refit_through_2026` and records `held_out_metrics: null`.

A second combined run also exercised `--select-fraction .8` and `--eval-negative-fraction .75` alongside every accuracy option. The Streamlit app loaded this run with notices for skipped stages, weighted evaluation, and the forecast refit.

## Weighted evaluation check

The weighted run scored the same fast models using 75% of negatives per reflectance stratum. Both forests retained their full estimated population and event counts. These are maximum absolute differences across both forests, three cohorts, and the pooled results.

| Metric | Maximum absolute difference |
|---|---:|
| PR-AUC | 0.001443 |
| ROC-AUC | 0.002125 |
| Brier score | 0.000046 |
| Top-5/10/20% precision | 0.002275 / 0.002844 / 0.000767 |
| Top-5/10/20% capture | 0.003591 / 0.008977 / 0.004975 |
| Top-5/10/20% lift | 0.071789 / 0.089736 / 0.024874 |

## Real-data follow-up

- Start with persistence and the neighborhood predictors. Confirm label coverage and compare their effects on common buffered validation folds using real data. Check the built-probability rule separately where that band is available.
- Compare 1:1 and 3:1 sampling with the same validation prevalence and evaluate RF and RF+HGB using matched RF tree counts. Review calibration as well as PR-AUC and top-area capture.
- Evaluate a refit policy using an earlier simulated cutoff and later reserved outcomes before trusting a production refit. The through-2026 refit cannot be judged by the existing TEST periods.
- Additional road/OSM or SAR layers would plug into `anchor_predictors()` and the matching `feature_dates()` checks. They need their own dated source coverage. Existing dated roads can still be provided separately.

Live export was not run. The cache tests mock the year export, verify a cache hit avoids download, and verify parameter changes and raster corruption trigger a new export. The synthetic runs validate the end-to-end code paths.
