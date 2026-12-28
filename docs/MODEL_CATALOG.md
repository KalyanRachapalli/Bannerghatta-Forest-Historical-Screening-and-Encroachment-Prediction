# Model catalog

Reviewed at `c686a27`. This catalog covers the historical screening/susceptibility application and the separate 2026–2029 forecast CLI. Estimator settings come from the reviewed source and the installed scikit-learn **1.9.1** environment (NumPy 2.5.5, SciPy 1.18.1, joblib 1.6.0 and threadpoolctl 3.8.0). **INFERRED** means a calculation or interpretation. **UNKNOWN** means the source and inspected artifacts do not establish the value. TEST results come from existing files.

**Source key.** [P · forecast_pipeline.py](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/forecast_pipeline.py), [F · forecast_model.py](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/forecast_model.py), [X · forecast_experiments.py](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/forecast_experiments.py), [A · forecast_features.py](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/forecast_features.py), [D · forecast_data.py](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/forecast_data.py), [U · forecast_uncertainty.py](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/forecast_uncertainty.py), [H · ml_model.py](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/ml_model.py), [T · temporal_model.py](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/temporal_model.py), [C · config.py](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/config.py), [UI · forecast_ui.py](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/forecast_ui.py). The earlier [pipeline deep dive](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/docs/PIPELINE_DEEP_DIVE.md) describes `b87a391`. Current source governs this catalog.

## Part 1 · Master table

**Data and count key.** `M` is clean MAIN TRAIN (12 cohorts, 1–3 years, outcomes through 2021). `Y` is its three-year subset. Default cap 5,000 per cohort gives maxima 60,000/15,000. At the saved 600 cap, M/Y contain **5,258/1,786** rows. `R` is the refit (27 cohorts through 2026, maximum 135,000 at the default cap, **11,834** at 600 on the same synthetic input). `F_M`, `F_Y`, `F_R` are usable buffered folds, **6 each** here. `T_M`, `T_Y` are final RF tree counts, **500 each** in the normal saved run. `H_i` is the actual HGB iterations in fit i, one tree per binary boosting iteration. The historical `S` sample uses the selected comparison dates with a default 5,000 cap and **3,564** rows in the saved synthetic 20 m run. Historical `K` is usable spatial CV folds, **9** in that run. Parameters, features, branch conditions and inherited defaults are detailed in Parts 2 and 4. (P `_train_samples()`, 105–158, `run_forecast()`, 324–403, 561–577. A `TRAIN`/`TEST`/`REFIT`, 18–22. H `train_spatial_model()`, 411–455.)

| Name or role | Class, creator and purpose | Training data / features | Parameters, trees and fits | Persistence and scoring |
|---|---|---|---|---|
| Block-size pilot | Scaled `LogisticRegression`, F `residual_block_size()` 155–184, spatial-design pilot | M first usable 500 m fold, all columns, 2,781 train / 1,502 validation rows here | `max_iter=400`, 0 trees, 0–1 fit | Discarded. Residual scores for variogram only |
| MAIN and THREE RF candidates | `RandomForestClassifier`, F `select_forest()` 267–307, selection folds | M and Y separately, all columns, split-specific rows | C1–C4 or W1–W8 below, 200–500 nominal trees, 4 × (6 + 6) = 48 default fits | Fold estimators discarded. TRAIN CV results retained |
| Calibration RF folds | RF, F `calibrate()` 323–329, cross-fit fallback | Same design and columns as target estimator, R for refit | Selected RF parameters, F_M, F_Y or F_R fits per uncached design. Zero clean fallback fits in normal run | Temporary OOF, TRAIN only for clean models |
| `multi_horizon_rf` | RF, P `run_forecast()` 387–404, final TEST model and usual forecast | All M rows and columns | Selected MAIN configuration, 1 × T_M | Saved unless refit replaces it. TEST and 2026 inference |
| `three_year_only_rf` | RF, P `run_forecast()` 373–404, horizon comparator | All Y rows and columns | Independent THREE winner, 1 × T_Y | Memory only, TEST |
| MAIN / THREE Platt | `LogisticRegression()`, F `calibrate()` 323–337, probability calibration | Horizon-three OOF subset, one logit predictor, 1,786 rows each here | 0 trees, 2 fits | Both parameter sets in evaluation. MAIN’s in normal joblib. Applied in TEST |
| `logistic_regression` | Scaled logistic, F `fit_benchmarks()` 407–423 | All M and all columns | `max_iter=400`, 0 trees, 1 fit | Memory only, TEST |
| `d_edge_only` / `d_road_only` | Scaled logistic, same factory, single-driver benchmarks | All M, respectively `d_edge` or `d_road` | Same logistic, 1 fit each when column exists. Both here | Memory only, TEST |
| `hist_gradient_boosting` | `HistGradientBoostingClassifier`, F `hgb_classifier()` 379–380, 407–423, benchmark | All M and columns | 100 maximum rounds or tuned setting, 1 standalone fit if enabled | Memory only, raw TEST when standalone |
| Forecast `without_*` | RF, F `fit_benchmarks()` 417–423, feature ablations | All M, one named column removed | MAIN configuration with optional tree override, 5 + road-present fits, 6 × 500 here | Memory only, raw TEST |
| Block-sensitivity RF | RF, F `block_sensitivity()` 362–376, spatial sensitivity | M at 1/2/5 km, all columns | T_M per newly fitted fold, 5 + 0 + 0 here | Discarded, raw TRAIN OOF and bootstrap |
| `rf_hgb_ensemble` and its Platt | `AveragedClassifier` and logistic, F 383–404 and P 468–477 | M all columns. Platt uses blended horizon-three OOF logits | Reuses final RF/HGB when present. 2F_M fold component fits + 1 logistic + 1 HGB if absent | Memory only. TEST with dedicated calibration |
| Forecast-only refit | RF and Platt, P `run_forecast()` 556–588 | All R and columns. Platt uses horizon-three refit OOF | F_R fold RFs + 1 RF + 1 logistic, (F_R + 1)T_M trees | Replaces normal forecast joblib. 2026 inference, no held-out scores |
| Temporal, spacing, feature, TOA and label variants | RFs, X 22–89, 172–245 and P 409–467, TRAIN diagnostics | M/Y or TRAIN variants, columns and row treatments below | One selected/prespecified RF per eligible fold per variant | Discarded, TRAIN CV only |
| HGB tuning folds | Warm-start HGB, X `tune_hgb()` 91–126, TRAIN hyperparameter selection | M, all columns, buffered splits | F_M default comparator fits + one fit call per checkpoint per candidate/fold | Fold models discarded. Selected setting can feed HGB benchmark/ensemble |
| Calibration study | Logistic, year-plus-logistic and `IsotonicRegression`, X `calibration_cv()` 129–169 | MAIN horizon-three TRAIN OOF, calibration inputs below | 3 fits per usable calibration split, 0 trees | Discarded, TRAIN reliability and Brier diagnostics |
| Historical initial holdout RF | RF, H `train_spatial_model()` 460–492, fallback holdout estimator | S minus held blocks, purged when feasible, all historical columns | 100 trees, 1 fit | Replaced when search succeeds. Otherwise supplies same-period holdout scores |
| `random_forest_all_features` | RF, H `train_spatial_model()` 523–554, spatial CV | S outer-training subset further split by buffered blocks, all columns | 100 trees, depth 10, leaf 2, K fits | Discarded; spatial CV and TOA stratification |
| Historical search and holdout winner | RF through `RandomizedSearchCV`, H 585–608 | S outer training, all columns | 4 × min(5,K) candidates + one winner refit if successful | Memory only. Search CV then same-period spatial holdout |
| Historical logistic, HGB and random control | Plain logistic, HGB and `DummyClassifier`, H 555–576 | Same folds as spatial CV. One column for distance-only, all for others | K per available comparator. Logistic and dummy 0 trees, HGB ≤100 per fit | Discarded, historical spatial CV |
| Historical group and single-column ablations | RF, H `train_spatial_model()` 510–522, 564–576 | Same folds, group/column exclusions below | 100 trees per fit, K × applicable exclusions, 9 × 13 here | Discarded, historical spatial CV |
| Historical sensitivity RF | RF, H `_block_sensitivity()` 367–408 | S, new held blocks at 1/2/5 km, all columns | Winning/fallback configuration. 1 per feasible size, 3 here | Discarded, alternate holdouts and bootstrap |
| Historical production susceptibility | RF, H `train_spatial_model()` 642–646, `run_susceptibility_model()` 804–826 | All S and historical columns | Search winner or 100/depth 10/leaf 2, 1 fit | `random_forest.joblib`. Scores historical map. Reported holdout is for the separate validation estimator |
| Historical `vegetation_loss` and `built_up` | Two RFs, H `train_domain_model()` 649–689, 827–851 | Domain-specific samples, historical columns. At 20 m synthetic, 3,948/3,971 sampled | 100 trees each, up to 2 fits | Separate joblibs/maps, same-period domain holdouts when feasible |
| Historical `with_toa_fallback` / `sr_only` | Two optional groups of RF candidates, T `evaluate_temporal_series()` 208–253 | Requested horizon TRAIN ending by 2020, five temporal predictors | Per eligible arm, 3 candidate fits totaling 400 trees or one 100-tree fallback | Discarded. Validation and 2023→2026 TEST metrics. No map |
| Historical spectral trends in forecast inputs | Analytical least-squares slope, A `_prior_features()` 106–146, predictor transform | Earlier annual NDVI/NBR/BSI per pixel, up to five seasons | Three slopes per eligible anchor pixel, zero where time variance is absent, 0 classifier fits | Only derived feature values. No independent TEST or model file |

Dynamic World is a supplied land-cover source. Hansen is a reference layer. Screening thresholds, persistence, cause rules and raster/vector aggregation are outside the fitted-classifier counts. (D `_export_year()` 52–95. H `run_susceptibility_model()` 940–969. P `run_forecast()` 578–611.)

## Part 2 · Per-model deep dive

### Shared forecast data, predictors, fitting and scoring

- **Labels and cohorts.** TRAIN is 2016→2017/18/19, 2017→2018/19/20, 2018→2019/20/21, 2019→2020/21, 2020→2021. At a usable anchor pixel, the land-cover class must be trees. At the endpoint, valid observed built class is 1, another observed class is 0. Live cover is the argmax across mean Dynamic World class probabilities, requiring at least three observations and a winning score of at least 0.5. Optional TRAIN rules are built probability ≥ the supplied threshold and/or persistence in the following observed year when within cutoff. Missing follow-up at an eligible year can exclude positives. Reserved TEST always uses endpoint argmax in 2021→2024, 2022→2025 and 2023→2026. (A `TRAIN`, 18–22, `anchor_predictors()`, 191–225, `_endpoint()` / `labeled_outcomes()`, 228–289. D `_export_year()`, 52–95. P `_evaluate()`, 162–176.)
- **Sampling.** Per cohort, permute the two classes with seed `42 + 10 × anchor + horizon`, alternate negative then positive candidates, and reject any point strictly closer than 30 m to a retained sample by default. With cap n and negative:positive ratio r, target positives are min(floor(n/(r+1)), floor(available negatives/r), available positives). Trim to the feasible exact ratio, 1:1 by default, then concatenate cohorts. MAIN has 1,558/1,914/1,786 rows by horizon in the saved 600 run. THREE contains the last group. `horizon_years` is set per row and to 3 at every TEST/forecast pixel. Optional cross-cohort dedup keeps the first retained exact coordinate in cohort order and rebalances, so it can remove more rows than the duplicate count. (A `thin_sample()`, 292–318. P `_train_samples()`, 105–158, `run_forecast()`, 366–374, 578–586. X `drop_cohort_duplicates()`, 68–89.)
- **Feature order.** Base columns are `d_edge`, `d_built`, `d_boundary`, `slope`, `elevation`, `aspect_sin`, `aspect_cos`, `hist_loss_rate`, `ndvi`, `nbr`, `bsi`, `ndvi_trend`, `ndvi_std`, `nbr_trend`, `nbr_std`, `bsi_trend`, `bsi_std`, `history_years`, `rain_anomaly`, `horizon_years`. Dated January–April roads append `d_road` (automatically supplied in synthetic CLI mode). Optional extras then append `built_fraction_100m`, `built_fraction_250m`, `built_fraction_500m`, `forest_loss_rate_100m`, `forest_loss_rate_250m`, `forest_loss_rate_500m`, `ndvi_slope_last_3`, `ndvi_declines_last_3`, `anchor_toa`. Dated predictors end before May 1 of the anchor year. (A `FEATURES`, 24–32, `read_roads()` / `feature_dates()`, 35–83, `_extra_predictors()` / `anchor_predictors()`, 157–225. P `run_forecast()`, 353–361, `main()`, 662–673.)
- **Analytical feature fits.** Per pixel and index, earlier-year spectral values contribute sums, squares and time cross-products. The trend is the ordinary least-squares slope with an implied intercept, `cov(time,index)/var(time)`, with zero when the denominator is zero. `*_std` is the population standard deviation of valid observations. `hist_loss_rate` counts tree→non-tree transitions over eligible tree opportunities and uses −1 when there is no denominator. These features use the previous five calendar seasons at most. Short recent NDVI slope uses anchor-to-prior differences over one or two years. There is no saved transform object for these features. (A `_prior_features()`, 106–146, `_extra_predictors()`, 157–188.)
- **Buffered TRAIN CV.** Group on floor(projected xy / block metres). Permute unique groups with seeds 42 and 43 for two repeats, use up to three GroupKFold splits per repeat, purge training points whose nearest validation point is less than half a block away and discard folds with either class missing on either side. First usable shared size is taken from preferred, 1,000, 500, 250 m and must support two usable folds on both M and Y. The saved run uses **500 m blocks, 250 m purge**. OOF predictions are averaged per row across repeats. Objective is mean across folds of `(average_precision + top_10_capture)/2`. The reported objective SD is the population SD of fold objectives. (F `buffered_folds()`, 135–152, `shared_block_size()`, 187–195, `_fold_scores()` / `objective_summary()`, 211–264.)
- **Workers and seeds.** The RF factory supplies `random_state=42`. On the inspected 16-CPU environment, auto uses two RF workers at ≤1,000 requested samples, four otherwise, and six selection-fold workers. The formulas cap auto workers at available CPUs minus one with a floor of one. Positive `--n-jobs` is capped at available CPUs and sets both counts. The outer model context limits native libraries to min(RF workers, 2). Candidate × fold jobs run in ordered joblib threads, one tree worker and one native thread per task when fold parallelism is active. Sequential cross-fits use the estimator’s configured workers unless the study explicitly sets one. **INFERRED:** seed/split reproducibility does not guarantee bitwise identical floating-point accumulation across runtimes. (P `run_forecast()`, 324–345, 380–403, 558–586. F `forest()`, 198–208, `_candidate_predictions()`, 224–241, `predict()`, 437–466.)
- **TEST scoring.** Score shared feature batches of up to 30,000. For MAIN, THREE and the ensemble, transform the raw positive-class score via their own calibrators. Other comparators use raw positive-class scores. Evaluate all observed endpoint pixels by default. Optional negative subsampling keeps all positives, samples negatives separately by TOA stratum using seed `42 + anchor`, and weights retained negatives by inverse inclusion. Average precision, ROC-AUC, Brier and top-area precision/capture/lift use stable descending scores and ceil(fraction × area in pixels). Lift is precision divided by event prevalence. Pooled evaluation concatenates pixel-periods and casts predictions to float32. Calibrated models also emit 5%-step gain/lift and up to ten reliability bins. (P `_evaluate()`, 162–217. F `model_metrics()` / `evaluation_sample()`, 54–126, `predict_comparisons()`, 469–481.)
- **Installed defaults.** RF inherits Gini, `min_samples_split=2`, `min_weight_fraction_leaf=0`, `max_leaf_nodes=None`, `min_impurity_decrease=0`, bootstrap on, OOB off, `max_samples=None`, `ccp_alpha=0`, `monotonic_cst=None`, warm start off and verbosity 0 unless overridden. Where a constructor leaves depth, features or leaf size unset they are `None`, `"sqrt"`, and 1. Logistic defaults are `solver="lbfgs"`, `C=1`, `l1_ratio=0`, `dual=False`, `tol=0.0001`, `fit_intercept=True`, `intercept_scaling=1`, `class_weight=None`, `random_state=None`, `max_iter=100`, `n_jobs=None`, `warm_start=False`, `verbose=0`, and installed signature `penalty="deprecated"`. `StandardScaler()` uses `copy=True`, `with_mean=True`, `with_std=True`. HGB defaults are log loss, rate 0.1, 100 rounds, 31 leaves, depth unrestricted, minimum leaf 20, L2 0, all features, 255 bins, `categorical_features="from_dtype"`, no monotone/interaction constraints, warm start off, early stopping `"auto"`, loss scoring, internal validation fraction 0.1, patience 10, tolerance 1e−7, no class weights and verbosity 0. With these calls, the installed HGB fit enables automatic early stopping only above 10,000 rows. The code’s standard HGB constructor supplies seed 42. **UNKNOWN:** actual iterations on arbitrary larger datasets. (Installed constructor signatures and `BaseHistGradientBoosting.fit`. F `forest()`, 198–208, `calibrate()`, 323–337, `hgb_classifier()` / `fit_benchmarks()`, 379–423.)

### Block-size pilot

1. **What and why.** Scaled logistic regression estimates the spatial dependence of residuals.
2. **Data and labels.** First usable M fold at 500 m, using the shared sampling and label rules.
3. **Features.** All active columns.
4. **Hyperparameters.** `StandardScaler()` and `LogisticRegression(max_iter=400)`.
5. **Training.** One fit. Seed 42 selects up to 1,600 validation rows.
6. **Validation.** Compute (y-p) and half squared residual differences at lags 250/500/1,000/2,000/3,000/5,000 m. Use bins spanning 0.7–1.3× lag with at least 30 pairs. The first reaching 95% of residual variance suggests a range, floored at 500 m. The joint feasibility check follows.
7. **Calibration.** Raw logistic scores.
8. **TEST and 2026.** Neither scores the pilot.
9. **Outputs.** Lags, sill, preferred range and shared-size diagnostics in the evaluation.
10. **Strengths and risks.** **INFERRED:** cheap estimate, sensitive to sparse bins and the first fold. With no usable pilot fold it proposes 500 m. (F `residual_block_size()` / `shared_block_size()`, 155–195. P 374–379, 510–517.)

### Random Forest candidates

1. **What and why.** Separate grids select MAIN and THREE settings.
2. **Data and labels.** M/Y with shared TRAIN labels. Optional `--select-fraction` samples each fold’s two training classes without replacement, using per-class ceiling and seed 42.
3. **Features.** All active columns.
4. **Hyperparameters.** Grid overrides below, plus the RF factory and inherited defaults above.

| Grid row | Trees | Depth | Min leaf | Max features | Class weight | Max samples |
|---|---:|---:|---:|---|---|---:|
| C1 | 200 | 12 | 4 | sqrt | None | None |
| C2 | 300 | 18 | 8 | 0.7 | balanced_subsample | None |
| C3 | 400 | None | 12 | sqrt | balanced | None |
| C4 | 500 | 10 | 16 | 0.8 | None | None |
| W1 | 200 | 6 | 4 | 0.5 | None | 0.7 |
| W2 | 250 | 8 | 6 | 0.8 | balanced | 0.7 |
| W3 | 300 | 12 | 6 | sqrt | None | 0.8 |
| W4 | 300 | 16 | 14 | 0.5 | balanced_subsample | 0.8 |
| W5 | 350 | None | 6 | 0.7 | balanced | 0.9 |
| W6 | 400 | 12 | 20 | 1.0 | None | 0.7 |
| W7 | 450 | 18 | 4 | 0.8 | None | 0.9 |
| W8 | 500 | None | 20 | 0.7 | balanced_subsample | 0.8 |

5. **Training.** Fresh forest per candidate/fold. `--halving` screens at a quarter of the requested row fraction and ceil(selection tree budget/4), then refits two survivors from scratch at the requested budget. `--wide-search` adds W1–W8 and forces halving. `--select-trees` caps selection fits.
6. **Validation.** Shared buffered CV and objective. Ties pick the earlier grid entry. C4 won both saved 600 designs.
7. **Calibration.** Raw scores. Full winning OOF at full row fraction can feed Platt or matching-size sensitivity.
8. **TEST and 2026.** These use fresh finals.
9. **Outputs.** Parameters, fold and pooled OOF metrics, screening records when applicable.
10. **Strengths and risks.** **INFERRED:** halving lowers the initial tree budget and can discard the exhaustive winner. Winning CV may be optimistic. (F `CANDIDATES`, 19–35, `_subsample_folds()` through `select_forest()`, 243–307. P 380–401, 510–521.)

### MAIN and THREE final forests

1. **What and why.** MAIN pools horizons; THREE isolates three-year training.
2. **Data and labels.** All M or all Y rows respectively, with shared TRAIN rules.
3. **Features.** All active columns. Horizon varies in MAIN and is constant in THREE.
4. **Hyperparameters.** Independent winners. `--fast` caps finals at 100 trees and resets reusable OOF.
5. **Training.** One fresh fit per design under the shared RF worker/seed policy.
6. **Validation.** TRAIN candidate CV and three clean TEST cohorts.
7. **Calibration.** Independent horizon-three Platt transforms.
8. **TEST and 2026.** Both score TEST at horizon 3. MAIN normally scores 2026 in 30,000-row batches. It computes tree mean and variance `max(0,mean(p²)−mean(p)²)`, applies Platt to the mean and ranks calibrated scores as `100×(average rank−0.5)/N`.
9. **Outputs.** Both appear in TEST reports. Clean MAIN supplies impurity importance and normally the joblib, probability/rank/variance rasters and patrol zones.
10. **Strengths and risks.** **INFERRED:** MAIN has more events but can learn a distorted horizon relationship. THREE is target-matched with less data. Neither enforces increasing risk with horizon. (P `run_forecast()`, 373–404, 505–522, 558–611. F `predict()`, 426–466.)

### Platt calibration for MAIN, THREE, ensemble and refit

1. **What and why.** Estimate satellite-proxy conversion probabilities from raw RF or blend scores.
2. **Data and labels.** Covered horizon-three OOF only. Saved MAIN and THREE each use 1,786 rows, sampled positive share 0.5 and observed-area event rate 0.03415076. Area rate is total positive/observed three-year pixel-periods.
3. **Features.** `logit(clip(raw_score,1e-6,1−1e-6))`.
4. **Hyperparameters.** Unscaled `LogisticRegression()`, defaults above.
5. **Training.** One logistic per target. Regenerate buffered RF OOF if necessary. The ensemble passes blended OOF. The refit generates fresh R OOF.
6. **Validation.** Clean Platt fits on TRAIN OOF. The optional study adds separate calibration splits.
7. **Calibration.** `offset=logit(area rate)−logit(sampled rate)`. Apply `expit(intercept+coefficient×clipped_logit+offset)`. Saved intercept/slope/offset: MAIN 0.119949/0.927082/−3.342223, THREE −0.015438/0.980757/−3.342223.
8. **TEST and 2026.** MAIN/THREE/ensemble each transform their TEST scores. Forecast uses the deployed RF’s transform.
9. **Outputs.** Six fields: `intercept`, `coefficient`, `offset`, `training_area_prevalence`, `sampled_prevalence`, `oof_pixels`. The joblib stores deployed fields as a dictionary.
10. **Strengths and risks.** **INFERRED:** prior correction assumes the conditional score relationship transfers. Reusing selection OOF can bias calibration diagnostics. The coefficient is unconstrained. (F `Calibration.apply()` / `calibrate()`, 310–337. P `_three_year_area_rate()`, 282–285, 394–401, 468–477, 510–517, 558–589.)

### Forecast benchmark and ablation estimators

1. **What and why.** Compare algorithms, single drivers and feature removals.
2. **Data and labels.** All M rows with the same TRAIN rules as MAIN.
3. **Features.** Logistic and HGB use all columns. `d_edge_only` and `d_road_only` use their named column alone. `without_d_road`, `without_d_edge`, `without_d_built`, `without_d_boundary`, `without_slope` and `without_hist_loss_rate` remove the suffix column.
4. **Hyperparameters.** Scaled logistic uses `max_iter=400`. HGB uses seed 42 and defaults above or tuned settings below. Ablations use MAIN parameters plus optional `--ablation-trees` override.
5. **Training.** One fit per available comparison. `--fast` and `--skip-benchmarks` skip all. `--skip-ablations` skips the removal forests.
6. **Validation.** TEST for enabled benchmarks. Opt-in HGB tuning uses TRAIN CV.
7. **Calibration.** Raw scores for standalone comparators.
8. **TEST and 2026.** Shared TEST batches. No comparator supplies the map directly.
9. **Outputs.** TEST results and pooled intervals. HGB can also feed the ensemble.
10. **Strengths and risks.** **INFERRED:** one-driver baselines are interpretable. Raw Brier reflects the sampled prior. Ablations do not retune and correlated features can substitute. (F `hgb_classifier()` / `fit_benchmarks()`, 379–423. P 339–345, 443–484.)

### Forecast block-sensitivity forests

1. **What and why.** Recheck MAIN under different spatial designs.
2. **Data and labels.** M, with buffered folds at 1/2/5 km.
3. **Features.** All M columns.
4. **Hyperparameters.** Effective MAIN winner.
5. **Training.** One clone per feasible fold, with compatible OOF reuse at a matching block size. Synthetic 500 m selection did not match; only 1 km was feasible, with five fits.
6. **Validation.** Cluster bootstrap covered OOF blocks 200 times with seed 42. Discard one-class draws and take percentiles 2.5/97.5 for PR-AUC, ROC-AUC and top-10% capture.
7. **Calibration.** Raw OOF scores.
8. **TEST and 2026.** Sensitivity is TRAIN only. Separate TEST intervals jointly draw physical blocks across dates/models and report paired MAIN−THREE differences.
9. **Outputs.** Evaluation and `block_size_sensitivity.csv`, including unavailable/skipped status.
10. **Strengths and risks.** **INFERRED:** tests dependence on spatial scale; resampling frozen scores omits training variability. (F `bootstrap_intervals()` / `block_sensitivity()`, 340–376. U `pooled_intervals()` / `paired_intervals()`, 36–76. P 478–484, 525–553.)

### RF+HGB ensemble

1. **What and why.** Averages raw RF and HGB positive scores 50/50.
2. **Data and labels.** M with MAIN’s TRAIN rules.
3. **Features.** All active columns for both.
4. **Hyperparameters.** MAIN winner and default or tuned HGB. Blend weight fixed.
5. **Training.** Reuse fitted finals where available. Fit a full HGB when absent. Per fold, clone and fit two component estimators.
6. **Validation.** Buffered TRAIN CV objective on raw blend OOF; separate clean TEST.
7. **Calibration.** One Platt fit on three-year blended OOF, not on calibrated MAIN scores.
8. **TEST and 2026.** TEST comparator only.
9. **Outputs.** `rf_hgb_ensemble` TEST, CV and calibration fields; no blend in deployed joblib.
10. **Strengths and risks.** **INFERRED:** may combine complementary errors at extra training cost. Fixed weights need not generalize. (F `AveragedClassifier`, 383–404. P 468–477, 556–589.)

### Forecast-only refit and deployed joblib

1. **What and why.** `--refit-final` trains on more recent outcomes after clean reporting.
2. **Data and labels.** R, all 1/2/3-year transitions starting 2016–2025 and ending by 2026. Same spacing and label options. At cap 600 there are 11,834 rows and 4,664 at horizon 3.
3. **Features.** MAIN’s columns. Dated-road refits also require 2024 and 2025 files.
4. **Hyperparameters.** Reuses effective MAIN settings and clean block size. No new search.
5. **Training.** Fresh R fold RFs, one Platt and one full R RF.
6. **Validation.** R OOF supplies calibration. The metadata sets `held_out_metrics=None`.
7. **Calibration.** Same Platt formula on R three-year OOF and R’s observed area prevalence.
8. **TEST and 2026.** Clean TEST scores precede refitting. R’s RF/Platt score 2026 at horizon 3.
9. **Outputs.** Compress-3 `model/forecast_rf.joblib` contains exactly `estimator` (fitted MAIN or refit RF), `calibration` (six scalars) and `metadata`. Metadata records schema/provenance, cohort lists/inference years, seed/cap/spacing, columns, both selected settings, block/gap sizes, clean-sample hash, versions, input hashes, ESZ/road settings, cache key and execution. Refit adds cohorts, cutoff, sample count/hash and null held-out metrics. `forecast_model_metadata.json` mirrors metadata. No THREE or HGB estimator, feature data, OOF array or fitted logistic object is stored.
10. **Strengths and risks.** **INFERRED:** recent labels may help transfer, but the clean model’s TEST results and importance do not evaluate the saved refit. (A `REFIT`, 21–22, `read_roads()`, 35–50. P 492–524, 556–611. UI `_reports()`, 40–53, `render_forecast_tabs()`, 230–262.)

### Additional TRAIN-only fitted experiments

These use selected effective MAIN settings for RF studies except the temporal study, which prespecifies C1. TREE capacity, fit counts and scoring depend on eligible variant folds. Every study reports raw fold objectives unless a calibration transformation is its subject. Study estimators are discarded. (X `temporal_cv()`, 37–59, `tune_hgb()` through `compare_labels()`, 91–244. P `run_forecast()`, 394–477.)

| Study / purpose | Data, predictors, fit and validation | Calibration, outputs and specific risk |
|---|---|---|
| `--temporal-cv` | M and Y separately, all columns. C1 with 200 trees or 100 in fast. Fit per matched spatial split and per forward split. Train endpoint ≤ Y, validation anchor ≥ Y+2, outcomes ≤2021 and both classes. | Raw TRAIN CV only. Reports per-split boundary years and scores. No forward THREE fold on this archive. **INFERRED:** different fold populations preclude treating forward-minus-spatial as a gain. X `forward_folds()` / `temporal_cv()` 22–59. |
| `--cross-cohort-spacing` | Before/after dedup and class rebalancing, all columns. One RF per usable spatial fold in both populations for the diagnostic. The switch also changes the clean and optional refit training inputs. | Raw diagnostic scores and duplicate counts. Final models still follow their normal calibration. **INFERRED:** changing both fitted and validation populations complicates attribution. X `duplicate_counts()` / `drop_cohort_duplicates()` 61–89. P 366–374, 454–463, 568–569. |
| `--feature-study` | M expanded to optional columns, same matched folds. Six variants: base, all extras, and removal of built fractions, loss rates, both NDVI trend columns, or anchor TOA. | Raw TRAIN CV. Map features are controlled by `--extra-features`; study results identify no external feature validation. X `compare_features()` 181–191. P 409–422. |
| `--toa-study` | M control, same columns plus five anchor flags `toa_red`, `toa_nir`, `toa_swir1`, `toa_swir2`, `toa_blue`, control with TOA-tagged fold-training rows dropped, and control with training-only weights `2^((endpoint−2021)/2)`. Tag includes anchor/history or endpoint provenance, plus any flagged anchor band. | Raw matched-validation TRAIN scores. Missing flags skip that variant and unusable filtered folds may need a matched control. **INFERRED:** simulator shares one mask across the five bands. D `BAND_TOA` 34, `generate_demo()` 236–282. X `compare_toa()` 194–216. P 117–140. |
| `--label-study` | Same sampling for separate TRAIN targets: argmax, persistence and thresholds 0.55/0.70/0.85; fitted per usable spatial fold. Probabilities need the optional input band. | Raw TRAIN metrics and changed/excluded/added label counts. Reserved TEST uses argmax; variant objectives may compare different prevalence and events. X `compare_labels()` 219–244. |
| `--tuned-hgb` | M all columns, buffered splits. Baseline default HGB per fold. Candidate (rate, max leaves, L2) values (0.10,31,0), (0.06,15,0.5), (0.15,15,1), (0.10,7,2). Seed 42, warm starts, internal early stopping disabled. Evaluate at 20/40/60/80/100 rounds, stop a candidate after two consecutive non-improving checkpoints. | Raw TRAIN objective chooses setting and round count. Standalone HGB stays raw on TEST; blend follows its own Platt. **INFERRED:** using the tuning folds to report the winning score is optimistic. X `tune_hgb()` 91–126. P 443–452, 468–475. |
| `--calibration-study` | Horizon-three MAIN OOF rows, re-split spatially. Per fold fit plain logistic on clipped logit, logistic on logit plus `(anchor−2016)/5`, and isotonic regression on raw scores (`out_of_bounds="clip"`, inherited increasing=True, y_min/y_max=None). No trees. | Apply fold training prior shift. Reweight validation classes to the TRAIN-area prior for Brier/reliability and report the raw ranking objective on validation labels. Operational Platt stays in place. **INFERRED:** meta-folds share an earlier RF OOF pool and the study is not fully nested. X `calibration_cv()` 129–169. P 394–408. |

### Historical susceptibility, its holdout RF, search and production RF

1. **What and why.** Rank locations for retrospective susceptibility against rule-generated vegetation-loss or built-up change. The core application calls `run_model_stage()` → `run_susceptibility_model()` → `train_spatial_model()`.
2. **Data and labels.** Positive is the cleaned screening union. Screening defaults use past NDVI ≥0.4 and dNDVI ≤−0.15 for loss, and dNDBI ≥0.10 with dNDVI ≤−0.10 for built-up. Stable negatives require finite usable data, NDVI ≥0.40 and dNDVI >−0.05, relaxed to ≥0.30 and >−0.10 only when needed. Prefer negatives ≥100 m from positives when available. With default cap 5,000, target 2,500 per class, independently capped per block at ceil(10% of class target) and independently spaced at max(30 m, 3 pixels). Result may be imbalanced. Saved synthetic 20 m run used 2023→2026, 3,564 sampled pixels and 606 holdout pixels. Exact post-purge fit rows for every clone are **UNKNOWN** from the report alone.
3. **Features.** Ordered saved features are `distance_to_roads_m`, `distance_to_forest_edge_m`, `distance_to_built_up_m`, `slope_deg`, `ndvi_baseline`, `ndbi_baseline`, `distance_to_buffer_edge_m`, `historical_clearing_proximity_m`. Roads are optional and current-vintage. Boundary and pre-2023 historical clearing columns depend on inputs/cutoff. Baseline spectral means and forest/built distances use pre-`t0` spectral history.
4. **Hyperparameters.** Initial holdout RF uses 100 trees, balanced class weights, seed 42 and one job, with other RF defaults above. Spatial CV baseline uses 100/depth 10/leaf 2, balanced, one job, seed `42 + repeated_fold_index`. Search draws four combinations from trees [100,150,200], depth [None,8,12], leaf [1,2,4], features [sqrt,0.8], using the balanced base RF, seed 42, one job, ROC-AUC, at most five buffered splits, `refit=True`, `error_score="raise"`. Production takes the winner or 100/depth 10/leaf 2 fallback. The saved synthetic winner is 150/depth 8/leaf 1/sqrt.
5. **Fit.** Fit the initial RF before search. The successful search refits its best candidate on outer training and takes over holdout scoring. Fit a separate production RF on all S after validation. Scaler fits are absent in these RFs.
6. **Validation.** Historical block size uses a binary-label nearest-neighbor variogram: seed 42, up to 8,000 labeled pixels, up to eight neighbors, 250 m lag bins, at least 30 pairs, two adjacent bins at ≥95% of label variance, then twice the range rounded to 250 m and clipped to 500–5,000 m (2,000 m configured fallback range). Hold out at least five or ceil(20% of blocks) where feasible, extend to both classes and try a half-block purge; keep unpurged training if the purge would remove a class. Inner CV manually permutes blocks with seeds 42–44, divides each repeat into up to five parts, purges distances ≤ half a block, and skips one-class folds. Metrics use raw rank, threshold 0.5 for threshold metrics, and top 5/10/20% capture/precision. Permutation importance uses holdout ROC-AUC, eight repetitions, seed 42, one job, no new fits.
7. **Calibration.** No Platt fit. Balanced class weighting and sample construction change score interpretation.
8. **TEST and 2026.** Holdout is spatial within the selected historical comparison. The map writes raw scores in 1,024-row raster strips, then converts them to empirical 0–100 midranks by 10,000-bin histogram. A separate 512-row export computes across-tree standard deviation ×100. No historical RF produces the 2029 forecast.
9. **Outputs.** Production `random_forest.joblib` stores the RF object directly. `model_artifact_metadata.json` gives feature order, parameters and sample hash. `model_metrics.json`, comparison/importance files, ranked raster, tree-spread raster and zone exports support historical review.
10. **Strengths and risks.** **INFERRED:** checking against an outer set helps assess spatial transfer, but the outer purge can fall back and the model learns the screening proxy. Saved production uses validation pixels and should not inherit the holdout estimator’s scores as an independent result. (H `build_driver_stack()` 158–221, `_derive_block_size()` through `_scores()` 231–363, `train_spatial_model()` 411–646, `predict_probability_raster()` / `predict_uncertainty_raster()` 693–752, `run_susceptibility_model()` 804–969. C 34–39. [Screening rules, `run_screening()` 439–475](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/screening.py), [historical entry, `run_model_stage()` 9–17](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/core/model.py).)

### Historical comparators, ablations and sensitivity forests

1. **What and why.** Compare alternate algorithms, assess dependence on input groups and vary holdout block size.
2. **Data and labels.** Same S label and sampling contract. Comparators use the spatial CV subsets. Sensitivity uses the sampled S table and creates new size-specific outer holdouts.
3. **Features.** `distance_to_road_only` and `forest_edge_only` use their one historical column. `logistic_all_features`, `random_score_control`, HGB and sensitivity use all historical columns. `rf_without_buffer_edge` and `rf_without_roads` remove their corresponding distances, `rf_without_spectral` removes `ndvi_baseline`/`ndbi_baseline`, `rf_without_terrain` removes `slope_deg` and any `elevation_m`, and `rf_without_historical_clearing` removes columns containing `historical`. Each `rf_without_<feature>` removes just that column. Definitions with no features or no actual removal are skipped.
4. **Hyperparameters.** Plain `LogisticRegression(class_weight="balanced",max_iter=500)`, no scaler. `DummyClassifier(strategy="uniform",random_state=42)`, inherited constant=None. HGB uses 100 rounds, rate 0.08, 15 leaves, L2=1 and seed `42 + fold_index`. Ablations use 100 trees, balanced, seed 42, one job, base RF defaults. Sensitivity inherits search winner or 100/depth 10/leaf 2 fallback, with balanced weights, seed `42 + size_index` and one job.
5. **Fit.** One estimator per eligible comparator/fold. Sensitivity fits once per feasible size.
6. **Validation.** Comparator scores average usable buffered validation folds. For sensitivity at 1/2/5 km, hold about 20% of blocks, extend to both classes and purge half a block. Bootstrap held blocks 300 times with seed `42 + 2000 + size_index`, omit one-class draws and take 2.5th/97.5th percentiles of ROC-AUC.
7. **Calibration.** No Platt. Code applies a sigmoid again to HGB’s already probabilistic output. The uniform dummy’s positive `predict_proba` is constant 0.5 for binary classes in the installed library.
8. **TEST and 2026.** These comparator estimators score CV only. Sensitivity scores its alternate spatial holdouts. None of these supply the map.
9. **Outputs.** Stored fold/summary metrics, variable exclusions, comparator CSV and spatial sensitivity intervals. Estimators are discarded after reporting.
10. **Strengths and risks.** **INFERRED:** duplicate exclusion sets repeat work. The extra HGB sigmoid preserves ordering but changes probability interpretation. The historical dummy name suggests random scores, whereas the actual ranking scores tie. (H `_block_sensitivity()` 367–408, `train_spatial_model()` 510–619, `run_susceptibility_model()` 949–968.)

### Historical vegetation-loss and built-up domain models

1. **What and why.** Separate 100-tree forests for different historical screening domains.
2. **Data and labels.** Loss domain: valid baseline NDVI ≥0.4, loss-mask positives, stable negatives with dNDVI >−0.05 if available. Built domain: valid pixels outside pre-existing built pixels (past NDBI >0 and past NDVI <0.2), new-built mask as positives, remaining domain pixels as negatives. Use historical thinning and cap with 2 km blocks.
3. **Features.** All available historical driver columns.
4. **Hyperparameters.** 100 trees, balanced weights, seed 42, one job, inherited RF defaults.
5. **Fit.** One fit per usable domain. Sampled totals 3,948 and 3,971 in the saved synthetic 20 m run. Holdout sizes 768 and 777, so fitted sizes were **INFERRED** 3,180 and 3,194 for those successful splits.
6. **Validation.** Seed `42+100` permutes blocks for a roughly 20% holdout. There is no half-block purge here. If training loses a class, train all and drop holdout. Report metrics only for a two-class holdout.
7. **Calibration.** No calibration. Predict scores become empirical within-domain ranks.
8. **TEST and 2026.** Same-period spatial holdouts where available, plus historical domain rasters. Separate from forecast TEST/2026.
9. **Outputs.** `vegetation_loss_model.joblib`, `built_up_model.joblib`, corresponding susceptibility rasters and `separate_domain_models` summaries when available.
10. **Strengths and risks.** **INFERRED:** target-specific masks limit obvious domain mismatch but prevent direct comparison of percentile levels across domains. Unpurged neighboring blocks can inflate apparent independence. (H `train_domain_model()`, 649–689, `run_susceptibility_model()`, 827–851.)

### Historical temporal RFs

1. **What and why.** Compare `with_toa_fallback` and `sr_only` under held-out annual transitions.
2. **Data and labels.** For horizon h in {1,2,3}, starts run 2017 through 2020−h in TRAIN. Validation is always 2020→2022, TEST always 2023→2026. Positive: valid baseline NDVI ≥0.4 plus dNDVI ≤−0.15 or (dNDBI ≥0.10 and dNDVI ≤−0.10). Stable negative: valid baseline NDVI ≥0.4, no positive and dNDVI >−0.05. Sample each class independently, up to 1,200 per pair, without replacement or a spatial spacing rule, seed `42+start`. SR-only filters prior and both endpoint reflectance to SR. Synthetic 20 m: 2,493 TRAIN rows with TOA allowed, zero eligible TRAIN rows for SR-only.
3. **Features.** `slope_deg`, `ndvi_prior_mean`, `ndbi_prior_mean`, `elevation_m` and `distance_to_buffer_edge_m`. Spectral means read up to five earlier seasons. Elevation is the static band in the baseline annual file. Current roads, built/edge distances and 2022-fixed clearing proximity are excluded.
4. **Hyperparameters.** Candidates (trees/depth/min leaf) 100/6/2, 100/8/2, 200/10/3, with balanced weights, seed 42 and `n_jobs=-1`. Fallback 100/8/2.
5. **Fit.** If TRAIN/TEST contain both classes, fit all three candidates when validation has both classes; else fit fallback once. Winner already fitted on TRAIN and reused directly.
6. **Validation.** Max validation ROC-AUC wins. TEST outputs ROC-AUC, threshold-0.5 accuracy, precision, recall, F1 and confusion matrix. Fewer than three eligible TRAIN pairs is flagged exploratory.
7. **Calibration.** Raw RF score, no probability correction.
8. **TEST and 2026.** TEST scores balanced-target samples from 2023→2026. It creates no forecast raster.
9. **Outputs.** `temporal_evaluation.json`, feature-importance JSON/CSV and historical report metadata; fitted estimators discarded.
10. **Strengths and risks.** **INFERRED:** time separation improves the test of temporal transfer, but adjacent TRAIN pairs can share annual imagery and there is no coordinate disjointness rule. Missing TEST classes gate the fit before validation selection. Pairs of different validation/TEST horizons can make select-and-test comparisons less direct. (T `temporal_split()`, 44–58, `_prior_mean_indices()` / `_metrics()` / `_pair_samples()`, 61–157, `evaluate_temporal_series()`, 161–254. H `run_susceptibility_model()`, 875–934.)

## Part 3 · How the models relate

```mermaid
flowchart LR
  A[Annual forecast data and TRAIN labels] --> S[Residual pilot and shared block choice]
  S --> G[Separate MAIN and THREE RF searches]
  G --> O[Winning or regenerated fold scores]
  O --> P[Three-year Platt fits]
  G --> M[Clean MAIN and THREE final RFs]
  A --> B[Benchmarks and optional RF plus HGB]
  M --> T[Clean TEST evaluation]
  P --> T
  B --> T
  M --> E[Default forecast RF plus calibration]
  P --> E
  G --> R[Optional RF and calibration refit through 2026]
  T --> R
  E --> Z[2026 standing forest scored for 2029]
  R --> Z
  Z --> J[Joblib, rasters and patrol zones]
  H[Historical screening labels] --> V[Historical spatial CV, search and temporal checks]
  H --> K[Historical production RF and two domain RFs]
  K --> L[Historical joblibs and rank rasters]
```

The TEST-to-refit arrow denotes execution order. Refitting receives the already selected configuration and later labeled cohorts. (P `run_forecast()`, 373–484, 510–611. H `train_spatial_model()`, 411–646, `run_susceptibility_model()`, 804–969.)

| Flags | Estimator and probability transform for 2026→2029 | Relevant evaluation outputs |
|---|---|---|
| Default | Clean MAIN and its Platt | Clean MAIN, THREE and enabled benchmarks |
| `--ensemble` | Clean MAIN and its Platt | Adds calibrated RF+HGB comparator |
| `--fast` | Clean MAIN capped at 100 trees and fresh Platt | Clean MAIN and THREE, benchmarks and sensitivity skipped |
| `--fast --ensemble` | Capped clean MAIN and its Platt | Adds ensemble with one HGB fitted on full TRAIN for blending |
| `--refit-final` | Refit RF through 2026 and its own Platt | Clean model TEST report precedes refit |
| `--refit-final --ensemble` | Refit RF and its Platt | Clean blend appears in TEST, alongside clean MAIN/THREE |
| `--refit-final --fast` | Refit RF capped at 100 trees and its own Platt | Reduced clean evaluation before refit |
| All three flags | Capped refit RF and its own Platt | Reduced clean evaluation plus blend |

(P `run_forecast()`, 324–345, 382–404, 468–484, 556–589.)

| Model family | Complexity and relative fitting cost (**INFERRED**) | Interpretability (**INFERRED**) | Role in 2029 map |
|---|---|---|---|
| Pilot and logistic comparators | Linear, cheap | Coefficients, one-feature baselines most direct | Pilot determines spatial CV setup |
| Platt, year-Platt, isotonic | One/two predictors or monotone step function, cheap after OOF | Explicit transform and prior shift | Deployed MAIN/refit Platt only |
| RF candidates, sensitivity and experiment clones | Many trees per fold, aggregate selection cost high | Feature importance and score comparisons | Selection winner and calibration folds affect map |
| MAIN, THREE and refit | Hundreds of trees per final fit | Impurity importance, tree spread | MAIN or refit supplies map, THREE is comparison |
| Feature ablations | Many RFs with slightly fewer columns | Removal effects conditional on setup | Comparison only |
| HGB and RF+HGB | Sequential boosting plus optional double component CV | Benchmark score or fixed average, limited global explanation | Comparison only |
| Historical RFs, search, diagnostics and domains | Hundreds of trees per variant, many CV fits | Importance, percentiles and targeted comparisons | Historical workflow only |
| Historical HGB, logistic, uniform control | Boosting, simple linear scores or fixed uniform distribution | Varies from low to direct | Historical comparisons only |
| Per-pixel spectral regression | Closed-form slopes and moments | Slope in index units/year | Supplies predictors, no standalone forecast |

## Part 4 · Total fit and tree counts

**Counting rule.** One fit is one classifier `.fit()` call. Each RF tree counts once, and each binary HGB boosting round contributes one tree. Scaler fits are noted separately. Pure prediction, calibrator application and bootstrap draws add no classifier fits. Reported successful counts exclude failed partial attempts. (F 198–241, 267–376, 379–423; P 380–484, 556–589.)

Let `P₀` be 0/1 pilot fit, `r` indicate dated roads, and `S₀` be the sensitivity fold count at 1/2/5 km excluding reuses. For a normal successful forecast run, fits are `P₀ + 4(F_M+F_Y) + 2 Platt + 2 finals + (8+2r) benchmarks + S₀`. The benchmark term is one HGB, (2+r) scaled logistic models and (5+r) ablations. RF trees are `1400(F_M+F_Y) + (6+r+S₀)T_M + T_Y`, plus actual HGB iterations. Main/THREE/reused OOF calibration adds zero RF fits. Capping selection or selecting a fraction can require `F_M` and/or `F_Y` new folds at final tree count. Arbitrary live/precomputed fit and tree totals are **UNKNOWN** until usable folds, road availability and winners are known. (F `select_forest()`, 282–307, `fit_benchmarks()`, 407–423. P `run_forecast()`, 380–484.)

| Step | Normal 600-sample synthetic, fits / trees | Same run with `--fast` only, fits / trees |
|---|---:|---:|
| Pilot | 1 / 0 | 1 / 0 |
| MAIN + THREE selection | 48 / 6×2×(200+300+400+500) = 16,800 | 48 / 6×2×4×75 = 3,600 |
| RF folds for Platt | 0 / 0 | 12 / 1,200 |
| Clean Platt | 2 / 0 | 2 / 0 |
| Clean finals | 2 / 1,000 | 2 / 200 |
| Benchmarks | 10 / 3,000 RF + 100 HGB | 0 / 0 |
| Sensitivity | 5 / 2,500 | 0 / 0 |
| **Total** | **68 / 23,400** | **65 / 5,000** |

Normal has four scaler fits, fast one. The normal total is **INFERRED** from the saved 600-sample report and code. The base 5,000 default-cap synthetic inputs yield **5,260** M rows and **1,788** Y rows by read-only reconstruction. The same six/six selection folds, C4 wins and five sensitivity folds were reproduced, so the 5,000-cap synthetic default is also **68 / 23,400**. Installed HGB auto-stop is inactive at both synthetic training sizes, hence 100 rounds. The CLI requires mode and output, so the defaults alone define no universal total. (P `main()`, 617–650. Saved run links below.)

| 600-sample switch combination | Increment and arithmetic | Total classifier fits / trees |
|---|---|---:|
| `--ensemble` only | +6 RF×500, +6 HGB×100, +1 Platt; reuse benchmark HGB | **81 / 27,000** |
| `--refit-final` only | +6 R fold RFs and one R final RF, each 500, +1 Platt | **76 / 26,900** |
| `--ensemble --refit-final` | Both increments | **89 / 30,500** |
| `--fast --ensemble` | Fast +6 RF×100, +6 HGB×100, +1 full HGB×100, +1 Platt | **79 / 6,300** |
| `--fast --refit-final` | Fast +7 RF×100 and +1 Platt | **73 / 5,700** |
| All three | Both fast increments | **87 / 7,000** |

Flag totals are **INFERRED** using the saved 600 training data, inspected branch code, six R folds reconstructed from existing annual inputs and the installed HGB early-stop rule. General increments are ensemble `2F_M + 1 + I(HGB absent)` fits and refit `F_R + 2` fits. The clean benchmark configuration affects ensemble cost. (F `AveragedClassifier.fit()`, 390–394, `calibrate()`, 323–337. P `run_forecast()`, 468–477, 556–589.)

**Other forecast options.** With halving, each design uses `(grid_size+2) × usable_folds` fits and tree count per fold of the sum of all ceil(quarter budgets) plus both survivor full budgets. Thus four candidates use six fits per fold and the 12-candidate grid uses 14. Scoring studies add one viable RF per variant fold, with the calibration study adding three zero-tree fits per calibration fold. Tuned HGB adds `F_M × (1 + sum(candidate checkpoints))` fit calls. Its newly grown trees are the baseline fold HGB trees plus `F_M × sum(candidate last reached rounds)`, because checkpoints grow the same model. The final benchmark and ensemble tree costs then use the selected rounds. Actual experiment counts depend on flags/data. (F `select_forest()` 267–307; X `tune_hgb()` 91–126, `calibration_cv()` 129–169, `score_variant()` 172–178.)

**Separate historical example.** Code default requests 5,000 samples and two-year rolling TRAIN transitions. In the synthetic 20 m artifact, nine spatial folds, 18 comparator definitions (13 RF, 3 logistic, 1 HGB, 1 dummy), five search folds, three sensitivity fits, two usable domains and one eligible temporal arm give **INFERRED 202 classifier fits**. Arithmetic: 1 initial + 9×19 fold fits + 20 search candidates + 1 search refit + 3 sensitivity + 1 production + 2 domains + 3 temporal candidates. Trees: 100 initial + 12,600 fold RF + 2,500 search RF (seed-42 draws of 150+150+100+100 over five folds) + 150 search refit + 450 sensitivity + 150 production + 200 domains + 400 temporal + 900 HGB = **17,450**. The seed-42 draws are reproduced with the installed `ParameterSampler`. Domain/pair feasibility and search outcome make other historical totals **UNKNOWN** from defaults. (C 34–39. H `train_spatial_model()` 490–646, `run_susceptibility_model()` 804–878. T `evaluate_temporal_series()` 161–254.)

**Existing timings.** The [73.25 s forecast run](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/.cache/improve-final-stable/stage_timings.json) spent 28.980 s on selection, 22.244 s on benchmarks, 7.834 s on block sensitivity, 5.123 s on primary fits, 0.004 s on calibration with OOF reuse, 5.209 s on TEST scoring and 1.879 s on TEST intervals. The [historical 20 m synthetic timing](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/.cache/perf-final-20-20261202/stage_timings.json) records 11.600 s ablations/comparators, 0.507 s HGB, 1.981 s remaining spatial CV, 2.331 s search, 1.672 s sensitivity, 0.550 s importance and 5.555 s temporal evaluation. Times are local artifact measurements.

## Part 5 · Results by model

**Synthetic results verify execution on simulated inputs. Real-world forecast accuracy is UNKNOWN.** Forecast tables are transcribed from saved evaluation JSON, rounded to four decimals. P/C/L means precision, capture and lift. The normal run has 17,574 / 17,375 / 17,187 observed pixel-periods with 557 / 544 / 507 positives, respectively. Pooled support is 52,136 with 1,608 positives. Comparators use the same reference labels. The RF and ensemble scores are calibrated; other comparator scores are raw. (P `_evaluate()`, 162–217. F `model_metrics()`, 54–109.)

### Normal forecast, 600 samples per cohort cap

Source [saved default forecast evaluation](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/.cache/improve-final-stable/model/forecast_evaluation.json).

| Cohort | Model | PR-AUC | ROC-AUC | Brier | Top 5% P/C/L | Top 10% P/C/L | Top 20% P/C/L |
|---|---|---:|---:|---:|---|---|---|
| 2021->2024 | `multi_horizon_rf` | 0.0916 | 0.7564 | 0.0298 | 0.1047 / 0.1652 / 3.3023 | 0.1172 / 0.3698 / 3.6971 | 0.0933 / 0.5889 / 2.9442 |
| 2021->2024 | `three_year_only_rf` | 0.0908 | 0.7544 | 0.0298 | 0.1092 / 0.1724 / 3.4459 | 0.1086 / 0.3429 / 3.4279 | 0.0925 / 0.5835 / 2.9172 |
| 2021->2024 | `hist_gradient_boosting` | 0.0894 | 0.7436 | 0.1559 | 0.1001 / 0.1580 / 3.1587 | 0.1109 / 0.3501 / 3.4997 | 0.0905 / 0.5709 / 2.8544 |
| 2021->2024 | `logistic_regression` | 0.0934 | 0.7545 | 0.2362 | 0.1308 / 0.2065 / 4.1279 | 0.1126 / 0.3555 / 3.5535 | 0.0913 / 0.5763 / 2.8813 |
| 2021->2024 | `d_road_only` | 0.0728 | 0.7252 | 0.2206 | 0.0922 / 0.1454 / 2.9074 | 0.0825 / 0.2603 / 2.6023 | 0.0839 / 0.5296 / 2.6480 |
| 2021->2024 | `d_edge_only` | 0.0525 | 0.6703 | 0.3027 | 0.0546 / 0.0862 / 1.7229 | 0.0580 / 0.1831 / 1.8306 | 0.0626 / 0.3950 / 1.9748 |
| 2021->2024 | `without_d_road` | 0.0791 | 0.7265 | 0.2293 | 0.0990 / 0.1562 / 3.1228 | 0.1024 / 0.3232 / 3.2305 | 0.0842 / 0.5314 / 2.6569 |
| 2021->2024 | `without_d_edge` | 0.0925 | 0.7548 | 0.1886 | 0.1126 / 0.1777 / 3.5535 | 0.1166 / 0.3680 / 3.6792 | 0.0936 / 0.5907 / 2.9532 |
| 2021->2024 | `without_d_built` | 0.0928 | 0.7564 | 0.1822 | 0.1115 / 0.1759 / 3.5177 | 0.1183 / 0.3734 / 3.7330 | 0.0930 / 0.5871 / 2.9352 |
| 2021->2024 | `without_d_boundary` | 0.0924 | 0.7562 | 0.1876 | 0.1092 / 0.1724 / 3.4459 | 0.1166 / 0.3680 / 3.6792 | 0.0922 / 0.5817 / 2.9083 |
| 2021->2024 | `without_slope` | 0.0775 | 0.7334 | 0.1992 | 0.0933 / 0.1472 / 2.9433 | 0.0836 / 0.2639 / 2.6382 | 0.0834 / 0.5260 / 2.6300 |
| 2021->2024 | `without_hist_loss_rate` | 0.0920 | 0.7563 | 0.1866 | 0.1069 / 0.1688 / 3.3741 | 0.1183 / 0.3734 / 3.7330 | 0.0925 / 0.5835 / 2.9172 |
| 2022->2025 | `multi_horizon_rf` | 0.0969 | 0.7536 | 0.0294 | 0.1162 / 0.1857 / 3.7122 | 0.1174 / 0.3750 / 3.7489 | 0.0941 / 0.6011 / 3.0055 |
| 2022->2025 | `three_year_only_rf` | 0.0881 | 0.7469 | 0.0295 | 0.1082 / 0.1728 / 3.4549 | 0.1053 / 0.3364 / 3.3630 | 0.0912 / 0.5827 / 2.9136 |
| 2022->2025 | `hist_gradient_boosting` | 0.0938 | 0.7365 | 0.1748 | 0.1231 / 0.1967 / 3.9327 | 0.1110 / 0.3548 / 3.5468 | 0.0889 / 0.5680 / 2.8401 |
| 2022->2025 | `logistic_regression` | 0.0879 | 0.7417 | 0.2352 | 0.1220 / 0.1949 / 3.8959 | 0.1110 / 0.3548 / 3.5468 | 0.0906 / 0.5790 / 2.8952 |
| 2022->2025 | `d_road_only` | 0.0699 | 0.7115 | 0.2195 | 0.0909 / 0.1452 / 2.9036 | 0.0800 / 0.2555 / 2.5544 | 0.0820 / 0.5239 / 2.6195 |
| 2022->2025 | `d_edge_only` | 0.0532 | 0.6741 | 0.3085 | 0.0575 / 0.0919 / 1.8377 | 0.0593 / 0.1893 / 1.8928 | 0.0604 / 0.3860 / 1.9301 |
| 2022->2025 | `without_d_road` | 0.0819 | 0.7331 | 0.2373 | 0.1001 / 0.1599 / 3.1976 | 0.1110 / 0.3548 / 3.5468 | 0.0846 / 0.5404 / 2.7022 |
| 2022->2025 | `without_d_edge` | 0.0984 | 0.7514 | 0.1891 | 0.1185 / 0.1893 / 3.7857 | 0.1168 / 0.3732 / 3.7305 | 0.0924 / 0.5901 / 2.9504 |
| 2022->2025 | `without_d_built` | 0.0961 | 0.7532 | 0.1827 | 0.1197 / 0.1912 / 3.8224 | 0.1191 / 0.3805 / 3.8041 | 0.0950 / 0.6066 / 3.0331 |
| 2022->2025 | `without_d_boundary` | 0.0970 | 0.7543 | 0.1880 | 0.1197 / 0.1912 / 3.8224 | 0.1162 / 0.3713 / 3.7122 | 0.0938 / 0.5993 / 2.9963 |
| 2022->2025 | `without_slope` | 0.0768 | 0.7319 | 0.2011 | 0.0990 / 0.1581 / 3.1609 | 0.0880 / 0.2812 / 2.8117 | 0.0869 / 0.5551 / 2.7757 |
| 2022->2025 | `without_hist_loss_rate` | 0.0977 | 0.7525 | 0.1873 | 0.1151 / 0.1838 / 3.6754 | 0.1168 / 0.3732 / 3.7305 | 0.0944 / 0.6029 / 3.0147 |
| 2023->2026 | `multi_horizon_rf` | 0.0871 | 0.7527 | 0.0280 | 0.1035 / 0.1755 / 3.5082 | 0.1152 / 0.3905 / 3.9046 | 0.0884 / 0.5996 / 2.9975 |
| 2023->2026 | `three_year_only_rf` | 0.0796 | 0.7450 | 0.0281 | 0.1081 / 0.1834 / 3.6659 | 0.0989 / 0.3353 / 3.3525 | 0.0829 / 0.5621 / 2.8102 |
| 2023->2026 | `hist_gradient_boosting` | 0.0829 | 0.7420 | 0.1929 | 0.1012 / 0.1716 / 3.4294 | 0.1018 / 0.3452 / 3.4511 | 0.0826 / 0.5602 / 2.8003 |
| 2023->2026 | `logistic_regression` | 0.0817 | 0.7389 | 0.2343 | 0.1151 / 0.1953 / 3.9024 | 0.1047 / 0.3550 / 3.5497 | 0.0812 / 0.5503 / 2.7510 |
| 2023->2026 | `d_road_only` | 0.0630 | 0.7111 | 0.2182 | 0.0779 / 0.1321 / 2.6410 | 0.0710 / 0.2406 / 2.4059 | 0.0785 / 0.5325 / 2.6623 |
| 2023->2026 | `d_edge_only` | 0.0512 | 0.6797 | 0.3142 | 0.0558 / 0.0947 / 1.8921 | 0.0582 / 0.1972 / 1.9720 | 0.0579 / 0.3925 / 1.9622 |
| 2023->2026 | `without_d_road` | 0.0778 | 0.7303 | 0.2489 | 0.0988 / 0.1677 / 3.3505 | 0.1047 / 0.3550 / 3.5497 | 0.0803 / 0.5444 / 2.7214 |
| 2023->2026 | `without_d_edge` | 0.0882 | 0.7515 | 0.1900 | 0.1035 / 0.1755 / 3.5082 | 0.1163 / 0.3945 / 3.9441 | 0.0881 / 0.5976 / 2.9876 |
| 2023->2026 | `without_d_built` | 0.0876 | 0.7519 | 0.1884 | 0.1081 / 0.1834 / 3.6659 | 0.1163 / 0.3945 / 3.9441 | 0.0884 / 0.5996 / 2.9975 |
| 2023->2026 | `without_d_boundary` | 0.0882 | 0.7543 | 0.1929 | 0.1116 / 0.1893 / 3.7841 | 0.1134 / 0.3846 / 3.8455 | 0.0890 / 0.6036 / 3.0172 |
| 2023->2026 | `without_slope` | 0.0730 | 0.7377 | 0.2091 | 0.0895 / 0.1519 / 3.0352 | 0.0861 / 0.2919 / 2.9186 | 0.0855 / 0.5799 / 2.8989 |
| 2023->2026 | `without_hist_loss_rate` | 0.0868 | 0.7513 | 0.1910 | 0.1000 / 0.1696 / 3.3899 | 0.1140 / 0.3866 / 3.8652 | 0.0876 / 0.5937 / 2.9679 |
| Pooled | `multi_horizon_rf` | 0.0911 | 0.7542 | 0.0291 | 0.1074 / 0.1741 / 3.4823 | 0.1170 / 0.3794 / 3.7932 | 0.0917 / 0.5945 / 2.9724 |
| Pooled | `three_year_only_rf` | 0.0852 | 0.7489 | 0.0291 | 0.1086 / 0.1760 / 3.5196 | 0.1047 / 0.3396 / 3.3953 | 0.0893 / 0.5790 / 2.8947 |
| Pooled | `hist_gradient_boosting` | 0.0874 | 0.7393 | 0.1744 | 0.1097 / 0.1779 / 3.5569 | 0.1053 / 0.3414 / 3.4139 | 0.0875 / 0.5672 / 2.8356 |
| Pooled | `logistic_regression` | 0.0872 | 0.7453 | 0.2352 | 0.1224 / 0.1984 / 3.9674 | 0.1095 / 0.3551 / 3.5507 | 0.0878 / 0.5697 / 2.8480 |
| Pooled | `d_road_only` | 0.0685 | 0.7161 | 0.2194 | 0.0855 / 0.1387 / 2.7734 | 0.0804 / 0.2606 / 2.6055 | 0.0808 / 0.5243 / 2.6211 |
| Pooled | `d_edge_only` | 0.0521 | 0.6733 | 0.3084 | 0.0537 / 0.0871 / 1.7412 | 0.0598 / 0.1940 / 1.9401 | 0.0604 / 0.3918 / 1.9588 |
| Pooled | `without_d_road` | 0.0791 | 0.7293 | 0.2384 | 0.1005 / 0.1629 / 3.2585 | 0.1066 / 0.3458 / 3.4574 | 0.0825 / 0.5348 / 2.6739 |
| Pooled | `without_d_edge` | 0.0923 | 0.7525 | 0.1892 | 0.1132 / 0.1835 / 3.6689 | 0.1170 / 0.3794 / 3.7932 | 0.0912 / 0.5914 / 2.9569 |
| Pooled | `without_d_built` | 0.0916 | 0.7537 | 0.1844 | 0.1132 / 0.1835 / 3.6689 | 0.1180 / 0.3825 / 3.8243 | 0.0926 / 0.6007 / 3.0035 |
| Pooled | `without_d_boundary` | 0.0920 | 0.7548 | 0.1895 | 0.1143 / 0.1853 / 3.7062 | 0.1153 / 0.3738 / 3.7373 | 0.0916 / 0.5939 / 2.9693 |
| Pooled | `without_slope` | 0.0750 | 0.7344 | 0.2031 | 0.0921 / 0.1493 / 2.9848 | 0.0863 / 0.2799 / 2.7983 | 0.0856 / 0.5553 / 2.7765 |
| Pooled | `without_hist_loss_rate` | 0.0917 | 0.7534 | 0.1883 | 0.1078 / 0.1748 / 3.4948 | 0.1168 / 0.3787 / 3.7870 | 0.0914 / 0.5927 / 2.9631 |

### Optional fitted configurations

The first four rows use the [fast, untuned-HGB ensemble run](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/.cache/forecast-experiments/ensemble/model/forecast_evaluation.json). The next four use the [fast, tuned-HGB ensemble run](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/.cache/improve-experiments/hgb_final/model/forecast_evaluation.json). The last four use the [combined study with standalone tuned HGB](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/.cache/improve-experiments/combined/model/forecast_evaluation.json), which also used 2:1 sampling and cross-cohort deduplication. These configurations share TEST definitions but differ in training settings. The tuned HGB configuration was 20 rounds, learning rate 0.1, seven leaves and L2=2 in both tuned artifacts.

| Cohort | Model | PR-AUC | ROC-AUC | Brier | Top 5% P/C/L | Top 10% P/C/L | Top 20% P/C/L |
|---|---|---:|---:|---:|---|---|---|
| 2021->2024 | `rf_hgb_ensemble` | 0.0912 | 0.7518 | 0.0297 | 0.1104 / 0.1741 / 3.4818 | 0.1143 / 0.3609 / 3.6074 | 0.0933 / 0.5889 / 2.9442 |
| 2022->2025 | `rf_hgb_ensemble` | 0.0971 | 0.7471 | 0.0293 | 0.1231 / 0.1967 / 3.9327 | 0.1168 / 0.3732 / 3.7305 | 0.0927 / 0.5919 / 2.9596 |
| 2023->2026 | `rf_hgb_ensemble` | 0.0858 | 0.7497 | 0.0279 | 0.1163 / 0.1972 / 3.9418 | 0.1094 / 0.3708 / 3.7074 | 0.0870 / 0.5897 / 2.9482 |
| Pooled | `rf_hgb_ensemble` | 0.0905 | 0.7490 | 0.0289 | 0.1155 / 0.1872 / 3.7435 | 0.1126 / 0.3650 / 3.6502 | 0.0911 / 0.5908 / 2.9538 |
| 2021->2024 | `rf_hgb_ensemble` | 0.0943 | 0.7632 | 0.0295 | 0.1172 / 0.1849 / 3.6971 | 0.1166 / 0.3680 / 3.6792 | 0.0933 / 0.5889 / 2.9442 |
| 2022->2025 | `rf_hgb_ensemble` | 0.0978 | 0.7585 | 0.0292 | 0.1208 / 0.1930 / 3.8592 | 0.1174 / 0.3750 / 3.7489 | 0.0938 / 0.5993 / 2.9963 |
| 2023->2026 | `rf_hgb_ensemble` | 0.0894 | 0.7570 | 0.0277 | 0.1070 / 0.1815 / 3.6264 | 0.1140 / 0.3866 / 3.8652 | 0.0884 / 0.5996 / 2.9975 |
| Pooled | `rf_hgb_ensemble` | 0.0931 | 0.7597 | 0.0288 | 0.1151 / 0.1866 / 3.7311 | 0.1176 / 0.3812 / 3.8119 | 0.0922 / 0.5976 / 2.9880 |
| 2021->2024 | `hist_gradient_boosting` | 0.0909 | 0.7641 | 0.1120 | 0.1058 / 0.1670 / 3.3382 | 0.1177 / 0.3716 / 3.7151 | 0.0919 / 0.5799 / 2.8993 |
| 2022->2025 | `hist_gradient_boosting` | 0.0896 | 0.7571 | 0.1114 | 0.1105 / 0.1765 / 3.5284 | 0.1168 / 0.3732 / 3.7305 | 0.0918 / 0.5864 / 2.9320 |
| 2023->2026 | `hist_gradient_boosting` | 0.0854 | 0.7565 | 0.1107 | 0.1058 / 0.1795 / 3.5870 | 0.1140 / 0.3866 / 3.8652 | 0.0867 / 0.5878 / 2.9383 |
| Pooled | `hist_gradient_boosting` | 0.0886 | 0.7594 | 0.1114 | 0.1089 / 0.1766 / 3.5321 | 0.1162 / 0.3769 / 3.7684 | 0.0913 / 0.5920 / 2.9600 |

### Historical holdouts and absent metrics

Historical spatial rows use the selected 2023→2026 comparison with geographically held pixels. Historical temporal rows use the reserved 2023→2026 annual pair. These are distinct from forecast TEST populations. The single spatial holdout has no separate pooled row. Its lift is the saved historical gain divided by the nominal fraction. **—** means no such metric was recorded. Historical HGB, logistic, dummy, ablations and search candidates have spatial CV only. The pilot, refit, study-only clones and calibration-only objects have no separate TEST model rows. (H `_scores()`, 333–363, `train_spatial_model()`, 540–645. T `_metrics()`, 99–108. P `run_forecast()`, 556–577.)

| Artifact / holdout model | PR-AUC | ROC-AUC | Brier | Top 5% P/C/L | Top 10% P/C/L | Top 20% P/C/L |
|---|---:|---:|---:|---|---|---|
| 20 m synthetic spatial holdout RF | 0.9996 | 0.9999 | — | 1.0000 / 0.2541 / 5.0820 | 1.0000 / 0.5000 / 5.0000 | 0.9918 / 0.9918 / 4.9590 |
| 20 m synthetic vegetation loss | 1.0000 | 1.0000 | — | 1.0000 / 0.2407 / 4.8148 | 1.0000 / 0.4753 / 4.7531 | 1.0000 / 0.9506 / 4.7531 |
| 20 m synthetic built-up | 1.0000 | 1.0000 | — | 1.0000 / 0.2437 / 4.8750 | 1.0000 / 0.4875 / 4.8750 | 1.0000 / 0.9750 / 4.8750 |
| 20 m synthetic temporal SR+TOA | — | 0.9621 | — | — | — | — |
| 20 m synthetic temporal SR-only | — | — | — | — | — | — |
| Saved live 20 m spatial holdout RF | 0.7160 | 0.7486 | — | 0.8226 / 0.0864 / 1.7288 | 0.8548 / 0.1797 / 1.7966 | 0.7733 / 0.3237 / 1.6186 |
| Saved live 20 m vegetation loss | 0.7327 | 0.7531 | — | 0.8548 / 0.0865 / 1.7292 | 0.8455 / 0.1697 / 1.6966 | 0.7878 / 0.3148 / 1.5742 |
| Saved live 20 m built-up | 0.5913 | 0.5910 | — | 0.5556 / 0.0536 / 1.0714 | 0.6168 / 0.1179 / 1.1786 | 0.6103 / 0.2321 / 1.1607 |
| Saved live 20 m temporal SR+TOA | — | 0.4966 | — | — | — | — |
| Saved live 20 m temporal SR-only | — | 0.4893 | — | — | — | — |

Historical artifact sources [synthetic spatial and domain metrics](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/.cache/perf-final-20-20261202/model/model_metrics.json), [synthetic temporal metrics](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/.cache/perf-final-20-20261202/model/temporal_evaluation.json), [live spatial and domain metrics](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/.cache/live-final-20m/model/model_metrics.json), [live temporal metrics](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/.cache/live-final-20m/model/temporal_evaluation.json). The saved live temporal result is historical proxy evaluation, with two eligible TRAIN pairs per arm. No live 2029-forecast accuracy is established by these files.

## Part 6 · Model risks and gaps

- **Selection, calibration and fold reuse.** MAIN/THREE calibration can reuse scores that selected the RF. The calibration study’s meta-folds and HGB checkpoint selection also reuse parts of the same TRAIN evidence. **INFERRED:** a fully nested training/calibration check would better quantify selection optimism. (F `select_forest()` / `calibrate()`, 282–337. X `tune_hgb()` / `calibration_cv()`, 91–169.)
- **Shared spatial scale and repeat locations.** MAIN supplies the pilot and both designs share one feasible block size. Standard cohort thinning operates within cohorts. The synthetic M sample has 977 recurring coordinates and 1,841 repeat rows. Fold blocking groups repeated locations together, while pooled TEST counts multiple periods from the same block. **INFERRED:** block bootstrap accounts for geographic clustering conditional on frozen scores, but nine 500 m blocks in the saved TEST limit precision. Sensitivity does not independently estimate a THREE-specific range. (F `buffered_folds()` / `shared_block_size()`, 135–195. P `run_forecast()`, 366–379, 510–519. U `pooled_intervals()`, 36–66. Saved default evaluation.)
- **Prevalence and target mismatch.** Balanced or ratio-controlled classes differ from area prevalence. Platt assumes the sampled score–event relationship transfers after prior adjustment. Persistence and threshold options can change training labels while TEST keeps argmax. Raw benchmark Brier is not a calibrated forecast-quality measure. **INFERRED:** compare label rules on consistently adjudicated outcomes and validate calibration on a dated real bundle. (A `labeled_outcomes()` / `thin_sample()`, 266–318. F `calibrate()`, 323–337. P `_evaluate()`, 162–204.)
- **Leakage boundaries.** Clean forecast fitting, model choice and calibration read TRAIN outcomes through 2021. Input integrity validation reads the full bundle. The 2021 image can be a TRAIN endpoint and TEST anchor. After reporting, refit uses the three TEST transitions and others through 2026, so its held-out metrics are unavailable. Historical spatial block derivation and sampling use labels before holding blocks out, and the outer purge can fall back. Historical temporal fitting checks TEST class presence and uses a driver-valid mask from the current comparison. **INFERRED:** this can condition which earlier pixels are eligible and which temporal fits are reported. Current historical OSM vintage is unknown, while the forecast verifies dates declared in snapshot manifests rather than independently proving vintage. (P `run_forecast()`, 352–377, 482–484, 556–577. D `validate_inputs()`, 170–234. A `read_roads()`, 35–50. H `build_driver_stack()` 216–221, `train_spatial_model()` 448–487. T `_pair_samples()` 117–124, `evaluate_temporal_series()` 208–229.)
- **Models that do not reach the map.** The historical starter RF is fitted before the search and is replaced for holdout scoring whenever search succeeds. Historical and forecast comparison estimators are intentionally non-deployed. A tuned HGB final is absent when benchmarks are skipped and no ensemble is requested, even though tuning folds ran. (H `train_spatial_model()`, 490–492, 585–608, 642–646. P `run_forecast()`, 443–477.)
- **Code versus documentation.** The [historical model card](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/MODEL_CARD.md) L19 calls historical spatial CV repeated GroupKFold. H `train_spatial_model()` 523–539 actually permutes whole blocks and uses `np.array_split`. Forecast CV does call scikit-learn GroupKFold (F 135–151). The [README](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/README.md) L109 and the [app transition picker](C:/Users/kalya/Documents/Codex/2026-11-23/files-pasted-by-the-user-build/app.py:506) can suggest the selected horizon applies to validation. T `temporal_split()` 44–58 fixes validation at two years and TEST at three. MODEL_CARD L70’s general list mentions gain/lift and reliability per cohort. L74 gives the narrower actual behavior: forecast reliability and full gain/lift curves are for calibrated estimators, while top 5/10/20% metrics are for all (P `_evaluate()` 184–209, F `model_metrics()` 94–109). H `train_spatial_model()` 618–619 groups the fixed CV RF under `random_forest_all_features`, which is not the tuned holdout estimator. The earlier deep dive predates candidate-fold parallelism, the separate TEST bootstrap and current manifest publication order (P 380–393, 542–544, 685–686).
- **Interpretation.** The deployed 2029 score estimates a tree-to-built label from satellite imagery. Neither classifier agreement nor across-tree variance establishes legal encroachment, causal attribution or future ground truth. **UNKNOWN:** independently validated real 2029 skill and calibrated error on new geography. (P `DISCLAIMER` 89, `_evaluate()` 168–188, `run_forecast()` 510–519, 578–606. UI `_accuracy_tab()` 135–191.)

## Part 7 · One-page summary

The project has **four fitted scikit-learn classifier types**: Random Forest, histogram gradient boosting, logistic regression and a uniform dummy classifier. It also fits an isotonic calibrator when asked. The RF+HGB ensemble is a wrapper around two classifier types already counted. Scaling and spectral slopes are feature transforms.

The **2029 forecast comes from one Random Forest plus one Platt transform**. MAIN learns from one-, two- and three-year transitions ending by 2021. A spatial logistic pilot helps choose the block size, candidate RFs select settings, and three-year out-of-fold scores train calibration. THREE learns only from three-year cohorts so the report can show the effect of training on shorter horizons. The ensemble, ablations, HGB, linear baselines and extra diagnostics provide comparisons. With `--refit-final`, the saved RF instead learns from transitions ending by 2026 and has no independent held-out metrics. (P `run_forecast()` 373–484, 556–611.)

Open **`model/forecast_rf.joblib`** for the deployed estimator, six calibration fields and run metadata. Read **`model/forecast_evaluation.json`** for the clean TEST tables and comparisons. The probability, percentile and tree-variance GeoTIFFs plus patrol zones feed the forecast dashboard. (P `run_forecast()` 510–554, 578–611. UI `_reports()` 40–53 and `render_forecast_tabs()` 230–262.)

Historical screening writes **`random_forest.joblib`** plus the two domain joblibs when available. Those produce retrospective percentile maps. Historical spatial and temporal scores live in **`model_metrics.json`** and **`temporal_evaluation.json`**. The historical models do not shape the 2029 map. (H `run_susceptibility_model()` 804–969. T `evaluate_temporal_series()` 161–254.)

A normal saved 600-sample result has **12 TEST model rows per cohort and 68 training classifier fits**. These are different counts because multiple folds and candidate fits help choose or calibrate final models. The synthetic tests establish software behavior on simulated inputs. Real-world forecast accuracy remains unknown.
