# Bannerghatta Forest Monitor model and geospatial audit

The historical Random Forest scored **0.489 mean ROC-AUC** on spatial cross-validation of downloaded real inputs. Its single geographic holdout scored **0.721**, while five seeds ranged from **0.435 to 0.721**. The temporal evaluations were also near chance.

The real 2026–2029 product is a Random Forest scenario fitted to a 2021–2026 transition. It produced readable forecast artifacts with **zero independent temporal test cohorts**.

Synthetic runs exercised both workflows and achieved stronger results on simulated labels. The audit adds a runner and two tests. Production model and application code were left as found.

## Check results

See [machine-readable evidence](../work/model-audit/audit_results.json) for per-stage timings, per-band counts, fold metrics and artifact checks. Precomputed historical inputs came from work/perf-gee-warm-after/input at 20 m for 2023-12-05 to 2026-12-04. The earlier 0.52 holdout and patch counts were user supplied and refer to a different run. Match hashes, settings, and software versions before comparing those numbers.

| Check | Status | Evidence |
|---|---|---|
| Environment and dependencies | PASS | OS/Python in JSON. [Package pins](../work/model-audit/pip-freeze.txt) and [pip check](../work/model-audit/pip-check.log). No broken requirements. |
| Existing suite | PASS | 144 passed, 1 skipped, zero failures in 234.67 s. |
| Optional PyTorch models | NOT TESTED | Optional CPU training skipped because PyTorch was absent. CNN, U-Net, temporal and fusion training not exercised. |
| Synthetic historical and full forecast | PASS | Historical 72.90 s. The verifier printed a periodic 120-second traceback during Part 2, then completed with exit 0 and a forecast manifest. It produced no separate Part 2 stage timings. |
| Downloaded historical bundle | PASS | 124.35 s, including 45.19 s comparators/ablations, 20.77 s screening, 10.55 s exports and 8.56 s temporal evaluation. Thinning limited positive sampling to 475 of requested 2,500. |
| Live Earth Engine smoke | PASS | Initial attempt required a project ID. After supplying the configured project, the composite, tile export and mosaic finished in 12.74 s. Mosaic 102 × 101, three bands. |
| Live Earth Engine full historical run | PASS | Fresh 20 m run finished in 575.72 s. Tile export took 282.13 s, OSM 97.09 s, annual coverage 47.39 s. Reproduced the downloaded-bundle findings exactly: 178 loss patches/163.68 ha, 133 built-up patches/121.84 ha, 2,975 samples, eight features, holdout ROC-AUC 0.721 and spatial CV mean 0.489. See [live log](../work/model-audit/live.log). |
| Local annual archive screening | PASS | 2021→2026 local screen completed. Independent read found 149,472 positive 10 m pixels and 6,720 polygons. Projected vector area matched 1,494.72 ha. This is a different label workflow from the historical spectral patches. |
| Real paired forecast | PASS | 191.22 s. Zone export took 131.10 s (68.6%). Generated valid artifacts, real provenance and empty temporal test cohorts. |
| Optional tabular forecast studies | PASS | Separate synthetic run, 159.32 s. Exercised the RF/HGB blend, final refit, forward-chaining, HGB tuning, label, feature, calibration, TOA, cohort-spacing and wide-search paths. The blend scored synthetic ROC-AUC 0.7593/AP 0.0932. The audit did not select or promote any variant. |
| Real multi-horizon backtest | NOT TESTED | Ready 2021–2026 archive lacks the five required 2016–2020 forecast rasters. A separate older archive also lacks a discovered 2017 forecast raster. Full Part 2 live acquisition not exercised. |
| Provenance and missing real files | PASS | Real and synthetic artifacts carry distinct provenance. Missing precomputed files raised FileNotFoundError specifying the inputs. An exhaustive fault injection across live modes was outside the run. |
| Raster grid and CRS | WARN | Historical reference shapes 1,001 × 1,006 precomputed and 1,160 × 1,150 synthetic, 20 m, EPSG:32643. The Hansen grid differs and is reprojected in the comparison. Individual shapes/transforms are recorded. |
| NaN/Inf, nodata and value ranges | WARN | Scanned reflectance bands had zero [0,1] violations. Precomputed main reflectance ranged 0.0067–0.7202. NDVI/NDBI each had 649,328 expected NaNs and zero infinities or range violations in precomputed, and 577,999 expected NaNs each in synthetic. Delta range is [-2,2]. The saved live and precomputed Hansen band each exposed 101,320 unmasked infinities on the native grid. The comparison filters nonfinite cells and yielded full coverage on 357,678 valid analysis pixels. |
| Hansen and cause sidecars | WARN | The fresh live run reported 98.62% overall Hansen agreement, 1.61% precision and 6.80% recall. The dominant no-loss cells drive agreement. Tested products use different targets/periods. dNBR sidecar was available and FIRMS was explicitly unavailable, so there was no independent fire confirmation. |
| Numerical and library warnings | WARN | No NumPy divide/invalid, scikit-learn convergence or library deprecation warning found in captured live/study logs. Original offline console receipts showed spatial thinning, sparse temporal pairs and unavailable synthetic FIRMS. Full offline console logs were not retained. |
| Low coverage | PASS | Precomputed had 13,605 low-coverage cells and zero in the valid mask, change masks or reproduced sample. Synthetic had 577,999 and zero in valid/patch masks. The direct screening implementation relies on reflectance masking; contradictory sidecars were not injected. |
| Date order and window overlap | PASS | Replayed dates increase and used 91-day windows 2023-10-21 to 2024-01-19 and 2026-10-20 to 2027-01-18 do not overlap. The latter is the configured window, which extends beyond the audit date. |
| Reversed/equal dates | FAIL | In a mocked-boundary probe, both reached ingest in core.pipeline._execute_pipeline. Local archive screening independently enforces strict year order. |
| Toy NDVI/NDBI, grouping and area | PASS | Two new tests passed in 1.00 s. Expected two loss patches, 162 pixels/6.48 ha, and one built patch, 81 pixels/3.24 ha. Each 20 m pixel is 0.04 ha. The first draft test had an incorrect minimum-pixel expectation; corrected to ceil(2,500/400) = 7. |
| Independent count and exported area | WARN | 4-connected recomputation matched 178 loss/133 built polygons. 4,092 loss and 3,046 built pixels correspond to 163.68 and 121.84 ha, matching projected geometry. Loss count is 175 with 8 connectivity. The filter uses 8 neighbors and the vectorizer uses 4. |
| Class counts, duplicates and units | PASS | Reproduced 2,975 rows, including 475 positive and 2,500 negative. Zero repeated coordinates or feature vectors, 60 m minimum spacing. No constant or 99%-repeated columns. Distances are meters and slope spans 0–43.7°. |
| Spectral leakage and ablation | WARN | Prior NDVI/NDBI predictors precede the first observation. No direct ΔNDVI/ΔNDBI columns. Negative selection uses baseline greenness and small change, creating a risk of proxy relationships. Matched RF settings and folds gave 0.486 ± 0.095 without the two prior indices vs 0.489 ± 0.103 with them. OSM is a snapshot of unknown vintage relative to the baseline. |
| Spatial independence | PASS | 4 km blocks and 2 km purge. Seed-42 sample hash and holdout AUC reproduced exactly. Zero group overlap, 2,000.10 m nearest cross-holdout distance, and ≥2,000.40 m across 15 CV folds. The code permits an unpurged fallback if purging removes a class. That branch was not observed here. |
| Baselines | WARN | Mean CV ROC-AUC: RF 0.489, chance dummy 0.500, edge-only 0.476, road-only 0.422, full logistic 0.540, HGB 0.582. RF beats the two single-feature baselines and trails the other three. The uniform dummy emits tied probabilities. |
| Historical temporal evaluation | WARN | 2023–2026 test ROC-AUC 0.484 with TOA fallback and 0.472 with SR-only. Both are near chance. Synthetic temporal ROC-AUC 0.962 reflects constructed labels. |
| Five seeds and determinism | WARN | Seeds 42–46: 0.721, 0.548, 0.556, 0.659, 0.435. AUC variance 0.00972 (SD 0.099). Same settings, different samples/splits, no retuning. Top-decile Jaccard 0.456–0.490 vs seed 42 on a systematic 1-in-10 map sample. Repeat seed 42 reproduced sample hash, scores and selected cells. |
| Importance and correlated predictors | WARN | Held-out permutation results and per-seed importance in figures/JSON. Prior NDVI and NDBI correlation −0.814, so individual importance can be shared across the predictors. |
| Percentile rank | PASS | Zero observed rank inversions, split ties or valid-mask error in the rank reconstruction. 90.0008% of valid pixels fell below rank 90. The histogram implementation uses 10,000 bins and tied midranks. |
| Historical calibration | WARN | Raw holdout Brier 0.1492 vs 0.0753 for the descriptive constant holdout prevalence reference. CV Brier 0.1985 ± 0.0272. These evaluate an RF score against sampled screening labels. The displayed historical percentile is ordinal. |
| Forecast dates and leakage | WARN | MAIN synthetic TRAIN ends by 2021. Separate TEST transitions are 2021→2024, 2022→2025 and 2023→2026, with 2021 reused as the first test anchor. 2026–2029 paired scenario uses observations through 2026. Paired 2021–2024 reconstruction uses already-seen 2026 labels, so it provides no independent backtest. |
| Dynamic World stability | WARN | Default annual trees=1, built=6, modal/argmax endpoint labels. Persistence and built-probability variants are optional training diagnostics; default TEST labels are endpoint labels. Among 149,472 observed tree-to-built archive pixels, 29,896 (20.0%) switched away from an earlier built label before 2026. 97,290 were built in both 2025 and 2026, and 32,700 first showed built in 2026. These counts measure instability, with no measured false-conversion count. The smaller paired training eligibility footprint had 5,386 positive pixels among 1,483,734 observed, sampled 300/300. |
| Forecast backtest and baselines | WARN | Synthetic pooled MAIN ROC-AUC 0.7542, AP 0.0911, Brier 0.02905; top-5% precision/recall 10.7%/17.4%, top-10% 11.7%/37.9%. No-change ROC-AUC/AP/Brier 0.500/0.03084/0.03084, proximity-to-built ROC-AUC/AP 0.6781/0.05356. Real calibration and baseline results unavailable. |
| Forecast uncertainty | WARN | Synthetic MAIN intervals over nine 500 m blocks, 200 valid bootstrap draws: ROC-AUC 0.744–0.764, AP 0.083–0.105. This quantifies variability in a simulated fixed-score test. Tree variance measures member disagreement and cannot incorporate label noise, extrapolation or change in the data. |
| All-masked/no change/single class | PASS | All masked gives zero valid cells and a class-0 training error. Unchanged yields 144 valid cells, zero patches and a class-1 training error. Single-class forecast metrics returned null ROC/AP with explicit status. |
| Empty AOI and tiny two-class dataset | NOT TESTED | Empty ESZ and tiny one-class paths were exercised. Full empty live AOI and tiny valid two-class run were not forced. |
| ESZ invalid geometry and mislabeled CRS | PASS | Empty, self-intersecting, and UTM coordinates mislabeled as WGS84 all rejected by boundary validation. |
| Missing optional inputs | WARN | Synthetic runs without fire evidence. Missing official ESZ uses the analytical proxy. Precomputed ingest requires rainfall JSON; missing-file error lists it. Isolated malformed rainfall or an authenticated FIRMS outage were not forced. |
| Saved forecast and dashboard wording | PASS | SHA-256 checked recorded forecast artifacts. Tested live dashboard API exposed Three-year scenario probability and constant-rate wording. Historical metadata and PDF identify the 5 km proxy. Full browser text/visual sweep was not performed. |
| GeoTIFF, GeoJSON, CSV, KML, GPX and PDF parsing | PASS | Parsed selected fresh-run rasters, vectors and tables with Rasterio/GeoPandas/pandas, KML/GPX XML and pypdf. Native QGIS/GPS-app interoperability and older cached exports were not tested. |
| Export containment | FAIL | All 40 GPX waypoints were inside the study geometry. Of KML vertices, 21/2,426 historical and 5/179 forecast were outside after tolerance, up to 11.5 m and 5.3 m. The scale is consistent with raster edge cells crossing the boundary. |
| PDF numbers | PASS | Both PDFs parsed as one page and matched all ten expected score lines against the ordered patrol rows. Historical output carries areas/ranks and forecast output carries ranks/probabilities/variance. A separate interactive visual reconciliation was not performed. |

### Repeated 4 km spatial cross-validation on downloaded real inputs

Fifteen folds. The dispersion is across folds, which reuse some samples.

| Score | Mean ± SD |
|---|---:|
| ROC-AUC | 0.4894 ± 0.1031 |
| Average precision | 0.1775 ± 0.0820 |
| Precision in top 5% | 0.1396 ± 0.0985 |
| Recall in top 5% | 0.0360 ± 0.0244 |
| Precision in top 10% | 0.1356 ± 0.0858 |
| Recall in top 10% | 0.0713 ± 0.0462 |
| Raw-score Brier | 0.1985 ± 0.0272 |

## Component inventory

| File and function | Inputs and outputs | Seed |
|---|---|---|
| gee_pipeline.py — scl_valid_mask_values, select_adaptive_window, _collection_for_window, _annual_composite | Sentinel-2 classifications and image stacks to masked reflectance, clear counts, adaptive 31/61/91-day composites and annual SR with TOA fallback | None; source can change |
| screening.py — normalized_difference, calculate_indices, run_screening, mad_threshold_sweep | Six bands to NDVI/NDBI and deltas. Fixed loss uses NDVI past ≥0.4, ΔNDVI ≤−0.15. Built uses ΔNDBI ≥0.10, ΔNDVI ≤−0.10. Optional MAD thresholds. | None |
| screening.py — dynamic_min_patch_pixels, clean_binary_mask, polygons_from_mask | Candidate pixels to 3×3 opening, 8-neighbor area filtering, 4-neighbor polygons and UTM hectares | None |
| screening.py — annual_persistence_filter, compare_hansen_reference; cause_evidence.py — build_dnbr_sidecar, apply_patch_cause_evidence; hansen_diagnostics.py | Annual imagery, Hansen loss, FIRMS events, rainfall and dNBR to persistence, agreement and descriptive tags | None for raster rules |
| local_screening.py — screen_period | Paired Sentinel-2 and Dynamic World seasons to change raster, transition polygons, and areas | None |
| ml_model.py — build_driver_stack, _balanced_samples, _derive_block_size, _purge_nearby_training | Prior indices, distances and terrain to feature matrix, label sample, validation blocks and buffer | 42, configurable and with fold offsets |
| ml_model.py — train_spatial_model, _block_sensitivity, train_domain_model | Feature matrices to overall/loss/built RFs, search, chance dummy, full and single-feature logistic, HGB, ablations, permutation and block diagnostics | 42, with offsets; deterministic logistic here |
| ml_model.py — predict_probability_raster, predict_uncertainty_raster, build_bivariate_priority_raster, vectorize_high_zones | RF scores and member spread to 0–100 percentile, rank classes and vectors | None after fit |
| temporal_model.py — temporal_split, evaluate_temporal_series | Prior-only features and screened annual transitions to separate SR-only and TOA-inclusive temporal RF metrics | 42 default |
| forecast_data.py — _export_year; forecast_features.py — anchor_predictors, labeled_outcomes, thin_sample | Spectral, terrain, rain and land cover to eligible forest, predictors, endpoint/persistence/threshold labels and cohort samples | 42 with cohort offsets |
| forecast_pipeline.py — run_paired_forecast | Two real snapshots to weighted RF, five-year score, constant-hazard scenario, percentile and member variance | 42 |
| forecast_pipeline.py — run_forecast; forecast_model.py — select_forest, fit_benchmarks, buffered_folds, AveragedClassifier | Mixed-horizon and three-year RF, HGB, standardized logistic, road and edge-only logistic, ablations, optional 50/50 RF–HGB blend and final refit | 42, with repeat offsets |
| forecast_model.py — calibrate, Calibration.apply, predict, model_metrics; forecast_uncertainty.py — pooled_intervals, paired_intervals | Out-of-fold scores to Platt with prevalence correction, tree variance, tied percentile, reliability and spatial bootstrap | Bootstrap 42 |
| forecast_experiments.py — temporal_cv, tune_hgb, calibration_cv, compare_features, compare_toa, compare_labels | Forward chaining, HGB search, Platt/isotonic/year calibration comparisons, feature/source/label sensitivity | Seeded folds based on 42 |
| forecast_chips.py — AnnualChipDataset; deep_models.py — build_model, masked_bce_loss, train_model, tiled_inference; forecast_embeddings.py — fit_embedding_pca | Optional CNN, U-Net, temporal and fusion nets, masked loss, chip and tiled inference, training-only PCA. No previously trained encoder configured. | Default 42 and seeded transforms |
| validation_sampling.py; validation_report.py — summarize_validation | Stratified reviewer points and independent annotations to area-adjusted confusion/precision/recall and intervals | Explicit sample/interval seeds |

## Ranked issues and proposed fixes

| Severity | Issue and root cause | Proposed fix |
|---|---|---|
| High | Historical spatial/temporal generalization near chance with high seed dependence. The RF learns rules and spatial associations in proxy labels. | Collect independent reviewer labels, set frozen geographic/temporal validation, and show CV and variability alongside the single holdout. |
| High | Real forecast probability lacks temporal validation. A single five-year transition supplies the constant-hazard projection, and the reconstruction sees its later label endpoint. | Complete a compatible annual archive, run a real temporal holdout and keep the reconstruction explicitly labeled. |
| High | Dynamic World endpoint flicker is unadjudicated. Endpoint argmax treats transient and persistent labels alike. | Evaluate a predeclared persistence/confidence rule against independent references and retain a consistent endpoint benchmark. |
| Medium | Shared entry point accepts invalid date order and screening depends on masking consistency. | Reject equal/reversed dates, report overlapping windows and validate quality flags against reflectance nodata. |
| Medium | Holdout can fall back to unpurged training, and current roads have unverified historic dates. | Record actual fold spacing, mark insufficient folds unavailable and use dated road snapshots for prospective tests. |
| Medium | Raster edge polygons can cross the study boundary and polygon counts depend on connectivity. | Clip and recalculate exported geometry where exact containment is required, document connectivity. |
| Medium | The native Hansen sidecar contains infinities outside finite coverage and advertises no effective mask for them. The model's reference comparison filters them explicitly, but external readers may not. | Normalize nonfinite references to declared nodata and retain the reference coverage denominator in every agreement report. |
| Low | The verification CLI lacks Part 2 stage timing artifacts and optional deep training cannot run in this environment. | Persist forecast stage timing and document a reproducible optional PyTorch environment. |

## What the models can and cannot support

The historical workflow maps candidate vegetation and built-up changes for inspection against imagery and field evidence. The RF ranks similarity to screening-rule labels, with weak evidence that the ranking generalizes across geography or time.

The 2026–2029 map provides a comparative priority and a scenario estimate for a satellite-defined tree-to-built transition. It has no measured future accuracy or validated site-level chance. Field or land-record evidence and an authoritative boundary are needed to establish encroachment.

## Reproduction and added tests

Run the [audit script](../scripts/run_model_audit.py) from the repository root with the project Python. A configured GEE_PROJECT_ID enables live runs. Use --collect-only --output work/model-audit to regenerate the measurements from completed audit runs. The folder holds ROC, precision–recall, calibration, permutation importance and seed plots.

Two new tests in [test_model_audit_screening.py](../tests/test_model_audit_screening.py) cover known raster rules and hectares, plus the diagonal-component convention. Existing tests were not modified.
