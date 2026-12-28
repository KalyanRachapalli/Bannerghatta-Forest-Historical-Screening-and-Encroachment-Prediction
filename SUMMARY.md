# Project implementation ledger

This file consolidates the former `PLAN.md`, `CHANGELOG.md`, and prior implementation summaries. For full usage and interpretation, see `README.md`; model scope and evaluation limits are in `MODEL_CARD.md`.

## Preserved contract and live-ingestion finding

- Core artifact contract is unchanged: `aoi_stack.tif` (8 bands), `aoi_boundaries.geojson`, `osm_roads.geojson`, and `rainfall_context.json`.
- The stale live tiles in `work/gee_full_probe`, `work/live_fixed_probe`, and `work/live_retry` contained constant-zero reflectance, while fresh Earth Engine data had nonconstant values. Cache reuse checked only that files opened and had non-nodata pixels. Cached tiles are now checked for valid, nonconstant reflectance; stack health checks report per-band count/range and require at least 50% valid pixels in the analysis polygon.
- Synthetic mode remains offline and is labeled as illustrative throughout the app and outputs.
- The five-kilometre buffer is explicitly an analytical ESZ proxy. Screening candidates and model rankings are not legal findings or validated forecasts.

## T1–T8 continuation status (2026-12-02)

| Task | Status | Evidence / commit |
|---|---|---|
| T1 Reviewer workflow and app checks | Done | `test_synthetic_completed_review_report_requires_matching_digest`, `test_streamlit_synthetic_tabs_render_without_exceptions`; `7972ecd` |
| T2 Saved-artifact cache hits | Done | `test_app_cache_hit_reads_saved_screening_artifacts_only`; `bc8dc06` |
| T3 Official ESZ validation | Done | CRS, geometry, plausibility, overlap tests and applied-mask SHA-256; `ae6dff0` |
| T4 TOA fallback stratification | Done | JSON/CSV spatial-block and temporal-pair strata; fixture test; `6987e1a` |
| T5 Cause evidence | Blocked on input | Optional B12/dNBR and rule-based cause output are implemented. Real FIRMS API validation needs `FIRMS_MAP_KEY`; mocked API test passes; `a6024ea` |
| T6 Hansen diagnostics | Done | `model/hansen_diagnostics.json` and `.csv`, reproduced baseline and three controlled comparisons; `5a86eb8` |
| T7 Estimator/UI/verifier checks | Blocked on input | Hand-computed estimator and four-tab banner checks pass. Synthetic verifier completed; fresh live verifier needs `GEE_PROJECT_ID` and Earth Engine credentials. Saved live metrics match expected; `c62a4a6` |
| T8 Documentation | Done | README, model card, evaluation summary, and this ledger align to verified behavior and limitations; final pytest `42 passed in 95.56s`, Ruff and Mypy pass. |

## Completion status (all 35 original items)

| Item | Status | Evidence / remaining limit |
|---:|---|---|
| 1 | Done | Live cached constant-zero tile root cause identified; stale cache validation fixed. |
| 2 | Done | Empty pixels use `-9999` nodata rather than zero. |
| 3 | Done | `assert_stack_healthy()` checks six reflectance bands and records counts/ranges/coverage. |
| 4 | Done | Tiny real-live bundle fixture exists under `tests/fixtures/real_live_bundle/`; offline tests use it without network calls. |
| 5 | Done | Precomputed local artifact bundle mode does not require Earth Engine credentials. |
| 6 | Done | Synthetic banner/watermarks and provenance metadata are shown in the app and outputs. |
| 7 | Done | Separate vegetation-loss and built-up models; each prediction raster is masked to its training domain. |
| 8 | Done | `feature_policy.py` rejects dated predictors overlapping labels or ending at/after `t0`; tests enumerate pair-feature periods. |
| 9 | Done | OSM road use is configurable; road/no-road results are compared and temporal models exclude undated current roads. |
| 10 | Done | Persistence from `annual_YYYY.tif`; live 2023–2026 flags reduced 73.7% (loss) and 70.6% (built-up). This is disappearance under a rule, not an estimate of true noise. |
| 11 | Done | Per-year SR/TOA coverage and numeric fallback-share strata for spatial CV validation blocks and temporal pairs are written to JSON/CSV and shown in Risk insights. |
| 12 | Done | Optional stable-pixel median/MAD thresholds and 2.0/2.5/3.0 sensitivity sweep; fixed thresholds remain unchanged by default. |
| 13 | Done | Synthetic generator now gives distinct vegetation-loss and built-up areas; tests assert they differ. |
| 14 | Done | Spatial block size is data-derived; buffer gap and repeated GroupKFold are recorded. |
| 15 | Done | 5k–20k sample choices and spatial thinning; folds missing a class after purge are skipped and recorded. |
| 16 | Done | Main and domain RF estimators persist as joblib with schema/feature/version/training-data metadata; app loads and checks the model artifact. |
| 17 | Done | Randomized search occurs inside grouped folds; HistGradientBoosting is a same-fold comparator. |
| 18 | Done | 0–100 values are labeled empirical relative percentile ranks, not calibrated probabilities. |
| 19 | Done | Schema/dataset cache versions included; key output writes use same-directory temporary files and atomic replacement. |
| 20 | Done | 2023–2024 Hansen comparison plus baseline-forest, persistence, and one-pixel-tolerance diagnostics; `model/hansen_diagnostics.json`. Precision/recall only; Hansen is not field truth. |
| 21 | Done | Gain/lift and precision/capture at top 5%, 10%, and 20% exported and shown. |
| 22 | Done | 1/2/5 km block sensitivity with spatial-group bootstrap 95% intervals. |
| 23 | Done | Applicable no-road, no-buffer-edge, no-spectral, no-terrain, no-historical-clearing and leave-one-feature-out comparisons are included. |
| 24 | Done | Road-only and forest-edge-only baselines are in the comparison table. |
| 25 | Done | Real 2023→2026 temporal holdout with relaxed pair spacing and `t0` leakage guard. Two eligible training pairs mean exploratory metrics; live AUC 0.497/0.489, near random. |
| 26 | Partial / blocked on input | GeoJSON cause fields list persistence, optional dNBR/B12, FIRMS status/hits, CHIRPS difference, and patch size/shape. Rule-based cause labels are uncalibrated. Real FIRMS retrieval requires `FIRMS_MAP_KEY`; B12 is absent from older/precomputed bundles. |
| 27 | Done | In-app point review, annual image chips, saved reviewer labels, matching-design digest, and area-adjusted report; “not independently validated” stays until a current report exists. No labels were supplied. |
| 28 | Done | Folium side-by-side before/after comparison map. |
| 29 | Done | Polygon evidence cards include area/rank/uncertainty, annual NDVI, cause note, and review status. |
| 30 | Done | 3×3 relative-rank × tree-vote-spread GeoTIFF is generated and downloadable. |
| 31 | Done | KML, GPX, and one-page PDF field exports include nearest-current-road and analysis-boundary distance. |
| 32 | Partial / blocked on input | Live uploader and `OFFICIAL_ESZ_PATH` configuration validate CRS, geometry, area, and park overlap; metadata records the applied-mask digest. No legal ESZ file was supplied, so the proxy remains default. |
| 33 | Done | App and CLI use the shared core runner for new runs; the app cache-hit test reconstructs screening from saved artifacts without rerunning pipeline or screening. |
| 34 | Done | `.gitignore` covers generated/local artifacts; GitHub Actions runs pytest, synthetic verify, Ruff and Mypy checks. |
| 35 | Done | `PLAN.md` and `CHANGELOG.md` were consolidated into this ledger; README and MODEL_CARD reflect current behavior and limits. |

## Latest verification

- Latest full offline checks after T8: **42 passed in 95.56 s**; Ruff `All checks passed!`; CI-target Mypy `Success: no issues found in 2 source files`; `git diff --check` passed.
- Synthetic verifier at 20 m completed successfully to `.cache/final-synthetic-atomic/`. Results (including high areas and model scores) are software checks only, not real-world findings.
- The fresh T7 live verifier could not start: `GEE_PROJECT_ID is required`. Saved `.cache/live-final-20m/` was compared instead. Its model metrics match the app formatting and the recorded values below; this is not a fresh T7 live run.
- Live screening candidates: 1,413.20 ha vegetation loss and 1,683.48 ha built-up. Under the 2023→2026 retrospective persistence rule, 371.72 ha and 494.20 ha remained; 1,041.48 ha and 1,189.28 ha disappeared.
- Live main spatial holdout: ROC-AUC 0.749; top-5/10/20% capture 8.6/18.0/32.4%, versus random 5/10/20%. Spatial CV mean ROC-AUC 0.629 (SD 0.040). These are tests against screening-generated labels, not independent ground truth.
- Live temporal holdout: ROC-AUC 0.497 (SR+TOA) and 0.489 (SR-only), effectively random. Both use only two eligible training pairs and are exploratory.
- Hansen baseline precision/recall: 1.77%/57.47%; baseline-forest proxy: 1.77%/74.11%; persistence: 3.85%/32.81%; one-pixel tolerance: 3.26%/65.35%. Definitions and changes are in `model/hansen_diagnostics.json` and `evaluation_summary.md`.

## Inputs still needed / unresolved limitations

- Approximately 200–300 independent reviewer labels to start, plus the matching `validation_sample_design.json` and date-matched independent imagery/field reference.
- Legally notified ESZ GeoJSON if the user wants an official mask rather than the 5 km proxy.
- `FIRMS_MAP_KEY` to execute the real FIRMS join; older bundles without B12 will still lack dNBR.
- `GEE_PROJECT_ID` and Earth Engine authentication to run a fresh live verifier.
- More independent temporal events and training periods to assess a true future forecast; current temporal holdout is near random.
- A dated historical road dataset before using road distance in temporal models.
- An OSM roads vintage is still needed before road distance can be treated as a historical temporal predictor.
