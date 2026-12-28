# Bannerghatta Forest Monitor — project field guide

**Audit date:** 6 December 2026 (Asia/Kolkata)  
**Repository:** D:\MINI PROJECT  
**Purpose:** Explain the implementation present in the repository and distinguish it from workflows that were not used in the saved forecast. This is not a legal boundary determination or ground validation.

## Table of contents

1. Big picture and repo map
2. Configuration, coordinates and grid
3. Data acquisition and satellite processing
4. Historical screening
5. Labels and number reconciliation
6. Features
7. Training and models
8. Forecast calculation
9. Patrol zones and exports
10. Other analysis modules
11. Validation, review and honesty
12. Custom dashboard and legacy Streamlit app
13. Saved runs, performance and reproducibility
14. Slack integration
15. Tests, CI, tooling and documentation
16. How to run everything
17. Inventory of discovered runs
18. Data sources, licences and attribution
19. Dashboard security and privacy review
20. Known defects and causes
21. Project history
22. Whole-project synthesis

### Evidence rules and scope

“Saved forecast” means outputs/local-archive-20261206-073936/forecast-2026-2029, whose forecast_manifest.json marks schema bannerghatta-forecast-1 and REAL provenance. Its recorded model is paired_snapshot_rf; train=[[2021,2026]], test=[], inference=[2026,2029]. “Full workflow” means the other multi-cohort branch of forecast_pipeline.run_forecast. Its validation options must not be attributed to this saved forecast. All numbers below are read from saved manifests, JSON summaries, code or catalog output. Code references are file and line ranges as inspected on 6 Dec 2026. The working tree already had modifications/untracked outputs; this report does not claim clean version control.

---

## 1. Big picture and repository map

**What it is.** The app does historical satellite change screening and produces a relative forecast-risk ranking for patrol planning.

**PLAIN ENGLISH.** Earth Engine or a saved local archive supplies satellite and supporting data. Python aligns the maps, compares land-cover labels, trains a Random Forest for the saved forecast, scores eligible forest pixels, groups high-ranked pixels into patrol zones, and saves maps/tables. The local dashboard displays those artifacts. Slack is optional and only sends queued notifications when separately enabled.

**TECHNICAL DETAIL / call flow.**

Earth Engine or local downloader → annual Sentinel-2 and Dynamic World products plus terrain/rainfall/boundaries/roads → aligned rasters → historical tree-to-built screen OR anchor features plus endpoint labels → thinning and weighted Random Forest → five-year transition score converted to a three-year scenario probability → relative percentile rank → 250 m patrol cells → GeoTIFF/GeoJSON/JSON/joblib → catalog and HTTP API → browser map and downloads → optional Slack outbox/worker.

Main paths: download_bannerghatta_data.py for the full local archive; local_screening.screen_period for archive screening; forecast_pipeline.run_paired_forecast for the saved forecast. The live path is app.py → core.pipeline.run_pipeline → core.ingest.load_inputs → gee_pipeline.build_gee_bundle. The custom dashboard is web_ui/serve_ui.py with web_ui/catalog.py; legacy UI is app.py and forecast_ui.py.

| Folder | Purpose |
|---|---|
| Root Python files | Configuration, ingestion, screening, forecasting, validation, exports, model helpers and timing. |
| core | Pipeline orchestration, ingestion, screening/model/validation wrappers, live cache and worker. |
| web_ui | HTTP API, run catalog, raster rendering, browser app, map theme, Leaflet assets and generated browser-test dependencies. |
| slack_integration | Optional settings, message rendering, privacy, durable queue, delivery worker and diagnostics. |
| scripts | Secret scanner, viewer restart, smoke test and real archive downloader. |
| tests | Unit/integration/browser/Slack tests and fixtures. |
| docs | Method, model catalog, performance, validation, data setup and Slack guidance. |
| data/bannerghatta_local/real_2021_2026 | REAL 2021–2026 local archive; at audit 1,138 files totaling 7,455,552,369 bytes including cached tiles. |
| outputs/archive-screening-2021-2026 | 15 REAL historical date-pair outputs. |
| outputs/local-archive-20261206-073936 | Local 2021–2026 screen and 2026–2029 forecast. |
| work, tmp | Prior diagnostic/performance runs and probes; some are discoverable by the dashboard. |
| .cache, cache | Local cache and Slack queue state. |
| .github, .streamlit | CI workflow and legacy Streamlit settings. |

Archive manifest facts: 10 m, EPSG:32643, 2,897 columns × 6,259 rows, bounds [762550,1363630,791520,1426220], 5,000 m analytical buffer, years 2021–2026. The saved forecast manifest records 18,949.57 ha scored forest, 1,892.39 ha top-decile high risk, 4,679 High Risk zones. Historical 2021–2026 summary records 1,494.72 ha, 6,720 polygons and 119,067.14 ha paired observed land cover.

**Failure/verification.** Missing years, bad grid alignment, unhealthy imagery or absent completion artifacts can stop processing or hide a run. Inspect download_manifest.json, forecast_manifest.json and period_summary.json. Relevant code: forecast_data.py:230–289, web_ui/catalog.py:257–298.

---

## 2. Configuration, coordinates and grid

**What it is.** This defines project settings, map projections, pixel sizes, nodata and cache locations.

**PLAIN ENGLISH.** A common projected grid ensures a pixel in one year overlays the same ground point in another year. The analysis mainly uses 10 m square cells. Missing or invalid values are marked nodata and excluded. The 5 km buffer is a proxy study area, not an official ESZ boundary.

**TECHNICAL DETAIL.** config.py:12–46 defines GEE_PROJECT_ID, OFFICIAL_ESZ_PATH; default comparison windows (2023 Jan–Apr and 2026 Jan–Apr); rainfall context windows; temporal range 2016–2026; analytical buffer 5,000 m; target EPSG:32643; display EPSG:4326; nodata -9999; scale 10 m and fallback 20 m; tile size 5,000 m; distance grid cap 60,000,000; spatial-block defaults 2,000 m, minimum 5 holdout and 15 total blocks, max 10% per block; default sample target 5,000; seed 42; schema 2.6; dataset key; spectral thresholds -0.15 and +0.10; minimum patch 25 pixels; risk cutoffs 40/70. SATELLITE_SCREENING_CACHE_DIR can override the default cache (config.py:49–55). PipelineSettings validates positive spatial dimensions and nodata < -1000 (config.py:58–81).

Saved archive transform is [10,0,762550,0,-10,1426220]. A 10 m pixel is 100 m² or 0.01 ha. Source layers share the same CRS, transform and shape; local_screening rejects mismatches (local_screening.py:68–71). Forecast predictor availability requires finite non-nodata reflectance, finite terrain and valid TOA flag, inside the mask, and TREE class at anchor year (forecast_features.py:211–216). Forecast distances are measured in metres in EPSG:32643; browser maps use latitude/longitude EPSG:4326.

Names of environment variables in code/example configuration: GEE_PROJECT_ID, OFFICIAL_ESZ_PATH, SATELLITE_SCREENING_CACHE_DIR; Slack variables include SLACK_ENABLED, SLACK_BOT_TOKEN, SLACK_CHANNEL_ALERTS, SLACK_CHANNEL_PATROL, SLACK_CHANNEL_ERRORS, matching webhook variables, SLACK_COORDINATE_PRIVACY, SLACK_ALLOW_EXACT, SLACK_DASHBOARD_BASE_URL, SLACK_QUIET_HOURS, SLACK_TIMEZONE, SLACK_TOP_N, SLACK_DEDUPE_HOURS and outbox settings. Names/defaults are in .env.example and slack_integration/config.py:36–165. Secret values were not read or recorded.

Outputs use GeoTIFF, GeoJSON, JSON, CSV, joblib, KML, GPX or PDF depending on workflow. Areas/distances use projected metres; web-facing geometry is generally converted to EPSG:4326. Nodata is not a measured zero. The saved forecast explicitly says official_esz_mask_applied=false.

**Failure/edge cases.** Input grids must match exactly in historical screening. A valid official boundary is optional; absent/rejected file makes the pipeline use the 5 km proxy. Verify with download_manifest.json and forecast_manifest.json.

---

## 3. Data acquisition and satellite processing

**What it is.** Creates comparable annual satellite composites and support layers.

**PLAIN ENGLISH.** The downloader selects January–April scenes, masks clouds and unusable pixels, combines clear observations, and stores land-cover labels alongside terrain and rainfall context. The archive can then be used offline; the legacy live app can acquire data through Earth Engine.

**TECHNICAL DETAIL.** Collections named in code: COPERNICUS/S2_SR_HARMONIZED, COPERNICUS/S2_HARMONIZED (TOA fallback), GOOGLE/DYNAMICWORLD/V1, UCSB-CHG/CHIRPS/DAILY, USGS/SRTMGL1_003 (download_bannerghatta_data.py:49–61). Saved archive also records ESA/WorldCover/v100, UMD/hansen/global_forest_change_2025_v1_13, NASA/NASADEM_HGT/001, a GatiShakti boundary parquet and Geofabrik OSM source in download_manifest.json. Live boundaries use WCMC/WDPA/current/polygons, filter India and Bannerghatta name, dissolve matches and obtain geometry (gee_pipeline.py:173–193). Uploaded official ESZ is validated, otherwise code buffers park by settings.buffer_meters (default 5,000 m) and marks the boundary as analytical_buffer_5km (gee_pipeline.py:194–210).

SCL mask excludes classes 0,1,3,7,8,9,10,11; retained live bands are B4, B8, B11, B12 and are multiplied by 0.0001 (gee_pipeline.py:156–169). Archive downloader exports B2/B3/B4/B8/B11/B12 and indices plus provenance flag (download_bannerghatta_data.py:60–61, 342–350). Adaptive observations use 31, 61 or 91 days, expanding until the pixel has at least three clear observations (gee_pipeline.py:220–230). Annual archive range is Jan 1–Apr 30 (manifest).

Index equations in forecast_features.py:98–104:
- NDVI = (NIR − Red)/(NIR + Red)
- NBR = (NIR − SWIR2)/(NIR + SWIR2)
- BSI = (SWIR1 + Red − NIR − Blue)/(SWIR1 + Red + NIR + Blue)
A near-zero denominator (≤1e-7) yields zero. Historical screening additionally uses NDBI=(SWIR1−NIR)/(SWIR1+NIR) (screening.py:388–400).

Dynamic World class labels are 0–8, with TREE and BUILT constants in forecast_data.py. Local archive historical comparisons use modal label rasters; annual forecast predictor bands use the largest mean class probability (argmax). Optional built-probability labels exist, but saved threshold is null, so that option was not used (forecast_features.py:251–272; forecast_pipeline.py:388–408). Saved S2 SR counts for 2021–2026: 48, 50, 48, 49, 54, 58; matched TOA scenes: zero in all six years. Dynamic World scene counts are in the manifest for 2022–25 (54,35,35,35); missing 2021/2026 DW scene-count entries are NOT FOUND in the manifest excerpt. Saved reflectance valid fractions are ~99.998% in 2021 and ~99.994% in 2026. Validator requires at least 50% valid pixels with nonconstant positive values (forecast_data.py:282–288).

Outputs: sentinel2_YEAR.tif, dynamic_world_YEAR.tif, forecast_annual/annual_YEAR.tif, aoi_boundaries.geojson, osm_roads.geojson, download_manifest.json. Earth Engine initializes with project ID, 120 s RPC deadline and max retries 2 (gee_pipeline.py:137–153). Tile export/download, retries, mosaicking and raster validation are in gee_pipeline.py:318–470; downloader’s cached parallel tile export is download_bannerghatta_data.py:270–321. Failures include empty scene window, bad boundary/asset, API/network/quota errors, invalid tiles and insufficient coverage.

---

## 4. Historical screening

**What it is.** Compares observed cover labels at two dates and preserves spectral context for human review.

**PLAIN ENGLISH.** The saved historical screen checks whether a known TREE pixel in the first year is a known BUILT pixel in the later year. It writes change rasters and polygons around matching pixels. The output is a candidate screen, not a legal finding.

**TECHNICAL DETAIL.** local_screening._screen_period checks cached years, exact grid alignment and reads the NDVI/NDBI and label bands in raster blocks (local_screening.py:56–88). Observed means both Dynamic World labels are in 0…8 and unmasked. Conversion is old label TREE and new label BUILT (82–85). The five TIFF bands are start_ndvi, end_ndvi, delta_ndvi, delta_ndbi and forest_to_built (local_screening.py:21, 72–88). Polygons are generated from every connected positive mask component, with area_ha from projected pixel geometry (89–102).

For the REAL 2021–2026 screen: 149,472 pixels ×0.01 ha = 1,494.72 ha =14.9472 km²; 11,906,714 observed cells ×0.01ha=119,067.14ha; summary says 6,720 polygons. These are values in outputs/archive-screening-2021-2026/screen-2021-2026/period_summary.json.

No minimum patch or persistence filter is applied in this archive path: hits flow directly to polygonization (local_screening.py:84–100). This differs from spectral screening.py, whose configurable thresholds default to dNDVI≤−0.15 and dNDBI≥0.10, then applies 3×3 morphological opening and 8-connected components with default 25 pixels (0.25 ha at 10 m) (config.py:42–46; screening.py:403–423, 439–460). Do not transfer those thresholds to the archive modal-label screen.

**Outputs and caveats.** historical_change.tif, forest_to_built.geojson, period_summary.json. The dashboard archive catalog also requires aoi_boundaries.geojson (web_ui/catalog.py:79–82, 289–298). Mixed pixels, label error and changes in observation coverage can create candidates; a polygon is not an independently verified event.

---

## 5. Labels and number reconciliation

**What it is.** Explains why historical conversion count and model training positives differ.

**PLAIN ENGLISH.** Historical screening asks how many cells changed from trees to built across the whole observed area. The forecast asks a narrower question: among usable 2021 forest cells with a valid 2026 label, which became built? It then selects only 600 spaced samples for fitting.

**Definitions and exact code.**
1. Inside: pixel belongs to the analytical mask.
2. Available feature pixel: reflectance is finite/non-nodata; terrain is finite; provenance is valid.
3. Anchor forest: available pixel with 2021 class TREE (forecast_features.py:211–216).
4. Observed endpoint: label class is 0–8 with valid provenance (251–272).
5. Positive: observed endpoint class BUILT; negative: observed non-BUILT.
6. Sample: deterministic thin_sample result, with 30 m spacing and seed 42; fast mode caps it at 600 (forecast_pipeline.py:344–358).

Saved model/forecast_evaluation.json gives 1,483,734 observed training cohort pixels, 5,386 positives (0.363%), 600 sampled, 300 sampled positives. There are 11,906,714 paired observed cover cells in the historical summary; 149,472 modal TREE→BUILT pixels. These are different universes and label recipes. Subtracting gives 144,086, but that is not a meaningful error count. Historical uses modal labels; forecast uses annual mean-probability argmax; forecast additionally requires 2021 TREE, usable model features and valid 2026 outcomes. The saved run does not preserve per-filter counts or a pixelwise reconciliation. Those intermediate counts and exact overlap are NOT FOUND in the saved JSON.

| Number | Value | Meaning |
|---|---:|---|
| Historical observed cover | 11,906,714 cells / 119,067.14 ha | Known labels in both periods. |
| Historical TREE→BUILT | 149,472 / 1,494.72 ha | All modal label transitions from tree to built. |
| Forecast observed cohort | 1,483,734 | Eligible 2021 forest pixels with usable 2026 label. |
| Forecast positives | 5,386 | Endpoint built class within that cohort. |
| Fitting sample | 600, 300 positive | Thinned sample used by this saved run. |

Sample weight for class c is population_count[c]/sample_count[c] and attached per sample (forecast_pipeline.py:354–357). It compensates the equal class sample allocation in the weighted fit; it does not calibrate probabilities. No cleaner error rate can be selected without independent reference data.

---

## 6. Features

**What it is.** Pixel predictors used to rank current forest. Importance is a tree-split statistic, not a cause.

**PLAIN ENGLISH.** The saved forest uses proximity to mapped cover and built land, proximity to the analysis boundary, slope, elevation, aspect, vegetation/surface indices and prior-year rainfall. Road distance is displayed for patrol teams but is not one of the saved model features.

**TECHNICAL DETAIL.** forecast_features.anchor_predictors makes the feature matrix from the anchor annual raster (forecast_features.py:202–248). Distance transform uses the 10 m grid, returns metres and caps at 20 km (91–95). Definitions:
- d_edge: distance to any known non-tree Dynamic World class, a land-cover edge proxy (217–221), not strictly a forest-only edge.
- d_built: distance to known BUILT class (221).
- d_boundary: distance to rasterized analytical geometry boundary (219–221); with no official ESZ it is the 5 km proxy.
- slope in degrees, elevation in metres, aspect_sin/aspect_cos from aspect degrees (234–239).
- NDVI, NBR, BSI formulas in Section 3 (forecast_features.py:98–104).
- rain_anomaly: prior calendar-year rainfall context. Saved feature periods show 2020 for 2021 anchor and 2025 for 2026 anchor (evaluation JSON).
- d_road: optionally built from the current OSM road layer (240–245), but excluded from PAIRED_FEATURES in forecast_pipeline.py:100–102.
- Full workflow has historical trend/loss, neighborhood and horizon predictors defined in forecast_features.py:24–30, 64–87, 167–200; they are not among the saved run’s eleven features.

Saved sklearn feature_importances_: d_built .2430, rain_anomaly .1681, d_edge .1236, d_boundary .1022, BSI .0794, NBR .0547, NDVI .0541, aspect_cos .0536, aspect_sin .0427, slope .0409, elevation .0377 (model/forecast_evaluation.json; forecast_pipeline.py:408). These impurity importances sum to about one. They do not say that a variable caused change; proximity dominance should be independently checked.

feature_dates applies an exclusive May 1 anchor cutoff; leakage guards are feature_policy.assert_features_precede_t0 and assert_forecast_cohorts (forecast_features.py:53–88; feature_policy.py:6–43). Road proximity mismatch: patrol nearest-road value is computed for zone points from OSM in forecast_pipeline.py:266–270, while d_road is absent from this model.

---

## 7. Training and models

**What it is.** Fits the Random Forest behind the saved 2026–2029 ranking.

**PLAIN ENGLISH.** It learns from the relationship between 2021 pixel conditions and 2026 land-cover outcomes. For speed, the saved run uses 600 spaced samples and 75 trees. It does not reserve a separate test pair, so it has no saved held-out forecast accuracy.

**TECHNICAL DETAIL.** run_paired_forecast validates inputs, creates spatial-only 2021 features, labels them using 2026, applies thin_sample with 30 m minimum spacing and seed 42, and applies population/sample class weights (forecast_pipeline.py:329–363). Saved hyperparameters: 75 trees, max_depth 12, min_samples_leaf 4, max_features sqrt, class_weight null, two joblib workers. Fast mode caps sample count to 600 and tree count to 75 (348–363). Model serialization is model/forecast_rf.joblib; config and evaluation are JSON (409–412). train_samples timer includes extraction and thinning; forest_fit is just fit call (344–363).

The full multi-cohort branch can create spatial CV, model search, calibration, HGB comparison, ensemble, feature/label ablations and block sensitivity (forecast_pipeline.py:448 onward; flags at 758–854). These are separate optional capabilities. The saved manifest says paired_snapshot_rf, train [[2021,2026]], test [], cohorts [], pooled {}, temporal_validation unavailable. Thus the saved forecast did not report those validation metrics or calibration.

Other model modules: forecast_model.py contains shared estimators/candidates; forecast_uncertainty.py calibration/uncertainty tools; forecast_experiments.py comparison/ablation tools; forecast_embeddings.py optional embedding adapter; forecast_chips.py and deep_models.py image-chip/deep-learning experiments; ml_model.py historical susceptibility model and search; temporal_model.py temporal model/fold helpers. Their presence does not imply they ran. docs/deep_model_comparison.md describes deep learning as not integrated/validated as a winner; the forecast manifest proves which branch actually ran.

**Limitations and verify.** A single transition can reflect label noise and location-specific patterns; balanced sampling requires weights; no held-out test or probability calibration is saved. Open outputs/local-archive-20261206-073936/forecast-2026-2029/model/forecast_evaluation.json and forecast_manifest.json.

## 8. Forecast calculation

**What it is.** Converts a five-year transition score into a three-year scenario probability and relative percentile.

**PLAIN ENGLISH.** The model scores valid 2026 TREE pixels. It translates the five-year score using a constant annual-rate assumption and ranks each result against the other forest pixels. It helps prioritize review; it does not promise that a pixel will change by 2029.

**TECHNICAL DETAIL.** Let p5 be the Random Forest five-year probability of built conversion. Under constant annual hazard h, 1−p5=(1−h)^5. Then p3=1−(1−p5)^(3/5), exactly forecast_pipeline.py:378. The saved manifest calls this constant_annual_hazard. It is a scenario transformation, not calibration or validation. Percentile is (average_rank−0.5)/N×100 with average tie ranks (forecast_pipeline.py:379). Band 1 of forecast_3yr_2026_2029.tif is scenario probability; band 2 is percentile.

The uncertainty TIFF stores variance of per-tree five-year probabilities. “Average tree agreement” is mean(1−2√variance) (forecast_pipeline.py:423–437); saved 96.5286% is a transformed average spread score, not empirical accuracy nor literal fraction of trees voting the same way. Standing forest = eligible 2026 TREE pixels, area = pixel count ×0.01 ha. High risk = percentile ≥90; medium = ≥80 and <90 (forecast_pipeline.py:247–248,434–437). Saved area: 18,949.57 ha scored, 1,892.39 ha high. A saved real single-pixel probability is NOT FOUND. Illustrative calculation only: p5=.20 gives p3≈.125; this is not a readout from the project raster.

**Failure/output.** Missing valid forest/predictors abort inference (forecast_pipeline.py:367–379). No saved held-out accuracy or calibration applies to this paired run.

---

## 9. Patrol zones and exports

**What it is.** Groups high-ranked pixels into field-review areas and generates download formats.

**PLAIN ENGLISH.** Top-ranked pixels are grouped in 250 m grid cells. The dashboard shows only up to 20 zones per risk tier, but the saved GeoJSON has all zones. Local downloads expose exact coordinates.

**TECHNICAL DETAIL.** At 10 m, a 250 m cell is 25×25 pixels. forecast_pipeline.py:242–276 assigns high tier ≥90th percentile and medium ≥80th, polygonizes selected cells, dissolves by cell/tier, calculates means and area, finds representative points, measures analysis-boundary and OSM-road distances, stores coordinates/provenance/disclaimer, sorts by mean rank and sets priority. Disconnected shapes can yield multiple polygons. The patrol table’s display cap is in web_ui/app.js:258–343. Saved file: 11,668 features, 4,679 High Risk and 6,989 Medium Risk, 25,524,445 bytes. KML/GPX/GeoJSON/PDF export handlers are forecast_exports.py:18–65 and serve_ui.py:264–271; PDF includes top ten.

Stage timing assigns 65.673670 s (63.692% of 103.11136 s) to zone_writing. The timed stage wraps zone generation and GeoJSON writing; output is 25.5 MB. Exact split between polygon operations and serialization is NOT FOUND in timings (forecast_pipeline.py:429–433).

**Caveats.** Cells are not official patrol boundaries. Patrol road distance is current OSM geometry, not a predictor in paired model. Local export coordinates are exact; Slack’s privacy treatment does not change them.

---

## 10. Other analysis modules

| Module | Role and evidence | Saved paired forecast? |
|---|---|---|
| core/pipeline.py, core/ingest.py | Live/precomputed/synthetic orchestration and input selection (55–101; 19–45). | Not the local paired CLI branch. |
| core/screen.py, core/model.py, core/validate.py | Stage adapters. | Not invoked directly by paired function. |
| core/live_cache.py, core/live_worker.py | Live cache and background worker. | Legacy live UI only. |
| gee_pipeline.py | EE setup, WDPA geometry, Sentinel composites, tiling and validation (137–584). | No; local inputs bypass it. |
| cause_evidence.py | Change evidence context. | Not in saved forecast artifact list. |
| hansen_diagnostics.py | Compare change against Hansen reference. | Optional; not in paired output list. |
| toa_stratification.py | Early TOA sensitivity analysis. | Full-workflow option, not paired run. |
| esz_boundary.py | Uploaded ESZ validation. | Not applied in saved run; manifest official_esz_mask_applied=false. |
| synthetic_data.py | Offline reproducible sample data. | Synthetic mode/tests only. |
| forecast_data.py | Annual raster and provenance validation. | Used by forecast path. |
| field_exports.py | Historical field export. | Separate from forecast exports. |
| performance.py, run_metadata.py, atomic_io.py | Timings, metadata and atomic publish. | Supporting infrastructure. |
| validation_sampling.py, validation_report.py | Sample design and area-adjusted review. | Not forecast accuracy. |
| forecast_model.py, forecast_uncertainty.py, forecast_experiments.py | Estimators, uncertainty and experimental comparison. | Paired run uses a simple forest branch, no experiments. |
| forecast_embeddings.py, forecast_chips.py, deep_models.py | Optional embeddings and image/deep models. | Their presence does not mean they ran. |
| ml_model.py, temporal_model.py | Historical model and temporal evaluation helpers. | Different workflow. |

Absence of an artifact means not evidenced for this run, not never used anywhere.

---

## 11. Validation, review and honesty

**PLAIN ENGLISH.** A test passing only shows code works on its test case; it does not prove alerts are true on the ground. The saved forecast has no held-out test pair, so treat it as exploratory relative risk.

**TECHNICAL DETAIL.** Full forecast TRAIN pairs and TEST pairs are defined in forecast_features.py:18–22; spatial CV/evaluation is in forecast_pipeline.py:502–620,646–655. Saved manifest says train [[2021,2026]], test [], evaluation cohorts [], pooled {}, temporal_validation unavailable; there is no calibrator. Thus no saved accuracy, AUC or calibrated-probability claim is supported for this paired result.

app.py:817–946 offers reproducible reviewer sampling, label upload and area-adjusted report via validation_sampling.py and validation_report.py. This reviews historical screening; it does not automatically validate future forecast accuracy. Later review should be called “historical screening label precision,” not “forecast accuracy.”

| UI/model statement | Status | Evidence |
|---|---|---|
| 2026–2029 forecast | PARTLY | Scenario TIFF exists; derived from one five-year pair and constant hazard. |
| Probability is calibrated | NOT SUPPORTED for saved pair | No calibration; constant hazard conversion. |
| High risk | SUPPORTED as relative rank | ≥90 percentile, not absolute risk or legal status. |
| Saved pair accuracy | NOT SUPPORTED | Empty test/cohort metrics. |
| Historical candidate | SUPPORTED as label transition | Not independently field verified. |
| Official ESZ applied | MISMATCH if claimed | Manifest false; 5 km proxy used. |
| Tree agreement 96.5% | PARTLY | Formula transforms tree variance; not vote match percentage. |

Weaknesses evidenced by this code/run: only 600 training samples; one time-pair; no test/calibration; map-derived labels; residual spatial dependence risk; proximity features have high impurity importance; model only scores forest surviving to 2026; no official ESZ mask. Ground-truth validation is not in this run.

---

## 12. Custom dashboard and legacy Streamlit app

**What it is.** Custom browser UI browses saved files; legacy Streamlit can start a run after explicit user action.

**PLAIN ENGLISH.** The year selector is populated from catalogued saved runs, not every calendar year. If outputs do not exist for a year pair, it cannot be selected. Opening the local browser UI does not download satellite data.

**Custom UI.** Ten page names are in web_ui/index.html:23–36. web_ui/app.js:142–518 renders:
- Overview: key run stats and map.
- Change screening: historical candidate polygons and raster.
- Satellite explorer: annual/spectral layers.
- Forecast risk map: forecast rank/probability/uncertainty and KPIs.
- Patrol priorities: tier selector, map/table, evidence and export; up to 20 per tier.
- Model insights: saved drivers/importances and model metadata.
- Model validation: saved validation reports (empty for pair).
- Data & methodology: data/feature explanations.
- Pipeline & runs: catalog/run information.
- Downloads: saved artifact list and downloads.

Shared controls: navigation, mobile menu, Presentation view, start/end year select and source status (index.html:17–60). The end years are filtered by chosen start year and available runs (app.js:519–639). Maps are Leaflet; raster_view.py:56–100 nearest-neighbor reprojects saved rasters to map display and caches the PNG. It does not alter downloaded source TIFF.

HTTP routes in web_ui/serve_ui.py:220–274: health, map-config, guide, runs, run details, overview, reports, vector, raster, patrol, evidence, export and download.

Legacy app controls include input source, ESZ upload, dates, spectral thresholds, risk cutoffs, pixel size, transition length, sample count, OSM distance, explicit live download consent, Run, saved-run load, clear/cancel, tabs, reviewer sample/import/report, raster and vector downloads (app.py:509–589,763 onward). forecast_ui.py has map-layer/tier radios, screening compare, forecast tabs and Generate forecast (118–128,247–276,318–418). These controls differ from the saved-output viewer.

---

## 13. Saved runs, performance and reproducibility

**PLAIN ENGLISH.** A manifest is the run receipt. It says what files and settings created the output. REAL means real source data, not proven predictive accuracy.

Forecast folder includes manifest, stage timings, probability/rank TIFF, uncertainty TIFF, patrol GeoJSON, evaluation/metadata JSON and fitted joblib. Historical output has TIFF, GeoJSON and period summary. Annual archive includes yearly rasters, boundary/roads and download manifest. Manifest has hashes; catalog verifies forecast artifact SHA256 before serving (web_ui/catalog.py:158–167). Saved versions are sklearn 1.9.1 and NumPy 2.5.5; seed 42.

| Stage | Seconds | Total share |
|---|---:|---:|
| Validation | 8.170 | 7.923% |
| Sample/features/labels | 13.412 | 13.007% |
| Forest fit | 0.106 | 0.103% |
| Inference | 10.455 | 10.140% |
| Raster writing | 2.627 | 2.547% |
| Zone writing | 65.674 | 63.692% |
| Other | 2.667 | 2.587% |
| Acquisition | 0.000002 | ~0.000002% |
| Total | 103.111 | 100% |

Source: saved forecast stage_timings.json. Near-zero acquisition means data was already local, not that GEE download is instant. Zone stage writes 11,668 features/25.5 MB; finer breakdown is NOT FOUND. Catalog ID depends partly on root path (web_ui/catalog.py:116–132), so moving folders can change it. Exact reproduction also depends on raster bytes, boundaries, OSM snapshot, EE collection updates, libraries and numeric runtime.

---

## 14. Slack integration

**PLAIN ENGLISH.** Slack is optional and disabled by default. Analysis queues local SQLite records; a separate worker sends them. A dry-run previews a message without posting.

slack_integration/README.md:3–16 describes Web API/webhook delivery; Socket Mode is declared for future inbound features. notify.py:17–72 queues finished, patrol, failed, cancelled, stopped, timed-out/stalled and unexpected events. Outbox has deduplication, one-at-a-time claims, a 300-second lease and maximum four attempts (outbox.py:14–32,56–93). Defaults include Asia/Kolkata, no quiet hours, 24-hour dedupe, top-N 10 and coarse privacy (config.py:78–107,140–169). Names only: SLACK_ENABLED, SLACK_BOT_TOKEN, SLACK_ALERTS_CHANNEL, SLACK_PATROL_CHANNEL, SLACK_ERRORS_CHANNEL, webhook variants, SLACK_COORDINATE_PRIVACY, SLACK_ALLOW_EXACT, SLACK_DASHBOARD_BASE_URL, SLACK_QUIET_HOURS, SLACK_TIMEZONE, SLACK_TOP_N, SLACK_DEDUPE_HOURS, SLACK_OUTBOX.

Coarse mode snaps message and attached GPX/KML points to 1 km cells; rank_only removes coordinates; exact requires explicit opt-in (slack_integration/README.md:39–45). Loopback dashboard links are rejected (config.py:32–56). Local dashboard exports stay exact. The implemented phases include setup/dry-run/queue/completed-failed cards/patrol digest. /forest run, status/patrol/compare/help commands and Share to Slack are deferred. Future review wording is historical screening label precision, not forecast accuracy. No real Slack posts were made in this audit.

---

## 15. Tests, CI, tooling and documentation

Tracked tests: test_app_streamlit.py, test_cause_evidence.py, test_deep_models.py, test_field_exports.py, test_forecast.py, test_forecast_chips.py, test_forecast_golden.py, test_forecast_uncertainty.py, test_hansen_diagnostics.py, test_ml_pipeline.py, test_pipeline.py, test_screening.py, test_slack_doctor.py, test_slack_live_runs.py, test_slack_notifications.py, test_slack_secret_guard.py, test_slack_setup.py, test_slack_snapshots.py, test_toa_stratification.py and test_viewer_health.py. Fixtures cover a golden model/raster, live bundle, synthetic runs and Slack messages/files. Files were inspected; tests were not run.

.github/workflows/ci.yml:1–29 uses Python 3.11, requirements, Ruff on three pure modules, Mypy on config/feature policy, pytest -q and synthetic verifier at 20 m. Full ruff check . is broader than CI. Dependencies are in requirements.txt, requirements-deep.txt, slack_integration/requirements.txt, environment.yml and environment-deep.yml.

Documentation roles: README.md and MODEL_CARD.md explain product/model; PERFORMANCE_REPORT.md, PROGRESS.md, SUMMARY.md report progress; docs/CHANGES.md and CHANGELOG.md list changes; LOCAL_DATA_SETUP.md explains archive; PIPELINE_DEEP_DIVE.md/MODEL_CATALOG.md/MODEL_SOURCES.md explain model logic; baseline/improve_accuracy/improve_baseline/accuracy_experiments/improve_speed/deep_model_comparison are research notes; SLACK_GO_LIVE.md and slack README cover delivery; VALIDATION_REVIEW_GUIDE.md covers reviewer work; evaluation_summary.md summarizes interpretation; web_ui README/DATA_SOURCES/FEATURE_INVENTORY/FEATURE_MAPPING/VERIFICATION_REPORT document viewer and evidence; T1_INITIAL_RUFF_ERRORS.md is lint history; tests/fixtures/slack/README.md explains fixtures.

**MISMATCH.** README and MODEL_CARD discuss full workflow evaluation/calibration. The saved pair has no test metrics or calibration. General docs may still describe other branches; a complete sentence-by-sentence stale audit is NOT FOUND.

---

## 16. How to run everything

Commands below were inspected but not executed because this was a read-only task. Use new empty output directories.

**Windows setup** (README.md:59–77 recommends Conda for native GIS libraries):
    Set-Location 'D:\MINI PROJECT'
    conda env create -f .\environment.yml
    conda activate satellite-change-screening

**GEE authentication** requires an enabled GEE Cloud project. Use the installed earthengine CLI and set GEE_PROJECT_ID in the current shell. Never paste a credential into a command.

**Archive plan, no network call:**
    $env:GEE_PROJECT_ID = 'YOUR_CLOUD_PROJECT_ID'
    .\.venv\Scripts\python.exe -B .\scripts\real_archive\download_bannerghatta_data.py --project $env:GEE_PROJECT_ID --data-dir .\data\bannerghatta_local --years 2021-2026 --buffer-km 5 --dry-run
Remove --dry-run to actually download. Prerequisites are auth, project access, source boundary, network and disk. It refuses unsupported years; current script only permits 2021–2026 (lines 436–468). Runtime depends on GEE/network; there is no guaranteed duration.

**Local historical screen:**
    .\.venv\Scripts\python.exe -B .\forecast_pipeline.py --mode local --data-dir .\data\bannerghatta_local\real_2021_2026 --screen --screen-start-date 2021 --screen-end-date 2026 --output .\outputs\my-screen-2021-2026
Needs both years and an empty output directory; writes TIFF, polygons and summary (forecast_pipeline.py:760–825).

**Paired local forecast:**
    .\.venv\Scripts\python.exe -B .\forecast_pipeline.py --mode local --data-dir .\data\bannerghatta_local\real_2021_2026 --forecast-base-year 2026 --samples 600 --spacing-m 30 --fast --n-jobs 2 --output .\outputs\my-forecast-2026-2029
The similar saved run took 103.111 s. Do not re-use a completed output folder.

**Full annual forecast:** requires full compatible 2016–2026 data because TRAIN/TEST cohorts are forecast_features.py:18–22. Current real-archive script only allows 2021–2026 (scripts/real_archive/download_bannerghatta_data.py:458–460). If you already have a complete archive, CLI shape:
    .\.venv\Scripts\python.exe -B .\forecast_pipeline.py --mode local --data-dir 'PATH_TO_COMPLETE_2016_2026_ARCHIVE' --samples 5000 --spacing-m 30 --output .\outputs\my-full-forecast
This is not verified against a current 2016–2026 archive and will fail if it lacks years.

**Custom dashboard:**
    .\.venv\Scripts\python.exe -B .\web_ui\serve_ui.py --output .\outputs\archive-screening-2021-2026 --output .\outputs\local-archive-20261206-073936 --port 8765
Browse to the printed local URL. Server binds 127.0.0.1 (serve_ui.py:292–310). Legacy UI:
    .\.venv\Scripts\python.exe -m streamlit run .\app.py
Live analysis additionally needs EE auth, project ID and explicit user consent in the UI.

**Checks/Slack preview:**
    .\.venv\Scripts\python.exe -m pytest -q
    .\.venv\Scripts\ruff.exe check .
    .\.venv\Scripts\mypy.exe --ignore-missing-imports config.py feature_policy.py
    .\.venv\Scripts\python.exe -B .\verify_pipeline.py --mode synthetic --scale 20 --output .\outputs\verify-synthetic
    .\.venv\Scripts\python.exe -m slack_integration notify .\outputs\local-archive-20261206-073936\forecast-2026-2029 --dry-run
CI’s Ruff/Mypy targets are narrower than ruff check . (ci.yml:22–29). Slack dry-run does not post. Nothing above was run.

## 17. Inventory of discovered runs

**Method.** Read-only import of web_ui.catalog.Catalog using actual roots .cache, outputs and work returned 24 runs and 0 malformed-run issues. Completion marker is the metadata file accepted by catalog: period_summary.json, forecast_manifest.json or run_config.json. Rules: web_ui/catalog.py:257–325.

**Creation date.** The run JSONs inspected did not contain created_utc/created_at/timestamp, so creation date is NOT RECORDED for these rows. Do not substitute folder names or file modification timestamps. Every listed completion marker exists. Archive rows have summary, raster, polygons and boundary. Work rows have run_config and are catalogued. Historical rows show shared/historical pages; forecast row supports forecast and patrol pages plus shared pages, subject to saved artifacts being present.

| # | Folder | Kind/provenance | Period | Marker present | Dashboard family |
|---:|---|---|---|---|---|
| 1 | outputs/archive-screening-2021-2026/screen-2025-2026 | Historical REAL | 2025–2026 | yes | Historical/shared |
| 2 | outputs/archive-screening-2021-2026/screen-2024-2026 | Historical REAL | 2024–2026 | yes | Historical/shared |
| 3 | outputs/archive-screening-2021-2026/screen-2023-2026 | Historical REAL | 2023–2026 | yes | Historical/shared |
| 4 | outputs/archive-screening-2021-2026/screen-2023-2025 | Historical REAL | 2023–2025 | yes | Historical/shared |
| 5 | outputs/archive-screening-2021-2026/screen-2024-2025 | Historical REAL | 2024–2025 | yes | Historical/shared |
| 6 | outputs/archive-screening-2021-2026/screen-2022-2026 | Historical REAL | 2022–2026 | yes | Historical/shared |
| 7 | outputs/archive-screening-2021-2026/screen-2022-2025 | Historical REAL | 2022–2025 | yes | Historical/shared |
| 8 | outputs/archive-screening-2021-2026/screen-2023-2024 | Historical REAL | 2023–2024 | yes | Historical/shared |
| 9 | outputs/archive-screening-2021-2026/screen-2021-2025 | Historical REAL | 2021–2025 | yes | Historical/shared |
| 10 | outputs/archive-screening-2021-2026/screen-2022-2023 | Historical REAL | 2022–2023 | yes | Historical/shared |
| 11 | outputs/archive-screening-2021-2026/screen-2022-2024 | Historical REAL | 2022–2024 | yes | Historical/shared |
| 12 | outputs/archive-screening-2021-2026/screen-2021-2026 | Historical REAL | 2021–2026 | yes | Historical/shared |
| 13 | outputs/archive-screening-2021-2026/screen-2021-2022 | Historical REAL | 2021–2022 | yes | Historical/shared |
| 14 | outputs/archive-screening-2021-2026/screen-2021-2023 | Historical REAL | 2021–2023 | yes | Historical/shared |
| 15 | outputs/archive-screening-2021-2026/screen-2021-2024 | Historical REAL | 2021–2024 | yes | Historical/shared |
| 16 | outputs/local-archive-20261206-073936/forecast-2026-2029 | Forecast REAL | 2026–2029 | yes | Forecast/shared |
| 17 | work/perf-gee-warm-before | Historical REAL | 2023-12-05–2026-12-04 | yes | Historical/shared |
| 18 | work/perf-gee-full-before | Historical REAL | 2023-12-05–2026-12-04 | yes | Historical/shared |
| 19 | work/perf-gee-new-cache/runs/2a05c972f2cb0acd | Historical REAL | 2023-12-05–2026-12-04 | yes | Historical/shared |
| 20 | work/perf-gee-warm-after | Historical REAL | 2023-12-05–2026-12-04 | yes | Historical/shared |
| 21 | work/perf-gee-full-after | Historical REAL | 2023-12-05–2026-12-04 | yes | Historical/shared |
| 22 | work/perf-gee-synth-after-repeat | Historical SYNTHETIC | 2023-12-05–2026-12-04 | yes | Historical/shared |
| 23 | work/perf-gee-synth-after | Historical SYNTHETIC | 2023-12-05–2026-12-04 | yes | Historical/shared |
| 24 | work/perf-gee-synth-before | Historical SYNTHETIC | 2023-12-05–2026-12-04 | yes | Historical/shared |

**Candidates skipped.**
- outputs/local-archive-20261206-073936/screen-2021-2026 has summary, raster and polygon but no aoi_boundaries.geojson. Archive catalog requires it (catalog.py:289–298).
- outputs/local_runs/8660faac4b096c27/screen-2016-2021 has no aoi_boundaries.geojson and lies outside catalog archive range 2021–2026.
- Other diagnostic folders without a supported run_config/forecast_manifest/period_summary marker are not runs. Catalog prunes input/model/screening/validation/tile/.git/.venv paths and descends only to configured depth (catalog.py:269–280).
- Actual catalog issues count was zero. Malformed markers or missing required files would be counted; these two candidates are intentionally skipped by archive range/boundary checks.

The year selectors reflect this inventory. An unavailable year pair cannot be selected from the custom viewer.

---

## 18. Data sources, licences and attribution

| Source | ID/version | Use | Terms and attribution |
|---|---|---|---|
| Sentinel-2 SR | COPERNICUS/S2_SR_HARMONIZED | Reflectance/index composites | Copernicus Sentinel data are free, full and open under EU terms; preserve Copernicus attribution and review current legal notice. [Copernicus terms](https://dataspace.copernicus.eu/terms-and-conditions). |
| Sentinel-2 TOA | COPERNICUS/S2_HARMONIZED | Optional early fallback | Same Copernicus family; preserve source attribution. |
| Dynamic World | GOOGLE/DYNAMICWORLD/V1 | Land-cover classes/probabilities | CC BY 4.0. Required credit: “This dataset is produced for the Dynamic World Project by Google in partnership with National Geographic Society and the World Resources Institute.” [EE catalog](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1). |
| SRTM | USGS/SRTMGL1_003 | Elevation/slope/aspect; 30 m product | NASA/USGS/JPL-Caltech source; check product citation and terms for redistribution. [EE catalog](https://developers.google.com/earth-engine/datasets/catalog/USGS_SRTMGL1_003). |
| ESA WorldCover | ESA/WorldCover/v100 | Ancillary land cover | Product manual states CC BY 4.0 and gives attribution; cite ESA WorldCover. [Manual](https://esa-worldcover.s3.amazonaws.com/v100/2020/docs/WorldCover_PUM_V1.0.pdf). |
| Hansen forest change | UMD/hansen/global_forest_change_2025_v1_13 | Forest-loss diagnostics | CC BY 4.0; map credit Source: Hansen/UMD/Google/USGS/NASA. [Provider terms](https://storage.googleapis.com/earthenginepartners-hansen/GFC-2025-v1.13/download.html). |
| CHIRPS daily | UCSB-CHG/CHIRPS/DAILY | Rainfall context/anomaly | License is not recorded in repository; VERIFY WITH PROVIDER and cite data paper. |
| NASADEM | NASA/NASADEM_HGT/001 | Elevation auxiliary | License/attribution not recorded; VERIFY WITH PROVIDER. |
| WDPA boundary | WCMC/WDPA/current/polygons | Live park geometry | Terms/attribution not recorded in repo; VERIFY WITH PROVIDER. |
| GatiShakti park boundary | Wildlife sanctuaries/national parks parquet URL in manifest | Offline park boundary | Terms not recorded in repo; VERIFY WITH source steward. |
| OSM roads | Geofabrik extract / Overpass | Patrol distance/context | ODbL; attribution required and share-alike obligations may apply to derived databases. [OSM copyright](https://www.openstreetmap.org/copyright/en?locale=en-GB), [ODbL](https://wiki.openstreetmap.org/wiki/ODbL). |
| Basemap tiles | OSM, Esri, OpenTopoMap; optional CARTO | Browser context only | Follow the individual provider’s attribution and usage conditions; separate from source raster licensing. map-theme.js:3–10. |

IDs and saved data use are in download_bannerghatta_data.py:49–61 and download_manifest.json. The repo records source names, but has no complete machine-readable license registry. “Available in Earth Engine” does not grant universal redistribution rights.

---

## 19. Dashboard security and privacy review

The custom viewer binds to 127.0.0.1, default port 8765, configurable with --port (web_ui/serve_ui.py:292–310); request Host must be localhost or loopback with that port (145–152). API routes include health, map config, guide, run list/details, overview, reports, vector, raster, patrol, evidence, exports and download (220–274). Raster parameters are finite/range validated (256–263); file downloads must be in the approved run download set (272 onward). No POST route or CORS allow-origin is defined. Browser tile requests still go to their external providers.

Run.file resolves and confines requested files within run root (catalog.py:128–132); static serving is allow-listed and vendor Leaflet paths are constrained (serve_ui.py:208–218). Forecast artifacts are digest checked (catalog.py:158–167). JSON reads have a 64 MiB size cap (catalog.py:103–106). Run ID is first 20 characters of SHA256(root path + kind) (catalog.py:124–126); relocating changes it. safe() removes metadata keys matching secrets, project IDs, paths, credentials etc and redacts absolute path strings (catalog.py:84–100).

The vector/patrol routes intentionally return geometry. Local patrol GeoJSON/KML/GPX/PDF include exact coordinates and attributes (priority, area, score, road and boundary distance). This is not anonymized. Slack coarse mode is a separate export pipeline and must not be assumed to protect browser downloads. No secrets were inspected or written into this explanation.

---

## 20. Known defects and their causes

| Reported symptom | Evidence-based finding |
|---|---|
| Years display as 2,021 | components.js number() formats numeric values with en-IN grouping (14–19). The year selector uses strings (app.js:26,32–35); any year sent through number() gets a separator. Render year labels as strings. |
| Patrol map has no zones but legend lists zones | Code fetches real tier-filtered features and has an explicit empty-tier message (app.js:270–280; serve_ui.py:48–60). The legend can exist before data is visible. Exact blank-map report could not be reproduced from source alone; inspect selected run’s /patrol?tier response and browser console. |
| “No rows are available” in Pipeline & runs | Run page reads selected run metadata/reports (app.js:480–494), and paired evaluation legitimately has empty cohorts. Exact reported empty table was not reproducible from code alone. |
| Data acquisition chart is zero | Saved local forecast stage reports 0.000002 s because imagery was already downloaded. It measures that run’s local model path, not GEE archive download. |
| Streamlit/Windows command text remains visible | No source for rendering terminal commands in custom dashboard was found. Could not reproduce; may be stale browser/server bundle or saved artifact. |
| Duplicate overview/change KPIs or map | Both are separate route renderers (app.js:142–160 and 169–182); current code does not append both into one page. Specific duplicate symptom could not be reproduced. |
| Patrol GeoJSON described as 24.9 MB | Current saved file is 25,524,445 bytes =25.52 decimal MB or about 24.34 MiB. It is 11,668 features. A 24.9 display likely refers to another version/rounding; exact source not found. |
| Fixed width on narrow screens | Desktop sidebar is fixed 245 px, but CSS uses 850/620 px breakpoints and collapses compare grid (styles.css:21,31,101–114). A specific viewport overflow was not reproduced. |
| Saved local 2021–2026 screen absent from selector | Confirmed: it lacks aoi_boundaries.geojson. Catalog requires that file (catalog.py:289–298). A complete sibling screen-2021-2026 folder exists in archive-screening-2021-2026. |
| 5 km proxy called official ESZ | Manifest says official_esz_mask_applied=false; live ingestion names fallback analytical_buffer_5km (gee_pipeline.py:194–210). Calling it official would be wrong. |
| Image.unmask: 4 bands, expected 3 or 1 | The provided traceback locates getDownloadURL in gee_pipeline.py download path. Current source has tiled download path (318–367), but current archive files do not reproduce its server-side graph. Historical traceback is confirmed; do not claim current live fix without smoke test. |
| Empty reflectance export bands | Earlier UI screenshot showed empty Sentinel bands; current saved archive passes reflectance health checks for forecast years. The historical error is not evidenced in this present saved archive. |

For issues not reproduced in code, the next safe check is browser devtools and a GET response for the selected run, rather than a new GEE job.

---

## 21. Project history

Recent git log (date/hash/subject). It records code history, not run creation time.

| Date | Commit | Change |
|---|---|---|
| 2026-12-06 | 95e9971 | Slack go-live checklist and repository checks. |
| 2026-12-06 | 2fad614 | Offline/read-only Slack diagnostics. |
| 2026-12-06 | 3bcd05f | Guard Slack credentials in Git, logs and queue state. |
| 2026-12-06 | 4af76c6 | Viewer build health and guarded restart script. |
| 2026-12-06 | 1d79c7b | Test rendered Slack cards and patrol files in dry-run. |
| 2026-12-06 | f78a35e | Document optional PyTorch test skip. |
| 2026-12-06 | d99f4d1 | Rank coarse patrol cells and merge areas. |
| 2026-12-06 | 4d0ce03 | Enforce Slack privacy modes and metric bands. |
| 2026-12-06 | 0ab32de | Persist/reconcile live Slack terminal events. |
| 2026-12-06 | 27a9769 | Queue Slack run cards and coarse patrol digests. |
| 2026-12-06 | f737f9b | Configure optional Slack delivery. |
| 2026-12-03 | 6b07385 | Bound image-chip/deep-model edge cases. |
| 2026-12-03 | 4a0043e | Optional deep-learning smoke coverage. |
| 2026-12-03 | 7d86f2d | Audit pretrained EO model licenses and inputs. |
| 2026-12-03 | eb3a53d | Add optional patch/temporal/fusion models. |
| 2026-12-03 | bf38abf | Add leakage-aware lazy image chips. |
| 2026-12-03 | c686a27 | Document speed and TRAIN-only experiments. |
| 2026-12-03 | 0e81f28 | Verify halving, calibration and refit disclosure. |
| 2026-12-03 | 7d37a0f | Display training provenance, label rule, ratios and predictors. |
| 2026-12-03 | ccfc950 | Compare MAIN/THREE test differences and intervals. |

PROGRESS.md and SUMMARY.md are project status ledgers; docs/CHANGES.md and CHANGELOG.md summarize implementation changes; PERFORMANCE_REPORT.md records the earlier speed investigation. Several docs cover the complete multi-cohort workflow. The saved paired forecast is narrower, so its manifest is authoritative for run behavior. This document did not rewrite history or claim a sentence-by-sentence doc staleness audit.

## 22. Whole-project synthesis

### Master system diagram

    GEE catalog + GEE project/auth
             │ live pipeline
             ├──────────┐
             │          │
    Local archive downloader ─── yearly Sentinel-2 / Dynamic World / terrain / rain / boundary / roads
                                │
                       common 10 m UTM grid
                         ┌──────┴─────────┐
                         │                │
                 Historical screen   Forecast features + endpoint labels
                 TREE → BUILT        2021 → 2026 transition
                         │                │
                 candidate polygons   600 spaced samples → weighted 75-tree RF
                         │                │
                         │        2026 eligible forest scores
                         │        five-to-three year scenario transform
                         │                │
                         └─────── saved GeoTIFF / GeoJSON / JSON / model
                                               │
                            catalog → local HTTP API → Leaflet dashboard
                                               │
                            optional SQLite Slack queue → worker → Slack
                            (coarse coordinates; not enabled by default)

### Coverage matrix: tracked files

The matrix below is generated from git ls-files during this audit. Files are grouped by folder and every tracked path is listed. Section numbers refer to this guide.

| Tracked path | Explained in |
|---|---|
| .env.example | 2, 14, 15, 19 |
| .gitattributes | 2, 14, 15, 19 |
| .github/workflows/ci.yml | 15 |
| .gitignore | 2, 14, 15, 19 |
| .streamlit/config.toml | 2, 14, 15, 19 |
| CHANGELOG.md | 11, 13, 15, 21 |
| MODEL_CARD.md | 11, 13, 15, 21 |
| PERFORMANCE_REPORT.md | 11, 13, 15, 21 |
| PROGRESS.md | 11, 13, 15, 21 |
| README.md | 11, 13, 15, 21 |
| SUMMARY.md | 11, 13, 15, 21 |
| T1_INITIAL_RUFF_ERRORS.md | 11, 13, 15, 21 |
| VALIDATION_REVIEW_GUIDE.md | 11, 15 |
| app.py | 12, 15 |
| atomic_io.py | 10, 13, 15, 16 |
| cause_evidence.py | 3, 4, 10 |
| config.py | 1, 15, 22 |
| core/__init__.py | 10, 13 |
| core/ingest.py | 10, 13 |
| core/live_worker.py | 10, 13 |
| core/model.py | 10, 13 |
| core/pipeline.py | 10, 13 |
| core/screen.py | 10, 13 |
| core/validate.py | 10, 13 |
| deep_models.py | 5–8, 11 |
| docs/CHANGES.md | 13, 15, 21 |
| docs/MODEL_SOURCES.md | 7, 11, 15 |
| docs/SLACK_GO_LIVE.md | 14, 15 |
| docs/accuracy_experiments.md | 7, 11, 15 |
| docs/baseline.md | 7, 11, 15 |
| docs/deep_model_comparison.md | 7, 11, 15 |
| docs/improve_accuracy.md | 7, 11, 15 |
| docs/improve_baseline.md | 7, 11, 15 |
| docs/improve_speed.md | 7, 11, 15 |
| environment-deep.yml | 15, 16 |
| environment.yml | 15, 16 |
| esz_boundary.py | 3, 4, 10 |
| evaluation_summary.md | 11, 13, 15, 21 |
| feature_policy.py | 5–8, 11 |
| field_exports.py | 10, 13, 15, 16 |
| forecast_chips.py | 5–8, 11 |
| forecast_data.py | 5–8, 11 |
| forecast_embeddings.py | 5–8, 11 |
| forecast_experiments.py | 5–8, 11 |
| forecast_exports.py | 1, 15, 22 |
| forecast_features.py | 5–8, 11 |
| forecast_model.py | 5–8, 11 |
| forecast_pipeline.py | 5–8, 11 |
| forecast_ui.py | 12, 15 |
| forecast_uncertainty.py | 5–8, 11 |
| gee_pipeline.py | 3, 10, 16 |
| hansen_diagnostics.py | 3, 4, 10 |
| local_screening.py | 3, 4, 10 |
| ml_model.py | 5–8, 11 |
| model/hansen_diagnostics.csv | 10, 18 |
| model/hansen_diagnostics.json | 10, 18 |
| performance.py | 10, 13, 15, 16 |
| requirements-deep.txt | 15, 16 |
| requirements.txt | 15, 16 |
| run_metadata.py | 10, 13, 15, 16 |
| screening.py | 3, 4, 10 |
| scripts/hooks/pre-commit | 3, 16 |
| scripts/restart_viewer.ps1 | 14, 19 |
| scripts/scan_slack_secrets.py | 14, 19 |
| slack_integration/README.md | 14, 15, 19 |
| slack_integration/__init__.py | 14, 15, 19 |
| slack_integration/__main__.py | 14, 15, 19 |
| slack_integration/client.py | 14, 15, 19 |
| slack_integration/config.py | 14, 15, 19 |
| slack_integration/delivery.py | 14, 15, 19 |
| slack_integration/doctor.py | 14, 15, 19 |
| slack_integration/live_runs.py | 14, 15, 19 |
| slack_integration/manifest.yaml | 14, 15, 19 |
| slack_integration/messages.py | 14, 15, 19 |
| slack_integration/notify.py | 14, 15, 19 |
| slack_integration/outbox.py | 14, 15, 19 |
| slack_integration/requirements.txt | 14, 15, 19 |
| slack_integration/secrets.py | 14, 15, 19 |
| synthetic_data.py | 3, 4, 10 |
| temporal_model.py | 5–8, 11 |
| tests/fixtures/forecast_golden.json | 15, 17 |
| tests/fixtures/forecast_golden_raster.npz | 15, 17 |
| tests/fixtures/real_live_bundle/aoi_boundaries.geojson | 15, 17 |
| tests/fixtures/real_live_bundle/aoi_stack.tif | 15, 17 |
| tests/fixtures/real_live_bundle/fixture_metadata.json | 15, 17 |
| tests/fixtures/real_live_bundle/osm_roads.geojson | 15, 17 |
| tests/fixtures/real_live_bundle/rainfall_context.json | 15, 17 |
| tests/fixtures/slack/README.md | 15, 17 |
| tests/fixtures/slack/cancellation.json | 15, 17 |
| tests/fixtures/slack/failure.json | 15, 17 |
| tests/fixtures/slack/forecast_completion.json | 15, 17 |
| tests/fixtures/slack/historical_completion.json | 15, 17 |
| tests/fixtures/slack/no_dashboard.json | 15, 17 |
| tests/fixtures/slack/patrol_coarse.json | 15, 17 |
| tests/fixtures/slack/patrol_exact.json | 15, 17 |
| tests/fixtures/slack/patrol_rank_only.json | 15, 17 |
| tests/fixtures/slack/source/forecast/forecast_manifest.json | 15, 17 |
| tests/fixtures/slack/source/forecast/forecast_patrol_zones.geojson | 15, 17 |
| tests/fixtures/slack/source/forecast/stage_timings.json | 15, 17 |
| tests/fixtures/slack/source/historical/period_summary.json | 15, 17 |
| tests/fixtures/slack/source/synthetic_patrol/forecast_manifest.json | 15, 17 |
| tests/fixtures/slack/source/synthetic_patrol/forecast_patrol_zones.geojson | 15, 17 |
| tests/fixtures/slack/stopped.json | 15, 17 |
| tests/fixtures/slack/timeout.json | 15, 17 |
| tests/fixtures/slack/unexpected.json | 15, 17 |
| tests/fixtures/slack_forecast_payload.json | 15, 17 |
| tests/test_app_streamlit.py | 7, 11, 15 |
| tests/test_cause_evidence.py | 10, 15 |
| tests/test_deep_models.py | 7, 11, 15 |
| tests/test_field_exports.py | 10, 15 |
| tests/test_forecast.py | 7, 11, 15 |
| tests/test_forecast_chips.py | 7, 11, 15 |
| tests/test_forecast_golden.py | 7, 11, 15 |
| tests/test_forecast_uncertainty.py | 7, 11, 15 |
| tests/test_hansen_diagnostics.py | 10, 15 |
| tests/test_ml_pipeline.py | 7, 11, 15 |
| tests/test_pipeline.py | 10, 15 |
| tests/test_screening.py | 10, 15 |
| tests/test_slack_doctor.py | 14, 15 |
| tests/test_slack_live_runs.py | 14, 15 |
| tests/test_slack_notifications.py | 14, 15 |
| tests/test_slack_secret_guard.py | 14, 15 |
| tests/test_slack_setup.py | 14, 15 |
| tests/test_slack_snapshots.py | 14, 15 |
| tests/test_toa_stratification.py | 10, 15 |
| tests/test_viewer_health.py | 10, 15 |
| toa_stratification.py | 3, 4, 10 |
| validation_report.py | 11, 15 |
| validation_sampling.py | 11, 15 |
| verify_pipeline.py | 10, 13, 15, 16 |
| web_ui/catalog.py | 12, 13, 19 |
| web_ui/raster_view.py | 12, 13, 19 |
| web_ui/serve_ui.py | 12, 13, 19 |

**Tracked-file total:** 133 files reported by git ls-files before this guide was created. The document itself may be untracked because the prompt asked for a new file.

### Coverage matrix: full directory walk

The directory walk used Get-ChildItem -Recurse -Directory -Force, excluding .venv, .git, __pycache__, .mypy_cache, .pytest_cache, .ruff_cache and node_modules. It found 292 folders after this guide's folder was created; the pre-write repository walk counted 291. The following list is generated from that exact walk; each folder is assigned its functional explanation section. Tracked status belongs to files and is given in the prior table; folders may contain tracked, ignored and generated files.

| Directory | Role / section |
|---|---|
| .cache | Local queue/cache; Sections 13, 14 |
| .cache\slack | Local queue/cache; Sections 13, 14 |
| .github | CI; Section 15 |
| .github\workflows | CI; Section 15 |
| .streamlit | Legacy app config; Section 12 |
| cache | Local cache; Section 13 |
| core | Pipeline orchestration; Section 10 |
| data | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\.tiles | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\.tiles\571397dd41a8c4676f40fe01605ab081b97b530653aa650b10084dea0ecb3cce | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\.tiles\571397dd41a8c4676f40fe01605ab081b97b530653aa650b10084dea0ecb3cce\2016 | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\.tiles\571397dd41a8c4676f40fe01605ab081b97b530653aa650b10084dea0ecb3cce\2017 | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\.tiles\571397dd41a8c4676f40fe01605ab081b97b530653aa650b10084dea0ecb3cce\2021 | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\.tiles\571397dd41a8c4676f40fe01605ab081b97b530653aa650b10084dea0ecb3cce\2026 | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\.tiles\571397dd41a8c4676f40fe01605ab081b97b530653aa650b10084dea0ecb3cce\static | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\forecast_annual | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\real_2021_2026 | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\real_2021_2026\.osm_source | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\real_2021_2026\.tiles | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\real_2021_2026\.tiles\abaff517e51ddc96d49451b1c06207596bfdabac34a6dd16e986a128d307d17d | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\real_2021_2026\.tiles\abaff517e51ddc96d49451b1c06207596bfdabac34a6dd16e986a128d307d17d\2022 | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\real_2021_2026\.tiles\abaff517e51ddc96d49451b1c06207596bfdabac34a6dd16e986a128d307d17d\2023 | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\real_2021_2026\.tiles\abaff517e51ddc96d49451b1c06207596bfdabac34a6dd16e986a128d307d17d\2024 | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\real_2021_2026\.tiles\abaff517e51ddc96d49451b1c06207596bfdabac34a6dd16e986a128d307d17d\2025 | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\real_2021_2026\.tiles\abaff517e51ddc96d49451b1c06207596bfdabac34a6dd16e986a128d307d17d\static | Annual products and cache; Sections 3, 13 |
| data\bannerghatta_local\real_2021_2026\forecast_annual | Annual products and cache; Sections 3, 13 |
| docs | Project documentation; Sections 11, 15, 21 |
| docs\explainer | Project documentation; Sections 11, 15, 21 |
| model | Diagnostics; Section 10 |
| outputs | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2021-2022 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2021-2023 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2021-2024 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2021-2025 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2021-2026 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2022-2023 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2022-2024 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2022-2025 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2022-2026 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2023-2024 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2023-2025 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2023-2026 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2024-2025 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2024-2026 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\archive-screening-2021-2026\screen-2025-2026 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\local_runs | Saved historical/forecast runs; Sections 13, 17 |
| outputs\local_runs\8660faac4b096c27 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\local_runs\8660faac4b096c27\screen-2016-2021 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\local-archive-20261206-073936 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\local-archive-20261206-073936\forecast-2026-2029 | Saved historical/forecast runs; Sections 13, 17 |
| outputs\local-archive-20261206-073936\forecast-2026-2029\model | Saved historical/forecast runs; Sections 13, 17 |
| outputs\local-archive-20261206-073936\screen-2021-2026 | Saved historical/forecast runs; Sections 13, 17 |
| scripts | Commands and archive downloader; Sections 3, 16 |
| scripts\hooks | Commands and archive downloader; Sections 3, 16 |
| scripts\real_archive | Commands and archive downloader; Sections 3, 16 |
| slack_integration | Slack integration; Sections 14, 19 |
| tests | Test fixtures and tests; Section 15 |
| tests\fixtures | Test fixtures and tests; Section 15 |
| tests\fixtures\real_live_bundle | Test fixtures and tests; Section 15 |
| tests\fixtures\slack | Test fixtures and tests; Section 15 |
| tests\fixtures\slack\source | Test fixtures and tests; Section 15 |
| tests\fixtures\slack\source\forecast | Test fixtures and tests; Section 15 |
| tests\fixtures\slack\source\historical | Test fixtures and tests; Section 15 |
| tests\fixtures\slack\source\synthetic_patrol | Test fixtures and tests; Section 15 |
| tmp | Temporary work area; Sections 1, 13 |
| web_ui | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\assets | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\assets\vendor | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\assets\vendor\leaflet | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\assets\vendor\leaflet\images | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\matplotlib | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\bin | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\greenlet | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\greenlet-3.5.6.dist-info | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\greenlet-3.5.6.dist-info\licenses | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\greenlet\platform | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\greenlet\tests | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\include | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\include\site | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\include\site\python3.14 | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\include\site\python3.14\greenlet | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright-1.65.3.dist-info | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright-1.65.3.dist-info\licenses | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\_impl | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\_impl\__pyinstaller | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\_impl\isomorphic | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\_impl\protocol | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\_impl\utils | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\async_api | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\bin | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\entry | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\server | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\server\chromium | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\server\electron | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\tools | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\tools\cli-client | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\tools\dashboard | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\tools\skills | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\tools\skills\playwright-cli | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\tools\skills\playwright-cli\references | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\tools\skills\playwright-component-testing | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\tools\skills\playwright-component-testing\references | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\tools\skills\playwright-trace | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\tools\utils | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\vite | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\vite\dashboard | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\vite\dashboard\assets | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\vite\htmlReport | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\vite\recorder | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\vite\recorder\assets | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\vite\traceViewer | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\lib\vite\traceViewer\assets | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\driver\package\types | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\generated\testdeps\playwright\sync_api | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| web_ui\tests | Viewer source, assets and generated browser dependencies; Sections 12, 19, 20 |
| work | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04 | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2016 | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2016\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2017 | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2017\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2018 | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2018\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2019 | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2019\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2020 | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2020\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2021 | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2021\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2022 | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2022\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2023 | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2023\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2024 | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2024\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2025 | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2025\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2026 | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\annual_composites\2026\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\data_quality_export | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\data_quality_export\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_live_verify_2023-12-05_2026-12-04\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_unmask_diag_run | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_unmask_diag_run\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_unmask_diag_run2 | Diagnostics/performance runs; Sections 13, 17 |
| work\ee_unmask_diag_run2\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\gee_boundary_probe | Diagnostics/performance runs; Sections 13, 17 |
| work\gee_diag | Diagnostics/performance runs; Sections 13, 17 |
| work\gee_full_probe | Diagnostics/performance runs; Sections 13, 17 |
| work\gee_full_probe\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\live_fixed_probe | Diagnostics/performance runs; Sections 13, 17 |
| work\live_fixed_probe\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\live_retry | Diagnostics/performance runs; Sections 13, 17 |
| work\live_retry\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\live_tile_test | Diagnostics/performance runs; Sections 13, 17 |
| work\live_tile_test2 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-app-failure-cache | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-app-failure-cache\runs | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-app-failure-cache\runs\2a05c972f2cb0acd | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-app-failure-cache\runs\2a05c972f2cb0acd\input | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\cause_evidence | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2016 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2016\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2017 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2017\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2018 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2018\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2019 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2019\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2020 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2020\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2021 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2021\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2022 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2022\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2023 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2023\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2024 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2024\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2025 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2025\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2026 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\annual_composites\2026\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\data_quality_export | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\data_quality_export\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\input\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\model | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-after\screening | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\cause_evidence | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2016 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2016\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2017 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2017\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2018 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2018\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2019 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2019\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2020 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2020\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2021 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2021\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2022 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2022\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2023 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2023\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2024 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2024\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2025 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2025\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2026 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\annual_composites\2026\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\data_quality_export | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\data_quality_export\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\input\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\model | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-full-before\screening | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-hansen-after | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-new-cache | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-new-cache\gee-products | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-new-cache\gee-products\cf47dcf7bfa35b28d7c6bfae | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-new-cache\gee-products\cf47dcf7bfa35b28d7c6bfae\annual_composites | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-new-cache\runs | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-new-cache\runs\2a05c972f2cb0acd | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-new-cache\runs\2a05c972f2cb0acd\cause_evidence | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-new-cache\runs\2a05c972f2cb0acd\input | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-new-cache\runs\2a05c972f2cb0acd\input\annual_composites | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-new-cache\runs\2a05c972f2cb0acd\model | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-new-cache\runs\2a05c972f2cb0acd\screening | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-new-cache\runs\df618cb857bafc3f | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-small-after | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-small-after\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-small-before | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-small-before\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-after | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-after-repeat | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-after-repeat\cause_evidence | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-after-repeat\input | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-after-repeat\input\annual_composites | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-after-repeat\model | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-after-repeat\screening | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-after\cause_evidence | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-after\input | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-after\input\annual_composites | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-after\model | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-after\screening | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-before | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-before\cause_evidence | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-before\input | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-before\input\annual_composites | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-before\model | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-synth-before\screening | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-after | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-after\cause_evidence | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-after\input | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-after\input\annual_composites | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-after\model | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-after\screening | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\cause_evidence | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\input | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\input\annual_composites | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\input\annual_composites\2016 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\input\annual_composites\2017 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\input\annual_composites\2018 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\input\annual_composites\2019 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\input\annual_composites\2020 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\input\annual_composites\2021 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\input\annual_composites\2022 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\input\annual_composites\2023 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\input\annual_composites\2024 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\input\annual_composites\2025 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\input\annual_composites\2026 | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\model | Diagnostics/performance runs; Sections 13, 17 |
| work\perf-gee-warm-before\screening | Diagnostics/performance runs; Sections 13, 17 |
| work\smoke-gee-10648 | Diagnostics/performance runs; Sections 13, 17 |
| work\smoke-gee-10648\ee_tiles | Diagnostics/performance runs; Sections 13, 17 |
| work\viewer | Diagnostics/performance runs; Sections 13, 17 |
| **Directory total: 292** | Exact directory count from this walk |

### Tracked, ignored and generated status

At audit, git ls-files returned 133 tracked paths and git status showed pre-existing edits and untracked material, which were preserved. Ignored path inventory was about 29,106 entries, dominated by .venv (26,202), data (1,174), work (1,139), web_ui generated/vendor (476), Python/cache files and local outputs. Non-ignored untracked paths included outputs/, local downloader scripts, viewer files/assets/tests, and existing documentation. Only docs/explainer/PROJECT_EXPLAINED.md was created for this request. .env is ignored; its contents were not read.

Bulk data is grouped by folders rather than one row per tile: data/bannerghatta_local/real_2021_2026 includes 1,138 files and 7,455,552,369 bytes; outputs contains 15 historical archive runs plus local runs; work holds previous probes and performance comparisons; web_ui/generated contains copied/generated test dependencies. Hidden .tiles and .osm_source folders are cache/provenance data, not application source.

### Glossary

- **AOI:** Area of interest used for clipping and analysis.
- **Argmax:** Class with the largest averaged probability.
- **Band:** One raster measurement layer.
- **BSI:** Bare Soil Index, a spectral surface index.
- **Built class:** Dynamic World land-cover label for built surfaces.
- **Calibration:** Adjusting model scores so they better match observed frequencies; absent from paired saved run.
- **Candidate:** A pixel/polygon flagged for review, not a confirmed event.
- **CHIRPS:** Rainfall dataset named in the project manifest.
- **Cloud mask:** Rule that removes cloud/shadow/invalid observations.
- **Composite:** Summary image made from multiple observations.
- **CRS:** Coordinate reference system.
- **d_boundary:** Distance to the analysis boundary in metres.
- **d_built:** Distance to a mapped built pixel.
- **d_edge:** Distance to known non-tree cover.
- **Dynamic World:** Satellite-derived land-cover class/probability dataset.
- **Earth Engine:** Google’s geospatial data processing platform.
- **Eligible pixel:** Pixel passing the mask, feature-quality and land-cover rules for a specific task.
- **ESZ:** Eco-Sensitive Zone; an official legal boundary only when sourced/validated as such.
- **Feature/predictor:** Input variable supplied to a model.
- **GeoJSON:** JSON format for geographic vector features.
- **GeoTIFF:** Raster data file with spatial coordinates and metadata.
- **Grid:** Aligned matrix of pixels.
- **Hansen:** Global Forest Change dataset used for comparisons.
- **Hazard:** Annual probability/rate assumption used to convert horizons.
- **Impurity importance:** Random Forest measure of split contribution; not causality.
- **Inference:** Applying a fitted model to new/current pixels.
- **Label:** Observed target class used for training/evaluation.
- **Mask:** Boolean area/pixel validity layer.
- **Mean probability:** Average of class probabilities across observations or trees, depending on stage.
- **Modal label:** Most frequent categorical class over observations.
- **NDVI:** (NIR−Red)/(NIR+Red), vegetation greenness index.
- **NDBI:** (SWIR1−NIR)/(SWIR1+NIR), built-up index used by spectral screen.
- **NBR:** (NIR−SWIR2)/(NIR+SWIR2), vegetation/burn-sensitive index.
- **Nodata:** Marker for missing or excluded raster values.
- **OSM:** OpenStreetMap road/map data.
- **Percentile rank:** Relative position among a scored set; not an absolute probability.
- **Pixel:** Smallest raster cell, 10 m ×10 m in this archive.
- **Polygonization:** Turning connected raster cells into vector boundaries.
- **Provenance:** Source designation such as REAL or SYNTHETIC.
- **Random Forest:** Ensemble of decision trees whose class probabilities are averaged.
- **Raster:** Grid of spatially located measurements.
- **Reflectance:** Fraction of incoming light reflected by a surface.
- **SCL:** Sentinel-2 Scene Classification Layer used for cloud/quality masking.
- **Sentinel-2:** Optical satellite imagery mission.
- **Spatial thinning:** Keep sample locations spaced apart to reduce clustering.
- **Standing forest:** Eligible pixels labeled TREE at forecast anchor year.
- **TOA:** Top-of-atmosphere reflectance product.
- **UTM 43N / EPSG:32643:** Projected metre-based coordinate system for Bannerghatta.
- **Validation:** Testing against data not used to fit the model.
- **Variance:** Spread of per-tree probability estimates.
- **Vector:** Geographic points/lines/polygons.
- **WDPA:** World Database on Protected Areas.
- **Zone:** Grouped high-ranked pixels for field review.

### MISMATCH register

Count below is unique register rows, not every mention.

| ID | Mismatch | Evidence |
|---|---|---|
| M1 | Describing the 5 km proxy as official ESZ | Code fallback is analytical_buffer_5km and saved manifest official_esz_mask_applied=false; see Section 2 and gee_pipeline.py:194–210. |
| M2 | Describing paired forecast probability as calibrated | Saved branch applies constant-hazard transformation, no calibrator; forecast_pipeline.py:378–389. |
| M3 | Describing 96.5% as literal tree-vote agreement | Code averages 1−2√variance; forecast_pipeline.py:437. |
| M4 | Treating historical modal transition positives and forecast argmax positives as the same label universe | Distinct paths; local_screening.py:82–85 versus forecast_features.py:251–272. |
| M5 | Reading full-workflow evaluation claims as results from the saved pair | Full workflow has TEST cohorts; paired manifest has test=[] and no metrics. |
| M6 | Treating “real satellite data” as independent ground truth | Provenance indicates source class, not field validation; saved manifest/evaluation. |

### NOT FOUND register

Count is unique unresolved evidence items, grouping related absent counters where specified.

| ID | Missing evidence |
|---|---|
| N1 | Per-filter counts between anchor eligibility and the saved cohort count 1,483,734. |
| N2 | Pixelwise overlap/reconciliation from 149,472 historical changes to 5,386 forecast positives. |
| N3 | Independent held-out accuracy/calibration metrics for saved paired forecast. |
| N4 | A named real-pixel p5 and corresponding transformed p3 worked example in saved JSON. |
| N5 | Subtimings splitting the 65.674 s zone stage into geometry, dissolve and serialization. |
| N6 | Saved-run created timestamps for the 24 catalogued runs. |
| N7 | Repository-recorded license text for CHIRPS, NASADEM, WDPA and GatiShakti boundary provider. |
| N8 | Sentence-by-sentence stale-status audit for every documentation sentence. |
| N9 | Reproduction of reported browser-only defects without the exact browser build/state; includes blank patrol map, empty run rows, leftover terminal text, duplicated view and narrow-screen symptom. |
| N10 | Current live GEE server-side image graph explaining the historical four-band unmask traceback; saved local archive cannot reproduce that graph. |

### 30 difficult judge questions and direct answers

1. **Is the map a legal encroachment map?** No. It is satellite screening and relative prioritization; field/official verification is needed (forecast_pipeline.py:94, forecast disclaimer).
2. **What exact forecast was saved?** REAL 2026–2029 inference using paired_snapshot_rf (manifest).
3. **What was its training pair?** 2021 features and 2026 endpoint labels.
4. **How many positive labels?** 5,386 of 1,483,734 observed eligible pixels.
5. **How many training rows?** 600, including 300 positives in this run.
6. **Why equal positive/negative?** Spatial thinning balanced the sample; weights population_count/sample_count restore class representation in weighted fitting.
7. **How many trees?** 75, depth 12, minimum leaf 4, sqrt features.
8. **Was there a held-out test?** No, test is empty in manifest.
9. **Can you report accuracy?** Not for this saved paired run.
10. **What does a 90th percentile mean?** Higher than about 90% of eligible pixel scores in this run, not a 90% chance of conversion.
11. **How is 3-year probability calculated?** 1−(1−p5)^(3/5) under constant annual hazard.
12. **Is this calibrated?** No calibration is recorded for paired model.
13. **What does uncertainty measure?** Variance across tree-level five-year probabilities.
14. **What is tree agreement?** Mean transformed variance proxy, not percent vote agreement.
15. **What does d_edge mean?** Distance to known non-tree land-cover pixels, not just official forest edge.
16. **Is road distance a model feature?** No for paired feature tuple; it is used in patrol properties.
17. **What class change does historic screen count?** Modal Dynamic World TREE to BUILT with both labels observed.
18. **Does screen remove tiny patches?** Archive modal screen has no minimum patch filter; separate spectral pipeline does.
19. **How many historical patches?** 6,720 over 2021–2026.
20. **Why positive counts differ?** Different population restrictions and label aggregation; exact overlap not saved.
21. **Is the buffer official ESZ?** No; official mask false and buffer is analytical proxy.
22. **Why is acquisition almost zero in timings?** Inputs were already on disk before the saved forecast run.
23. **What stage was slowest?** Zone writing, 65.674 s or 63.692%.
24. **Why does patrol GeoJSON look large?** It contains 11,668 polygons and per-zone properties.
25. **Why only 20 zones in UI?** The endpoint/UI caps display per tier; the full GeoJSON is larger.
26. **Do local downloads hide exact coordinates?** No. Only Slack coarse mode snaps Slack exports to 1 km cells.
27. **What do REAL and SYNTHETIC mean?** Data provenance tags, not accuracy grades.
28. **Can the browser viewer download GEE data?** No, it reads saved runs; Streamlit/live pipeline is separate.
29. **What validates historical screen precision?** Independent reviewer labels and area-adjusted sampling/report, not this forecast manifest.
30. **What is the most important next validation?** Blind, spatially sampled independent reference labels for held-out periods, plus separate probability calibration and official boundary confirmation.

### Two-minute plain-English explanation

Bannerghatta Forest Monitor helps people inspect possible land-cover change around the park. It compares satellite-derived land-cover maps and highlights places that changed from trees to built land. A second part looks at pixels still marked as forest in 2026 and ranks them by similarity to the places that changed during 2021–2026. It groups high-ranked pixels into patrol review areas and saves maps and exports.

The current forecast used 600 spatially separated training pixels and 75 Random Forest trees. It converts a five-year transition into a three-year scenario using a constant annual-rate assumption. That is a way to prioritize inspection, not proof of future construction. The saved forecast has no separate test period or calibration, so we cannot quote a true accuracy score. Its study-area edge is a 5 km proxy because an official ESZ mask was not applied. Field observation and official boundary data are still needed before any enforcement decision.

### Five-minute technical explanation

The archive is a 10 m north-up EPSG:32643 raster grid. Annual Sentinel-2 reflectance and Dynamic World labels share the same grid, with terrain, prior-year rainfall, boundaries and OSM roads stored alongside. The archive downloader records provenance, source identifiers, year scene counts and band health in a manifest. Cloud/invalid pixels are masked; the live path uses Sentinel-2 SCL classes and an adaptive 31/61/91-day observation window.

Historical screening reads start/end NDVI and NDBI and two land-cover labels in blocks. A cell is observed when both labels are known; the candidate rule is modal TREE at the start and BUILT at the end. It polygonizes every connected hit without applying the 0.25 ha filter from the separate spectral screening implementation. The saved 2021–2026 screen flags 149,472 cells, 1,494.72 ha, across 6,720 polygons.

The saved forecast branch differs from the full temporal evaluation design. It uses the 2021 January–April snapshot and the 2026 observed endpoint. It retains valid 2021 standing TREE pixels with a usable endpoint label; 1,483,734 are observed and 5,386 are positive. Deterministic 30 m thinning produces 600 rows, balanced 300/300, then applies class population-to-sample weights. A 75-tree Random Forest with depth 12 and minimum leaf size 4 is fitted.

For 2026 forest pixels, the model predicts five-year conversion probability. The code maps it to three years as 1−(1−p5)^(3/5), assuming constant yearly hazard, and calculates a percentile among all eligible forest pixels. It writes probability, rank and tree variance rasters. Percentile ≥90 is High Risk; 80–90 is Medium. The current saved output covers 18,949.57 ha and marks 1,892.39 ha in the top percentile. It created 11,668 patrol features. The saved model has no TEST cohorts or calibration; therefore those ranks are not validated probabilities.

The dashboard reads and sanitizes saved manifests, verifies forecast hashes, renders raster previews, serves vectors, and supports downloads. It binds to loopback. Slack is optional, disabled by default, and uses a separate SQLite queue/worker; coarse mode rounds Slack points to a 1 km grid. Local exports remain exact-coordinate files.

### What the model can and cannot claim

**Can claim:** The current run computed a reproducible relative ranking from its saved imagery, feature definitions, 2021–2026 training labels and Random Forest settings. The top percentile cells are places the fitted model ranked higher than most eligible standing forest cells in this map. The ranking and source products can support prioritizing field checks.

**Cannot claim:** It cannot claim an individual pixel will be built by 2029; the p3 score is an uncalibrated constant-hazard scenario transformation. It cannot claim accuracy, precision, recall or calibration for this paired saved run because no independent test cohort was saved. It cannot call every candidate a confirmed encroachment, infer legal status, attribute cause, or treat the 5 km buffer as the official ESZ. Impurity importance does not establish causal drivers. A field or independently labeled reference study is required for those claims.

### Ten highest-priority weaknesses

1. No independent held-out evaluation for saved pair (manifest test=[]).
2. Only one 2021→2026 transition trains the paired forest.
3. Only 600 training samples.
4. Map-derived Dynamic World labels can be wrong or mixed.
5. Constant-hazard conversion is an unvalidated horizon assumption.
6. Scenario probability is not calibrated in this run.
7. Model scores only pixels still classified as forest in 2026, creating survivor/selection shift.
8. Proximity to built/non-tree cover dominates feature importance; spatial transfer needs testing.
9. Official ESZ mask was not applied.
10. Patrol zones are large and numerous; field confirmation is needed, and local exports expose exact coordinates.

**Verification commands for key values (read-only):**

    Set-Location 'D:\MINI PROJECT'
    .\.venv\Scripts\python.exe -B -c "import json,pathlib; p=pathlib.Path('outputs/local-archive-20261206-073936/forecast-2026-2029'); m=json.loads((p/'forecast_manifest.json').read_text()); e=json.loads((p/'model/forecast_evaluation.json').read_text()); print('train',m['train'],'test',m['test'],'inference',m['inference']); print('stats',m['stats']); print('cohort',e['training_cohorts'])"
    .\.venv\Scripts\python.exe -B -c "import json,pathlib; p=pathlib.Path('outputs/archive-screening-2021-2026/screen-2021-2026/period_summary.json'); print(json.loads(p.read_text()))"
    .\.venv\Scripts\python.exe -B -c "import json,pathlib; p=pathlib.Path('outputs/local-archive-20261206-073936/forecast-2026-2029/stage_timings.json'); print(json.dumps(json.loads(p.read_text()),indent=2))"
    .\.venv\Scripts\python.exe -B -c "from web_ui.catalog import Catalog,ROOT; c=Catalog((ROOT/'.cache',ROOT/'outputs',ROOT/'work')); r,i=c.discover(); print('runs',len(r),'issues',i)"

### Audit scope and remaining incompleteness

All 22 requested section headings are present. The audit was read-only except for this file. Tests, training, Earth Engine calls and Slack delivery were intentionally not run. The requested exhaustive UI-by-widget computation inventory is summarized by page rather than every individual DOM element; the glossary defines core project terms rather than every ordinary word in interface copy. These are the limits of this document; see Section 12 for page behavior and Section 22 coverage matrix.


