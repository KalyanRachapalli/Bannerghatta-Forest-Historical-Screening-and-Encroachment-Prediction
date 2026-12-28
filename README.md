# Satellite-Based Forest Encroachment Screening & Relative Susceptibility Rank Mapping for Bannerghatta National Park

**Part 1** of this Python application screens paired Sentinel-2 dry-season composites for **Vegetation Loss / Land-Cover Change** and produces a **relative susceptibility rank** map. Its spatial model ranks screening-flagged change better than random under spatial cross-validation, measured against labels created by the screening rules. It is decision support, not a legal determination or validated future forecast.

For the SEPM CCA demo, see the [offline tests, Slack setup and model summary](SEPM_CCA.md).

## What Part 1 produces

- `aoi_stack.tif`: aligned 8-band float32 EPSG:32643 raster stack.
- `aoi_boundaries.geojson`: park boundary plus the **5 km Analytical Buffer (ESZ Proxy)**.
- `osm_roads.geojson`: cached OSM road geometries padded beyond the analysis extent.
- `rainfall_context.json`: six-month CHIRPS totals and drought-confounding flag.
- `annual_composites/annual_YYYY.tif` and `annual_coverage.json`: aligned January–April 2016–2026 sidecars and exact per-year Sentinel-2 SR/TOA scene and pixel coverage; these do not change the eight-band `aoi_stack.tif` contract.
- `model/toa_fallback_stratification.json` and `.csv`: spatial-CV validation-block and temporal-pair metrics by numeric TOA-fallback share bin, with sample counts and thin-stratum limits.
- Optional `cause_evidence/cause_evidence.tif`: selected-year B12 and dNBR sidecar when annual B12 is available; its schema sidecar records availability/version. The eight-band core stack is unchanged.
- `screening/cause_evidence_status.json`: FIRMS availability, queried date windows, sources, and request errors. FIRMS responses are cached in the new run output; without `FIRMS_MAP_KEY`, fire evidence is unavailable.
- `model/hansen_diagnostics.json` and `.csv`: controlled precision/recall checks using the saved live 20 m bundle.
- `data_quality.tif`: per-pixel clear-observation counts, low-coverage masks, and the adaptive 31/61/91-day window selected for each comparison date.
- screening GeoJSON layers, an empirical 0–100 relative percentile-rank GeoTIFF (not probability), high-zone GeoJSON, a saved Random Forest plus metadata, spatial-validation metrics, and feature-importance JSON/CSV.
- Dashboard downloads for vegetation-loss candidates, new built-up candidates, high-susceptibility zones, and a per-polygon CSV summary. Patrol zones also include centroid distance to the current OSM roads and the analytical-buffer edge, with KML polygons, GPX centroid waypoints, and a one-page PDF brief for field review.
- Usable imagery coverage, measured within the analytical buffer using pixels with all six reflectance bands valid across both seasonal periods. Masked pixels are **unknown**, not evidence of no change.

## Part 2 · Three-year forecast for 2026–2029

The forecast uses its own CLI and files. It estimates the probability of a standing-forest pixel converting to the satellite-derived built class within three years. The accuracy tab reports performance against this satellite label in three later periods. Field review is needed to establish cause, legal status and whether a forecast location calls for action.

Run the offline check and open the dashboard (PowerShell, from the repository):

```powershell
python verify_pipeline.py --mode synthetic --scale 30 --forecast --output .cache/forecast-verification
$env:BANNERGHATTA_FORECAST_DIR = (Resolve-Path .cache/forecast-verification/forecast_3yr).Path
python -m streamlit run app.py
```

**SYNTHETIC DATA** is shown on each forecast tab for the simulated results. The forecast works without a Part 1 run. Once Part 1 is loaded, its four tabs appear alongside the three new tabs. A path can also be entered in **Forecast results folder**.

Run the live workflow with a registered Earth Engine project and an empty output directory:

```powershell
earthengine authenticate
$env:GEE_PROJECT_ID = "your-earth-engine-project-id"
python forecast_pipeline.py --mode live --output .cache/forecast-2026-2029 --samples 5000 --spacing-m 30
```

Append `--official-esz <path-to-official-ESZ.geojson>` to apply the validated official mask. The default is the 5 km proxy. Live ingestion writes 11 January–April raster files on an aligned 10 m grid in `inputs/forecast_annual/`. The SWIR bands, terrain and rainfall retain the effective resolution of their sources. Native 10 m land-cover data come from Dynamic World. Sentinel-2 SR is preferred and cloud-masked TOA fills only 2016–2018 gaps. The forecast manifest lists annual coverage and reflectance health.

To repeat training offline with a downloaded Part 2 input bundle:

```powershell
python forecast_pipeline.py --mode precomputed --inputs .cache/forecast-2026-2029/inputs --output .cache/forecast-retrained --samples 5000 --spacing-m 30
```

A Part 2 bundle contains `forecast_inputs.json`, `aoi_boundaries.geojson`, and all 11 `forecast_annual/annual_YYYY.tif` files with the named bands defined in `forecast_data.py`. The repository's tiny real COG fixture verifies the Part 1 ingestion and reflectance contract. It covers one observation and cannot substitute for the 11-year forecast bundle.

Dated historical OSM predictors are opt-in. Pass `--road-history road_history.json` with an object keyed by anchor year. Each entry has an `as_of` date from January to April of that same year and a path to a snapshot resolved relative to the manifest. Include 2016–2023 and 2026. A recorded date is an assertion about when each snapshot was observed and should be checked before use. A run with those snapshots reports a road-only baseline and a road-exclusion ablation. Use `--patrol-roads roads.geojson` for optional road distances in the field table and exports. Otherwise the live bundle's current OSM file, when available, serves this display purpose.

The CLI writes stage timings before it publishes `forecast_manifest.json` as the completion marker. The manifest records the feature order, input and sample digests, chosen configurations, and run options under `stats.execution`, including the label rule, class ratio and forecast estimator. TEST uses endpoint argmax labels even when training uses an experimental rule. The optional forecast-only refit has no held-out metrics. `forecast_3yr_2026_2029.tif` has calibrated conversion probability in band 1 and percentile risk rank in band 2. `forecast_3yr_uncertainty.tif` contains raw tree probability variance. The model directory contains the fitted estimator, calibration parameters, input and sample digests, held-out metrics and curves, spatial CV and 1/2/5 km sensitivity, TOA strata, and the 3-year-only comparison. The new artifacts use the separate `bannerghatta-forecast-1` schema.

## Setup

### Windows: recommended Conda route

Rasterio and GeoPandas native dependencies are generally simplest through Conda on Windows.

```powershell
conda env create -f environment.yml
conda activate satellite-change-screening
```

### Linux: virtual environment route

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows with a virtual environment, activate using `.venv\Scripts\Activate.ps1` before installing requirements.

## Running the dashboard

For live satellite data, authenticate Earth Engine once and provide a Google Cloud project that can use Earth Engine.

```bash
earthengine authenticate
```

PowerShell:

```powershell
$env:GEE_PROJECT_ID = "your-google-cloud-project-id"
streamlit run app.py
```

Bash:

```bash
export GEE_PROJECT_ID="your-google-cloud-project-id"
streamlit run app.py
```

Select **Offline synthetic demo**, **Live Earth Engine**, or **Precomputed local bundle** in the sidebar. Synthetic mode is fully offline and uses illustrative inputs. Precomputed mode loads a validated local bundle with no Earth Engine login; it requires the four contract files in one folder. Live mode uses Earth Engine and OSM.

## Analytical scope

The buffer shown in the interface is a **5 km Analytical Buffer (ESZ Proxy)**. It is a geometric analysis convenience and is not the legally notified MoEFCC boundary. Results should be reviewed with official boundaries and field verification.

The historical screening lets the user compare any two dates from the most recent ten years. Live Sentinel-2 imagery is composited around each selected date, expanding from 31 to 61 to 91 days; pixels with fewer than three clear observations remain masked and are identified in `data_quality.tif`. Optional same-season mode aligns the second date to the first date's month and day. Its default thresholds are configurable and should be treated as starting values, then evaluated against independent reference labels. The minimum patch area is 0.25 ha (converted to pixels for the selected grid resolution). Sentinel-2 change candidates may reflect fire, drought, dry-season leaf drop, quarrying, or other land-cover changes; they are not automatically encroachment findings.

The Random Forest output is a **relative susceptibility rank**, not a probability. Temporal evaluation lets the user choose 1-, 2-, or 3-year transition lengths while holding out the 2023→2026 period. Training labels end by 2020, validation labels cover 2021–2022, and test labels cover 2023–2026. `feature_policy.py` enforces that dated predictors end strictly before each transition baseline (`t0`). With fewer than three eligible training pairs, temporal metrics are exploratory; spatial block CV is the primary evidence. The live temporal holdout is near random (ROC-AUC 0.497 with SR+TOA and 0.489 with SR-only), so the model has no supported future-forecast claim. `temporal_evaluation.json` records pair eligibility and predictor periods.

The current-window spatial model uses road distance when enabled, forest-edge and built-up proximity, analysis-buffer-edge distance, slope, and historical-clearing proximity. The app includes a no-roads ablation and a forest-edge-only comparison. Temporal evaluation uses pre-label baseline NDVI/NDBI plus static terrain and geometry predictors, but excludes current road distance and spectral deltas used to create labels. All annual composites share the configured CRS, scale, and AOI grid. SR is preferred where valid and harmonized TOA fills remaining pixels; annual coverage and temporal results are sidecars.

Every trained spatial model is saved as `random_forest.joblib`, with feature order, training-array hash, scikit-learn version, and model parameters in `model_artifact_metadata.json`. Cached Earth Engine TIFF tiles are rechecked for non-empty, non-constant reflectance before reuse and normalized to clean multiband GeoTIFF metadata. A live stack health report is included in the run manifest.

## Validation and interpretation

The dashboard reports spatial cross-validation metrics, feature importance, rainfall context, valid imagery coverage, and TOA-fallback strata. Metrics describe screening-generated labels and the spatial split; they do not replace field checks. The live 20 m spatial holdout ROC-AUC is 0.749; top-5/10/20% capture is 8.6/18.0/32.4%, while spatial-CV ROC-AUC is 0.629 ± 0.040. These results support only the claim that the relative susceptibility rank orders screening-flagged change better than random under this spatial split, measured against labels created by the screening rules. They do not establish independent change-map accuracy. Balanced training samples do not support calibrated landscape probabilities. Field exports are prioritization aids; road distance uses a current OSM snapshot and the boundary distance refers to the 5 km proxy.

### TOA fallback and Hansen diagnostics

Fallback strata are descriptive. The saved live run had less than about 0.2% TOA fallback among valid pixels in each annual composite; SR/TOA mixing is therefore unlikely to matter in that run. The app reports sample counts and warns against interpreting thin strata. On the saved live run, the Hansen 2023–2024 comparison gave precision 1.77% and recall 57.47%. Controlled checks changed to precision/recall 1.77%/74.11% in the past-NDVI ≥ 0.4 baseline-forest proxy, 3.85%/32.81% with retrospective persistence, and 3.26%/65.35% with a one-pixel spatial tolerance. Hansen is not field truth, and date/definition mismatch cannot be isolated with these data. The app reports precision and recall rather than headline overall agreement.

### Cause evidence

Patch cause notes use persistence, B12/dNBR when available, FIRMS detections, CHIRPS comparison-period rainfall difference, and patch area/compactness. They are rule-based and uncalibrated. A missing `FIRMS_MAP_KEY` produces **unavailable** fire evidence, never a “no fire” conclusion. No key or official ESZ GeoJSON was supplied for this workspace. See [MODEL_CARD.md](MODEL_CARD.md) for the exact rules and limits.

### Independent reviewer assessment

The Change screening tab can create a reproducible stratified random sample in five groups: candidate vegetation loss, candidate built-up, unflagged pixels near flagged pixels or roads, other unflagged pixels, and low-coverage pixels. Low coverage stays as a separate **unclassified** stratum; it is not counted as no change. About 200–300 reviewed points are a useful starting sample, subject to the stratum design. In **Review a point in this app**, select each sample location, inspect the annual chips alongside independent dated reference imagery or field evidence, enter the reviewer, label, change type, confidence, notes, source, and reference date, then save. Or download the sample CSV/GeoJSON with `validation_sample_design.json`, complete it independently, upload both files, and select **Build area-adjusted validation report**. The report gives per-class precision (user's accuracy), recall (producer's accuracy), F1, stratified area-adjusted class-area and overall-accuracy estimates, and confidence intervals. It presents `unsure` labels excluded, treated as change, and treated as no change. The dashboard says **“Change map not independently validated”** until completed labels have been reported. See [VALIDATION_REVIEW_GUIDE.md](VALIDATION_REVIEW_GUIDE.md). Reviewer results do not establish legal encroachment or validate a future forecast.

### Reproducibility metadata

Each app or CLI run writes `run_config.json` and `run_manifest.json` beside its outputs. They record selected and actual dates, adaptive composite windows and coverage summaries, thresholds, masks, warning flags, seeds, source dataset identifiers, installed package versions, Git revision when available, validation status, and artifact hashes. GeoJSON properties, CSV comment headers, and GeoTIFF tags carry the disclaimer, run mode, comparison dates, analytical-buffer proxy wording, and validation status. The core `aoi_stack.tif` remains eight bands. A GitHub Actions workflow runs the offline tests and synthetic verification pipeline on pushes and pull requests.

## Memory and scale

Distance transforms are memory-intensive: a 10 m analysis grid can contain many millions of cells and several float arrays exist during driver assembly. `MAX_DISTANCE_GRID_PIXELS` in `config.py` protects the process. When it is exceeded, rebuild the input at the configured 20 m fallback scale (or select 20 m or 30 m in the dashboard); this reduces memory demand substantially. Raster display is separately downsampled and does not change analysis values.

## Tests

After installing dependencies, run the offline test suite:

```bash
pytest -q
```

Tests do not make network calls or require Earth Engine credentials. They cover index math, threshold cleanup, projected area calculation, Sentinel-2 SCL mask logic, temporal feature leakage checks, stratified reviewer-sample design and area weights, known area-adjustment calculations, metadata tagging, and the synthetic model pipeline.

## Disclaimer

> This is a satellite-based screening and susceptibility aid. Detected changes include vegetation loss from fire, drought, seasonal leaf-drop, and quarrying, and are not confirmed encroachment. Results must be verified through ground truthing or official survey before any enforcement action. The 5 km boundary is an analytical ESZ proxy and not the legally notified MoEFCC ESZ.

## Remaining evidence gaps

- The 2023–2024 Hansen comparison is a dataset-agreement check, not independent ground truth. On the current live 20 m screening labels it has full raster coverage, 90.5% overall agreement, 1.8% precision and 57.5% recall against Hansen's loss-year codes. The high agreement is dominated by no-loss pixels; the low precision and differing definitions/date windows limit interpretation.
- Cause fields are rule-based candidate notes and have no independent causal validation. B12 is optional and may be unavailable; FIRMS needs a user-supplied key; CHIRPS change is only an anomaly proxy, not a long-term climatology.
- The official ESZ uploader is available for live runs, but no legally notified GeoJSON was supplied or verified. The 5 km proxy remains the default.
- Temporal evaluation has only two eligible training pairs and the held-out temporal ROC-AUC is 0.497/0.489, effectively random. No future forecast is supported.
- Independent change-map accuracy remains unknown until reviewer labels and the matching design file are completed. Roughly 200–300 reviewed points are a useful starting sample; see the review guide and in-app Change screening workflow.
- A fresh live verifier could not run because `GEE_PROJECT_ID`/Earth Engine credentials were not configured in the current environment. Saved `.cache/live-final-20m` metrics were used for comparisons; they are not a fresh T7 live rerun.

`SUMMARY.md` is the consolidated implementation ledger for the earlier plan, summary, and changelog; `PLAN.md` and `CHANGELOG.md` were merged into it.
