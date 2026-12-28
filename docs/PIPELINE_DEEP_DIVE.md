# 2026–2029 forecast pipeline deep dive

This review covers commit `b87a391`. The 600-sample figures come from the existing `.cache/forecast-final-default` run. The 5,000-sample comparison used that run's synthetic inputs for read-only, in-memory reproduction of sampling, fold generation, selection and HGB fitting. The CLI requires a mode and output path, so there is no mode-independent default fit count. **UNKNOWN** indicates a value the source or inspected artifacts do not determine. **INFERRED** marks a consequence rather than a directly observed result. No real-data run was performed. (`forecast_pipeline.py`, `main`, lines 468–537)

## Part 1 · End-to-end flow

### Call graph

1. `main()` parses arguments, installs stage timing and chooses input acquisition. (`forecast_pipeline.py`, lines 468–508)
2. Live calls `acquire_live_inputs() → _export_cached_year() → _export_year() / _export_tiled_stack()` on a cache miss. Synthetic calls `generate_demo()`. Precomputed proceeds directly with its input folder. (`forecast_pipeline.py`, `main`, lines 508–515; `forecast_data.py`, lines 97–149)
3. `run_forecast() → assert_forecast_cohorts() → validate_inputs() → read_roads()`. (`forecast_pipeline.py`, lines 254–305)
4. `_train_samples() → anchor_predictors() → labeled_outcomes() → thin_sample()`, then `Samples.subset()` creates the three-year-only set. (`forecast_pipeline.py`, lines 86–126, 306–310)
5. `residual_block_size() → buffered_folds()`, then two calls to `select_forest() → buffered_folds() → forest() → crossfit()`. (`forecast_pipeline.py`, lines 311–321; `forecast_model.py`, lines 119–229)
6. `calibrate()` twice, fit MAIN and THREE, run optional benchmarks and ensemble, then run or skip `block_sensitivity()`. (`forecast_pipeline.py`, lines 322–346)
7. `_evaluate() → anchor_predictors() / labeled_outcomes() / evaluation_sample() → predict() → model_metrics()`. Compute metadata and write evaluation JSON/CSV **before** forecast inference. (`forecast_pipeline.py`, lines 129–188, 347–408)
8. Optionally sample, calibrate and fit the forecast-only refit. Then `anchor_predictors(2026) → predict(variance=True) → Calibration.apply() → rankdata()`. (`forecast_pipeline.py`, lines 410–438)
9. Save model and metadata, write rasters, build and write patrol zones, hash outputs and publish the manifest. Back in `main()`, write timings and print the run path, each MAIN cohort's JSON row and the manifest path. (`forecast_pipeline.py`, lines 439–465, 524–537)
10. Separately, `app.py` calls `render_forecast_tabs() → _reports() → _forecast_tab() / _accuracy_tab() / _patrol_tab()` when browsing results. This is outside the CLI call graph. (`app.py`, `main`, lines 561–592, 632–647, 1095; `forecast_ui.py`, lines 208–239)

### Step 1 · Environment and CLI

**Purpose.** Select the input source, output directory and experiment settings. Python runs the script directly through `raise SystemExit(main())`. (`forecast_pipeline.py`, lines 468–537)

**Inputs.** The Conda environment declares Python 3.11. The repository dependency files list the geospatial stack, scikit-learn, NumPy, SciPy, pandas, Earth Engine and the Streamlit visualization stack. The forecast also imports joblib and threadpoolctl, which are not listed as direct dependencies in those files. Live initialization uses `GEE_PROJECT_ID` and Earth Engine authentication. (`environment.yml`, lines 1–24; `requirements.txt`, lines 1–17; `forecast_pipeline.py`, lines 4–22, 509–512; `gee_pipeline.py`, `initialise_earth_engine`, lines 133–149)

**Processing.** These are all arguments declared in `forecast_pipeline.py`, `main`, lines 469–492. Argparse supplies `-h / --help`.

| Argument | Type and default | Behavior |
|---|---|---|
| `--mode` | Required choice | `live`, `precomputed`, or `synthetic`. |
| `--output` | Required path | New or empty output folder. |
| `--inputs` | Path, `None` | Required only for precomputed; other modes use `output/inputs`. |
| `--samples` | Integer, 5,000 | Requested cap per training transition, 2–20,000. |
| `--spacing-m` | Float, 30 | Minimum training point spacing in metres, finite and at least 10. |
| `--official-esz` | Path, `None` | Live boundary override. |
| `--road-history` | Path, `None` | Dated road snapshots for prediction. Synthetic supplies its own if omitted. |
| `--patrol-roads` | Path, `None` | Road distances for patrol output only. |
| `--n-jobs` | Integer, −1 | Automatic Random Forest worker count; positive values allowed. |
| `--select-trees` | Integer, `None` | Optional positive cap per candidate during selection. |
| `--select-fraction` | Float, 1 | Selection uses that fraction of each training fold per class, in (0, 1]. |
| `--fast` | Boolean, false | Samples capped at 600, selection trees 75 unless set explicitly (cap 100), fitted primary forests capped at 100, standalone benchmarks and sensitivity skipped. |
| `--skip-benchmarks` | Boolean, false | Skip standalone comparisons. |
| `--skip-block-sensitivity` | Boolean, false | Emit skipped sensitivity rows instead of fitting. |
| `--eval-negative-fraction` | Float, 1 | Full evaluation at 1; otherwise sample negatives with weights. Must be in (0, 1]. |
| `--persistent-labels` | Boolean, false | Require persistence for eligible positive training labels when follow-up exists within cutoff. |
| `--built-prob-threshold` | Float, `None` | Optional training-label threshold in (0, 1]. |
| `--extra-features` | Boolean, false | Add nine predictors. |
| `--neg-ratio` | Integer, 1 | Negatives per positive; positive and smaller than the effective sample cap. |
| `--ensemble` | Boolean, false | Fit and score a calibrated RF+HGB comparison. |
| `--refit-final` | Boolean, false | Refit the estimator used for the map after saving clean evaluation. |

**Outputs.** `main()` sets INFO logging, resolves the input folder and puts a `StageRecorder` in a context variable. `run_forecast()` receives the resolved parameters and returns `(report, manifest)`. (`forecast_pipeline.py`, lines 492–523; `performance.py`, lines 10–35, 48–65)

**Failure modes.** The CLI rejects a nonempty output folder, invalid mode/path combinations and any non-live `--official-esz`. Numeric checks are inside `run_forecast()`, after acquisition starts. It also rejects an existing completion manifest. In its `try` block the CLI converts `EarthEngineSetupError`, `OSError` and `ValueError` to argparse errors. Other exception types can escape. The timer context resets in `finally`. (`forecast_pipeline.py`, `main`, lines 494–528, and `run_forecast`, lines 259–295)

**Randomness and parallelism.** With `c=joblib.cpu_count()`, automatic RF workers are `min(2 if sample_target <= 1000 else 4, max(1,c-1))`, after the fast cap. An explicit positive count becomes `min(n_jobs,c)`. Most model work has a separate native-library limit of `min(workers,2)`. The residual pilot runs before that context. Seed 42 is defined in `forecast_model.py`. (`forecast_pipeline.py`, lines 272–290, 311–312, 414; `forecast_model.py`, line 17)

### Step 2 · Input acquisition

**Purpose.** Provide the same annual forecast bundle contract for all three modes. This forecast calls its own annual exporter rather than the historical screening bundle builder. (`forecast_pipeline.py`, `main`, lines 502–515; `forecast_data.py`, `acquire_live_inputs`, lines 124–149)

**Inputs.** The bundle uses years 2016–2026, an `aoi_boundaries.geojson`, a `forecast_inputs.json` and `forecast_annual/annual_YYYY.tif`. The 11 bands in order are red, NIR, SWIR1, SWIR2, blue, elevation, slope, aspect, TOA flag, land-cover class and prior-year rain anomaly. The optional 12th band is `built_probability`. The float32 export grid uses 10 m cells, default EPSG:32643 and nodata −9999. (`forecast_data.py`, lines 28–37, 124–153, 241–261; `config.py`, lines 26–32, 59–71)

**Processing.**

- **Live boundary.** `initialise_earth_engine()` sets a 120-second RPC deadline and two retries. `_load_boundaries()` filters current WDPA polygons to India, matches names containing `bannerghatta` case-insensitively and unions matches. It uses a supplied valid ESZ or buffers the park by 5,000 m. ESZ validation requires valid polygon or multipolygon geometry, CRS, positive park overlap and dissolved area of 100–2,000 km² in EPSG:32643. The GeoJSON contains the park and the selected region in EPSG:4326. (`gee_pipeline.py`, lines 133–149, 168–206; `esz_boundary.py`, `validate_esz_geojson`, lines 9–68; `config.py`, lines 26–28)
- **Live imagery.** `_export_year()` filters by region and the date interval January 1 through April 30, using May 1 as the exclusive end. It averages the nine Dynamic World class probabilities in this order: water, trees, grass, flooded vegetation, crops, shrub/scrub, built, bare, snow/ice. Argmax gives indices 0–8. Land cover requires a maximum mean probability of at least 0.5 and at least three valid `label` observations. Optional built probability uses the mean built band with the count gate only. Sentinel‑2 SR keeps SCL codes 2, 4, 5 and 6, selects B4/B8/B11/B12/B2, multiplies by 0.0001 and takes a median. An empty SR collection yields fully masked bands. Through 2018 only, TOA scenes matched by `system:index` to Dynamic World use its label mask, the same bands and scale, and a median to fill SR gaps. The TOA flag is derived from missing SR B8 and valid TOA B8, masked to final B8 coverage. (`forecast_data.py`, lines 34–37, 46–82)
- **Live terrain, rain and cache.** NASADEM supplies elevation, slope and aspect. Rain anomaly is `(prior calendar year's CHIRPS sum − climatology) / climatology`, where climatology is the mean daily image for 1981–2010 multiplied by 365.2425. The annual cache key is SHA-256 of sorted JSON containing recipe, year, normalized geometry, bounds, scale, CRS, tile size, nodata and bands. `_export_cached_year()` copies and checks the TIFF digest against its receipt, or exports and writes both files. The cache directory is `forecast_downloads/<year>-<key>` inside the configured cache root. (`forecast_data.py`, lines 73–89, 92–149; `config.py`, `_default_cache_dir`, lines 49–55)
- **Live tiles and roads.** `_export_tiled_stack()` starts at projected 5 km grid multiples and skips nonintersecting tiles. It converts tile corners back to geographic coordinates, clips, unmasks to nodata, downloads multiband GeoTIFFs and merges them. Cached tiles must have the expected band count and nonempty varying required reflectance. Normalization rewrites float32 tiled deflate TIFFs. HTTP uses 120-second reads, 1 MiB chunks, up to four attempts for the listed transient exception types and waits of 2, 4 and 8 seconds. The forecast passes five required reflectance bands, so the historical six-band health branch is bypassed. `_fetch_roads()` queries OSM highways with a `1000/111000` degree pad, keeps line geometries and saves EPSG:4326; existing roads are reused. (`gee_pipeline.py`, lines 86–126, 305–428; `forecast_data.py`, lines 113–115, 145)
- **Synthetic.** `generate_demo()` builds a 144×144 EPSG:32643 grid at origin (775000, 1410000) and 10 m resolution. Full extent is the proxy and an inset by 200 m is the park. With row `r` and column `c`, land starts as trees except water `c<5`, crops `r%38<4 and c>80`, and built `c%39<3 and r%21<6`, applied in order. Elevation is `840+r+12sin(c/9)`, slope `3+12sin²(r/19)`. From 2017, still-tree pixels convert where a yearly uniform draw is below `(0.004+0.024*(c%39<12))*(0.55+(slope<9))`. Tree/non-tree reflectance pairs are .13/.25, .57/.29, .22/.39, .19/.35, .06/.14 with the same per-pixel normal noise (mean 0, SD .012) across years and bands. Aspect is `(6*c)%360`, TOA is `c>130 and year<=2018` and rain is `.13*sin(year+r/160)`. Optional built probability is `.75+.2*sin(c/20)` for built and .15 elsewhere. Four fixed vertical roads at columns 6, 45, 84 and 123 are dated April 30 of each year. (`forecast_data.py`, `generate_demo`, lines 222–268)
- **Precomputed.** `main()` uses `--inputs` directly. It does not run an Earth Engine export or generate demo inputs. (`forecast_pipeline.py`, lines 496–523)

**Outputs.** Live writes the bundle with scene counts and `REAL` provenance. Synthetic writes `SYNTHETIC`, the simulated season and a dated road manifest. Precomputed inherits bundle provenance from its manifest. (`forecast_data.py`, lines 145–149, 262–268; `forecast_pipeline.py`, lines 297–300)

**Failure modes.** Live aborts on missing credentials/project, missing park, requested ESZ rejection, no downloadable tiles or an empty required reflectance band. An invalid annual cache receipt or checksum triggers export. An OSM fetch failure can produce an empty but valid road GeoJSON. A rejected official ESZ can cause the shared helper to write a proxy boundary before the forecast caller raises. (`gee_pipeline.py`, lines 133–149, 178–206, 370–404, 422–428; `forecast_data.py`, lines 101–120, 130–133)

**Randomness and parallelism.** The synthetic RNG defaults to 42. Live iterates years and tiles in ordinary loops; data provider execution and source revisions are outside the seed control. Exact live coverage is **UNKNOWN** without a compatible bundle. (`forecast_data.py`, lines 141–145, 222–247; `gee_pipeline.py`, lines 345–369)

### Step 3 · Validation and temporal split

**Purpose.** Reject incompatible inputs and ensure clean training outcomes obey the year cutoff. (`forecast_pipeline.py`, `run_forecast`, lines 291–310)

**Inputs.** An input root, all 11 annual TIFFs, boundary GeoJSON, the forecast manifest and optional road snapshot JSON. `TRAIN` contains 12 pairs with starts 2016–2020 and horizons 1–3 ending by 2021. `TEST` is 2021→2024, 2022→2025 and 2023→2026. Optional `REFIT` has 27 pairs with starts 2016–2025 and horizons 1–3 ending by 2026. (`forecast_features.py`, lines 18–22, 35–50; `forecast_data.py`, lines 152–188)

**Processing.** `assert_forecast_cohorts()` enforces train horizon 1–3 and end ≤2021 and test start ≥2021 with horizon 3. `validate_inputs()` requires the expected schema and declared REAL/SYNTHETIC provenance. It chooses the official polygon if present, otherwise the proxy, projects and dissolves it and rasterizes the Boolean `inside[H,W]` mask with default geometry-mask inclusion. It checks named bands, nodata, common shape/CRS/transform and a projected metre grid with affine scale (10, −10) and no rotation. Inside the mask it streams blocks of bands 1–5 and 9. Each reflectance band must have ≥50% finite non-nodata values and positive nonconstant range. Observed TOA flags must be 0/1 and may be 1 only through 2018. `read_roads()` requires April-or-earlier dates within each anchor year and resolves files relative to its JSON. Default road years are 2016–2023 and 2026; refit also requires 2024–2025. Patrol roads prefer an explicit path, then the dated 2026 layer, then `inputs/osm_roads.geojson` if present. (`feature_policy.py`, lines 44–50; `forecast_data.py`, lines 156–219; `forecast_features.py`, lines 35–50; `forecast_pipeline.py`, lines 297–305)

**Outputs.** Input manifest, raster `profile`, `inside`, projected geometry, official-boundary flag, annual band/TOA health and road dictionary. Feature names consist of 20 core names, optional road distance and optional nine extras. (`forecast_data.py`, lines 212–219; `forecast_features.py`, lines 24–32; `forecast_pipeline.py`, lines 297–305)

**Failure modes.** Bad schema, missing files or bands, invalid/nonoverlapping region, grid mismatch, low coverage, invalid TOA flags, absent required road years or bad dates prevent further processing. No global validator certifies the land-cover, rain or ancillary history values. (`forecast_data.py`, lines 156–219; `forecast_features.py`, lines 35–50, 191–214)

**Randomness and parallelism.** No RNG or explicit parallel loop. The validator reads reflectance and TOA across reserved years before training as an input health gate. (`forecast_data.py`, lines 169–219; `forecast_pipeline.py`, lines 296–311)

### Step 4 · Training samples

**Purpose.** Turn eligible forest pixel-periods into predictors and binary training labels, then reduce spatial crowding and class imbalance. (`forecast_pipeline.py`, `_train_samples`, lines 86–126)

**Inputs.** Annual rasters, grid metadata, Boolean analysis mask, region geometry, dated roads, transition pairs and sample cap/spacing/ratio. `anchor_predictors()` reads one `[bands,H,W]` array and derives row/column indices for `P` eligible forest pixels. (`forecast_features.py`, lines 191–225; `forecast_pipeline.py`, lines 87–110)

**Processing.** Compute anchor predictors once per distinct start year, then obtain labels at each endpoint. Anchor features are dated strictly before May 1 of their anchor year, or marked static. Historical features use only earlier seasons, except the optional recent NDVI slope and decline count also use the anchor. Past annual distances, index formulas and all masks are in Part 2. `_endpoint()` reads land and TOA in the bounding window of requested pixels, and the named optional probability band when needed. `labeled_outcomes()` applies the rules in Part 2. `thin_sample()` separately permutes eligible negatives and positives and sets positive quota to `min(cap//(ratio+1), available_neg//ratio, available_pos)`. It visits candidates by index, negative then positive, uses cells `floor(xy/spacing)` and checks the same and eight neighboring cells for a previously retained point at squared distance strictly less than spacing². It trims to the attainable exact ratio and returns negatives followed by positives. `_train_samples()` copies selected rows, sets `horizon_years=end−anchor`, and concatenates the cohort arrays. (`feature_policy.py`, lines 24–41; `forecast_features.py`, lines 53–83, 106–225, 228–318; `forecast_pipeline.py`, lines 94–126)

**Outputs.** `Samples.x[N,F]` float32, `y[N]` uint8, `xy[N,2]` float64 in projected metres and `horizon[N]` uint8 in years. Counts record standing forest, observed endpoints, positives, retained class counts and optional label diagnostics. `three` subsets rows with horizon exactly 3. `area_rate` uses observed unsampled positives divided by observed endpoints across three-year TRAIN cohorts. (`forecast_model.py`, `Samples`, lines 27–35; `forecast_features.py`, lines 223–225, 288–289; `forecast_pipeline.py`, lines 111–126, 242–244, 306–310; dtypes checked in the read-only reproduction)

**Failure modes.** Training refuses endpoints after the passed cutoff; dated feature validation rejects invalid or too-late dates; missing rain at any eligible forest row raises. A cohort with no usable pair of classes contributes zero rows and logs a warning; zero total rows raises. Requested probability labels fail if their required band is missing. (`forecast_pipeline.py`, lines 89–91, 111–125; `feature_policy.py`, lines 24–41; `forecast_features.py`, lines 211–214, 228–234, 292–299)

**Randomness and parallelism.** Thinning uses `42 + 10*anchor + horizon`, with no cross-cohort spacing requirement. Anchor and endpoint loops are sequential. (`forecast_pipeline.py`, lines 95–110; `forecast_features.py`, lines 292–318)

### Step 5 · Random Forest selection

**Purpose.** Choose a spatial block size and separately select forest hyperparameters for MAIN and THREE. (`forecast_pipeline.py`, lines 309–321)

**Inputs.** The two `Samples` sets, projected coordinates, four candidate configurations in Part 3 and effective worker/selection options. (`forecast_model.py`, lines 17–23, 113–136, 192–213)

**Processing.** `residual_block_size()` tries 500 m blocks with one repeat. Its first usable fold fits a scaled logistic pilot and samples up to 1,600 validation rows without replacement. Residual is `y−p`; semivariance for each unordered pair is `(e_i−e_j)²/2`. It uses lags 250, 500, 1000, 2000, 3000 and 5000 m, each with distance in `[0.7*lag,1.3*lag)` and ≥30 pairs. The first mean semivariance ≥95% of residual variance selects at least 500 m. It then takes the first feasible size from the estimate (or 1000), 1000, 500 and 250 m, requiring two usable one-repeat folds, with 250 fallback. Without a pilot fold it returns 500 m immediately. `buffered_folds()` groups by `floor(xy/size)`, uses up to three `GroupKFold` splits over permuted unique blocks for each of two repeats, removes train rows closer than half a block to any validation row and discards folds missing either class on either side. `select_forest()` optionally subsamples training rows separately by class, rounding up. `crossfit()` clones and fits per fold, predicts positive-class probabilities, accumulates average predictions for rows seen in validation and scores every fold. The objective is `(mean fold average precision + mean fold top-10% capture)/2`. A strict improvement replaces the winner, so ties favor the first candidate. (`forecast_model.py`, lines 113–229)

**Outputs.** Block size and semivariogram diagnostics, original winning parameters, candidate/fold/pooled out-of-fold metrics and reusable winning out-of-fold arrays when selection used full trees and all training rows. Fast mode resets reusable arrays and caps the fitted winners at 100 trees. (`forecast_model.py`, lines 163–168, 217–229; `forecast_pipeline.py`, lines 313–321)

**Failure modes.** Selection requires at least two usable folds on **each** dataset. The block size is chosen on MAIN and reused for THREE, so eligibility for MAIN does not ensure eligibility for THREE. Rows with no validation prediction are omitted from pooled out-of-fold predictions. (`forecast_pipeline.py`, lines 311–321; `forecast_model.py`, lines 188–196)

**Randomness and parallelism.** Pilot and subsampling use 42; block permutations use `42+repeat`; forests use `random_state=42` and the worker count above. Candidates and folds run sequentially. Parallel probability accumulation can differ at roundoff scale (**INFERRED**). (`forecast_model.py`, lines 127–147, 171–186, 198–213; `forecast_pipeline.py`, lines 279–282, 312–317)

### Step 6 · Calibration, finals and comparisons

**Purpose.** Fit deployable estimators, adjust probability for class sampling and build comparisons without using the three TEST outcomes. (`forecast_pipeline.py`, lines 306–347)

**Inputs.** MAIN/THREE matrices, selected configurations, block size, observed three-year TRAIN prevalence and optional reusable out-of-fold scores. (`forecast_pipeline.py`, lines 306–324)

**Processing.** `calibrate()` reuses winning scores if supplied, otherwise cross-fits the selected forest with full settings. It filters validation predictions to horizon 3 and fits `LogisticRegression()` on `logit(clip(p,10⁻⁶,1−10⁻⁶))`. Offset is `logit(area_prevalence)−logit(sampled_OOF_prevalence)`. Fit MAIN on all sampled TRAIN rows and THREE on three-year rows. `fit_benchmarks()` adds HGB, scaled logistic, one-feature logistic comparisons and one-feature-out forests as listed in Part 3. The optional ensemble wraps final RF and HGB and averages probabilities 50/50. Its calibration and TRAIN CV use new fold RF+HGB fits and the same three-year adjustment. HGB is fit once on full TRAIN for the ensemble if its standalone benchmark was skipped. Finally `block_sensitivity()` cross-fits MAIN settings at 1/2/5 km on MAIN rows. Its bootstrap resamples whole blocks with replacement 200 times, skips draws without both labels and takes 2.5/97.5 percentiles for PR-AUC, ROC-AUC and top-10% capture. (`forecast_model.py`, lines 232–335; `forecast_pipeline.py`, lines 322–346)

**Outputs.** Model-name map to fitted estimator and optional feature subset, calibration-name map, candidate or ensemble CV metrics, and sensitivity rows or explicit skipped statuses. Platt coefficients are represented by a `Calibration` dataclass. (`forecast_pipeline.py`, lines 322–346; `forecast_model.py`, lines 232–259, 280–291)

**Failure modes.** Calibration requires both classes among three-year out-of-fold rows and observed area prevalence strictly between zero and one. Empty sensitivity folds produce `insufficient_buffered_blocks`; bootstrap can return `None`. (`forecast_model.py`, lines 245–291)

**Randomness and parallelism.** RF and HGB use seed 42; bootstrap uses NumPy seed 42; the logistic calls do not set a random seed or custom solver. The main native-library limit and RF workers apply here. (`forecast_model.py`, lines 171–172, 254–263, 294–335; `forecast_pipeline.py`, lines 312–346)

### Step 7 · Held-out evaluation

**Purpose.** Measure pixel ranking and probability error in three reserved later periods. (`forecast_pipeline.py`, `_evaluate`, lines 129–176)

**Inputs.** Fitted models, calibration mapping, TEST pairs, features for each test anchor and observed endpoint labels. Test always calls `labeled_outcomes()` with its defaults, even when clean training uses alternative labels. (`forecast_pipeline.py`, lines 136–155; `forecast_features.py`, lines 266–289)

**Processing.** Keep observed endpoints and set horizon 3. The reflectance stratum ORs anchor/historical TOA and endpoint TOA. With fraction 1, retain all rows. Otherwise keep all positives at weight 1, sample `ceil(fraction*n_neg)` negatives without replacement within each TOA stratum and weight them `n_neg/n_sampled`. Each model scores in batches of 30,000; apply calibration only for names having a calibrator. `model_metrics()` stably sorts descending scores. Pixel area is count ×.01 ha; prevalence is positives/pixels. PR-AUC is average precision, ROC-AUC is computed for two classes and Brier is mean squared probability error. Weighted metrics use inclusion weights. For top fraction `f`, select `k=min(N,max(1,ceil(f*N)))`; the weighted calculation interpolates at the cutoff. Precision is events/k, capture is events/all positives and lift is precision/prevalence. The default fractions are .05/.10/.20. Calibrated models also get gain/lift at 20 increments of .05 and reliability by `min(int(10*p),9)`, using per-bin mean probability and observed frequency. MAIN gets additional per-cohort TOA strata. Pooled rows concatenate pixel-periods; scores are cast to float32 before pooling. (`forecast_pipeline.py`, lines 136–176; `forecast_model.py`, lines 24, 38–110, 338–360)

**Outputs.** Per-cohort model metrics, pooled metrics, flattened comparison rows, gain/lift, reliability and reflectance strata. Those reports are written before optional refit and forecast generation. (`forecast_pipeline.py`, lines 154–188, 347–408)

**Failure modes.** No scored records yields `no_observed_pixels`; a one-class set yields `one_class` and unavailable ROC-AUC. PR-AUC, capture and lift are unavailable without positives. Source/prediction errors follow the CLI handling in Step 1. (`forecast_model.py`, lines 38–76; `forecast_pipeline.py`, lines 524–527)

**Randomness and parallelism.** Negative subsampling uses `42+anchor`. Full evaluation has no random sample. Batches and models run sequentially; RF scoring can use its configured workers. (`forecast_pipeline.py`, lines 143–155, 312–348; `forecast_model.py`, lines 96–110, 338–360)

### Step 8 · The 2029 forecast

**Purpose.** Score standing forest selected in 2026 for the three-year horizon. (`forecast_pipeline.py`, lines 410–438)

**Inputs.** The 2026 feature grid, MAIN and its calibration by default. Optional refit consumes the expanded REFIT cohorts and the frozen MAIN parameters and block size after the original test reports are written. (`forecast_pipeline.py`, lines 384–429; `forecast_features.py`, lines 21–22)

**Processing.** Optional refit resamples outcomes through 2026, cross-fits for calibration and fits a new full RF. It records the sample count and digest and `held_out_metrics=None`. Generate the 2026 features, set horizon to 3, and score in 30,000-row batches. `predict(variance=True)` walks `estimators_`: for positive-class tree probabilities `p_i`, compute `m=sum(p_i)/T` and `v=max(0,sum(p_i²)/T−m²)`. `Calibration.apply()` computes `expit(intercept + coefficient*logit(clip(m,10⁻⁶,1−10⁻⁶)) + offset)`. Risk percentile is `100*(average_rank(probability)−0.5)/P` across the scored 2026 pixels. Tied probabilities receive the same average rank. (`forecast_pipeline.py`, lines 410–438; `forecast_model.py`, lines 232–259, 338–360)

**Outputs.** Three length-`P` float64 vectors: calibrated probability, rank and raw tree probability variance. The file-writing step casts them to float32. (`forecast_model.py`, lines 338–360; `forecast_pipeline.py`, lines 436–452)

**Failure modes.** Zero eligible 2026 standing forest raises. Optional refit can also fail its train-sampling or calibration checks. The original TEST report was written before either failure. (`forecast_pipeline.py`, lines 384–438; `forecast_model.py`, lines 245–259)

**Randomness and parallelism.** The refit uses the same sampling and RF seed rules. Forecast tree voting has a sequential inner loop even when the fitted RF has multiple workers. (`forecast_pipeline.py`, lines 109–110, 414–437; `forecast_model.py`, lines 171–172, 341–357)

### Step 9 · Write artifacts and finish

**Purpose.** Publish reproducible run records, model, raster products and patrol geometries. (`forecast_pipeline.py`, `run_forecast`, lines 350–465)

**Inputs.** Input paths, training arrays, selected parameters, evaluation tables, forecast vectors, raster profile, matching forest indices and optional patrol roads. (`forecast_pipeline.py`, lines 350–383, 430–455)

**Processing.** Before inference the program hashes all 11 TIFFs, the input manifest and boundary, and applicable road files, using SHA-256. Training digest hashes the bytes of `x,y,xy,horizon` in that order. Run metadata includes parameters, cohorts, seed, feature names, spatial gap, package versions, provenance and paths. `cache_key` hashes sorted configuration JSON, including refit cohorts in the optional case. It writes `model/forecast_evaluation.json`, then CSVs for evaluation, cohort counts, gain/lift, reliability, TOA, and sensitivity, plus horizon-comparison JSON and CSV with MAIN-minus-THREE PR and top-10-capture deltas. Importance is from the clean MAIN estimator. After inference, `forecast_rf.joblib` saves only the forecast estimator with calibration fields and metadata at compression level 3. `forecast_model_metadata.json` duplicates its metadata. (`forecast_pipeline.py`, lines 78–83, 247–251, 350–408, 439–442; `run_metadata.py`, `_sha256`, lines 74–79)

**Outputs.** `_write_raster()` fills grid cells outside eligible pixels with −9999. `forecast_3yr_2026_2029.tif` stores probability then rank; `forecast_3yr_uncertainty.tif` stores variance. TIFFs are float32, deflate, tiled 128×128, predictor 3, and tagged with schema, provenance, 2026/2029, key and disclaimer. `_zones()` groups rank ≥80 into 25×25-pixel cells and separates high ≥90 from medium [80,90). It polygonizes eligible pixels, dissolves per cell/tier ID, averages scores, computes area at .01 ha/pixel, measures representative-point distances to boundary and optional road union in metres, and ranks polygons by descending mean rank for EPSG:4326 GeoJSON. The manifest stores annual health, sources, execution flags, area/zone counts, `mean(1−2*sqrt(v))` and artifact SHA-256s. After its publication, `main()` writes `stage_timings.json` and prints timing totals, the resolved forecast path, MAIN's three metric rows and the manifest path. (`forecast_pipeline.py`, lines 191–239, 444–465, 528–537; `performance.py`, `StageRecorder`, lines 22–45)

**Failure modes.** Individual artifact replacements are atomic, with temporary files removed on exit. This is not a transaction across the whole output directory. Strict JSON serialization rejects NaN/Infinity. Partial artifacts can remain if a later operation fails, and the manifest can already exist if timing-file writing fails. (`atomic_io.py`, lines 11–24; `forecast_data.py`, `write_json`, lines 41–43; `forecast_pipeline.py`, lines 384–465, 528)

**Randomness and parallelism.** No RNG in writing or zone grouping. The final timing table uses exclusive stage seconds; the interim `STAGE` lines use inclusive seconds. (`forecast_pipeline.py`, lines 191–239, 439–465; `performance.py`, lines 22–45)

### Step 10 · Streamlit dashboard

**Purpose.** Display and export saved forecast results. The forecast tabs neither train nor load the forecast joblib. (`forecast_ui.py`, `render_forecast_tabs`, lines 208–239)

**Inputs.** The folder field defaults to `BANNERGHATTA_FORECAST_DIR` or `CACHE_DIR/forecast-2026-2029`. The renderer opens the manifest, evaluation JSON, forecast TIFF, uncertainty TIFF when displayed, and patrol GeoJSON. The map path also stats both TIFFs for cache keys even on a non-uncertainty layer. The historical app path supplies the last three of seven tabs when historical results are available, or creates the three forecast tabs directly on its early return paths. (`forecast_ui.py`, lines 35–55, 103–105, 177–179, 208–230; `app.py`, `main`, lines 561–592, 632–647, 1095)

**Processing.** `_reports()` matches manifest schema, cache key and provenance. Reports, GeoJSON and overlays use Streamlit cache keyed with modification times. `_overlay()` checks TIFF generation tags, warps to EPSG:4326 and reads nearest-neighbor at at most 900 pixels on the longer side. Invalid/nodata pixels are transparent. Probability uses red with alpha `40+200*p`; rank bins use 80/90; uncertainty bins use .05/.15 against raw variance. Rank and bivariate layers use alpha 209. Folium renders on OpenStreetMap. The forecast tab shows area, zone count, tree-agreement summary, mask status and selected clean-model importances. The accuracy tab displays pooled MAIN cards, cohort rows, model comparisons, horizon results, calibration and ablation/TOA/sensitivity detail with optional-mode notices. Patrol filters high/medium and takes 20 already ranked zones. (`forecast_ui.py`, lines 23–84, 91–174, 177–205)

**Outputs.** Three tabs and in-memory downloads. GeoJSON embeds source/disclaimer metadata; KML includes polygon rings and holes; GPX uses the representative points; the one-page PDF takes the first 10 rows. Synthetic tabs carry an explicit simulation banner. (`forecast_ui.py`, lines 199–205, 229–239; `forecast_exports.py`, `export_zones` and `_patrol_pdf`, lines 17–75)

**Failure modes.** Missing report/manifest prompts for a completed run. Other caught file, value and key errors display a message. Empty patrol layers or tiers display an info message. The renderer checks generation tags for the displayed rasters, with no manifest digest check for the patrol layer. (`forecast_ui.py`, lines 39–51, 55–78, 177–188, 217–239)

**Randomness and parallelism.** No seed or model worker settings in the forecast renderer. Python renders saved artifacts; availability of the OpenStreetMap basemap is **UNKNOWN** without a working tile connection. (`forecast_ui.py`, lines 91–110, 208–239)

## Part 2 · Feature catalog and exact target

All feature columns entering estimators are float32 and follow the order below. “Full models” means MAIN, THREE, full logistic, HGB, optional blend and optional refit. The one-feature baselines use only their named column, and an ablation uses every supplied column except the named one. Forest edge means distance to the nearest *known non-tree* pixel. Distances share `D(mask)=min(20000,10*distance_transform_edt(~mask))` at the sampled cells, with 20,000 m if there is no target. (`forecast_features.py`, lines 24–32, 86–99, 191–225; `forecast_model.py`, `fit_benchmarks`, lines 322–335)

| Predictor(s) | Formula, window or source | Builder and availability |
|---|---|---|
| `d_edge` | `D(inside & known_cover & non-tree)`, anchor season | `anchor_predictors/_distance`, `forecast_features.py` lines 86–90, 196–204. Core; also edge-only baseline. |
| `d_built` | `D(inside & built class 6)`, anchor season | `anchor_predictors`, lines 200–204. Core. |
| `d_boundary` | `D(rasterized analysis boundary)`; all touched cells | `anchor_predictors`, lines 202–204. Core. |
| `slope`, `elevation` | NASADEM-derived slope in degrees and elevation in metres; bands 7 and 6 | `_export_year`, `forecast_data.py` lines 74–79; `anchor_predictors`, `forecast_features.py` lines 205–216. Core. |
| `aspect_sin`, `aspect_cos` | Sine and cosine of radians converted from aspect degrees, band 8 | `anchor_predictors`, `forecast_features.py` lines 211–216. Core. |
| `hist_loss_rate` | Earlier adjacent tree→known non-tree transitions divided by earlier adjacent tree→known-class opportunities; −1 for none | `_prior_features`, `forecast_features.py` lines 116–145. Core, up to five seasons strictly before the anchor. |
| `ndvi`, `nbr`, `bsi` | Respectively `R(B8,B4)`, `R(B8,B12)`, `R(B11+B4,B8+B2)`; `R(a,b)=(a−b)/(a+b)` when `a+b>10⁻⁷`, otherwise 0 | `_ratio/_indices`, `forecast_features.py` lines 93–99, 205–216. Core, anchor season. |
| `ndvi_trend`, `nbr_trend`, `bsi_trend` | Slope over valid earlier seasons versus `t=year−anchor`: `[Σ(tz)−ΣzΣt/n]/[Σt²−(Σt)²/n]`; zero if denominator ≤0 | `_prior_features`, `forecast_features.py` lines 119–143. Core, up to five strictly earlier seasons. |
| `ndvi_std`, `nbr_std`, `bsi_std` | `sqrt(max(0,Σz²/n−(Σz/n)²))`, with `n=max(valid_count,1)` | `_prior_features`, `forecast_features.py` lines 119–143. Core, same history. |
| `history_years` | Count of years in that history with all five finite non-nodata reflectance bands | `_valid_spectrum/_prior_features`, `forecast_features.py` lines 102–109, 119–132, 145–146. Core. |
| `rain_anomaly` | Prior calendar-year relative CHIRPS anomaly in band 11 | `_export_year/acquire_live_inputs`, `forecast_data.py` lines 75–79, 134–135; `anchor_predictors`, `forecast_features.py` lines 211–216. Core. |
| `horizon_years` | Initially 0; endpoint minus anchor in training, 3 for evaluation and map | `anchor_predictors`, `forecast_features.py` lines 215–225; `_train_samples/_evaluate/run_forecast`, `forecast_pipeline.py` lines 106–123, 143–146, 430–438. Core. |
| `d_road` | `D(all-touched rasterized dated roads)`, after projecting to the grid | `read_roads/anchor_predictors`, `forecast_features.py` lines 35–50, 217–225. Optional; also road-only baseline. |
| `built_fraction_100m`, `built_fraction_250m`, `built_fraction_500m` | Anchor known built/known land in constant-zero-padded square windows of 11, 25, 51 pixels, respectively; −1 for empty denominator | `_neighborhood_ratio/_extra_predictors`, `forecast_features.py` lines 29–32, 149–160. Extra flag only. |
| `forest_loss_rate_100m`, `forest_loss_rate_250m`, `forest_loss_rate_500m` | Same windows. Numerator is trees at anchor−2 that are known non-trees at anchor−1; denominator is those earlier trees with known later class. −1 for missing history or zero denominator | `_extra_predictors`, `forecast_features.py` lines 149–174. Extra flag only. |
| `ndvi_slope_last_3` | Anchor minus valid anchor−1 NDVI, overridden by `(anchor−anchor−2 NDVI)/2` where the older observation is valid; zero if no prior value is valid | `_extra_predictors`, `forecast_features.py` lines 162–187. Extra flag only. |
| `ndvi_declines_last_3` | Count strict NDVI decreases across the two adjacent season pairs, only with valid red/NIR for each prior member | `_extra_predictors`, `forecast_features.py` lines 162–187. Extra flag only. |
| `anchor_toa` | Anchor band 9 as 0/1. Separate from the evaluation flag that ORs anchor, history and endpoint | `anchor_predictors/_extra_predictors`, `forecast_features.py` lines 188, 196–207, 225; `_evaluate`, `forecast_pipeline.py` lines 138–141. Extra flag only. |

**Pixel and label rules.**

- **Anchor, train/test/map.** Inside the analysis mask, all five reflectances must be finite and different from −9999, terrain bands must be finite and non-nodata, TOA must be 0/1 and land class must equal 1. Rain is checked after selection; one nonfinite or nodata rain value aborts that anchor. Known cover for nearby distances requires an inside pixel with class in 0–8; unknown cover does not become a non-tree edge. Historical spectral moments require all five bands, whereas historical loss opportunities require earlier tree and later valid class only. Optional recent NDVI tests just red/NIR. (`forecast_features.py`, lines 102–146, 157–187, 191–225)
- **Default endpoint.** Require land class in 0–8 and TOA 0/1. Label 1 iff class 6, otherwise 0. Classification is checked at the endpoint; intermediate built states do not determine the default label. (`forecast_features.py`, `_endpoint/labeled_outcomes`, lines 228–249, 266–289)
- **Optional training rule.** With a probability threshold, require TOA 0/1 and built-band value in [0,1], assign 1 at or above threshold. This rule does not require valid argmax class. Persistence combines `observed & (~positive | next_observed)` and `positive & next_positive`, using the same chosen rule for both years. If follow-up falls beyond the cutoff or its file is absent, use only the endpoint. Diagnostics count changes on jointly eligible rows and record eligible rows removed/added. The test path always uses the default rule. (`forecast_features.py`, lines 243–289; `forecast_pipeline.py`, lines 102–105, 136–146)
- **Final inclusion.** Training applies the per-transition thinning and class quota. Test drops unobserved endpoints and optionally samples negatives. Map includes every eligible 2026 anchor without an endpoint check. Patrol uses map ranks ≥80; low ranks still exist in the TIFF. (`forecast_features.py`, lines 292–318; `forecast_pipeline.py`, lines 106–123, 139–146, 192–204, 430–452)

## Part 3 · Model inventory and fit counts

The counts below count classifier fits, including the pilot and the Platt logistic fits. A forest counts as one fit here; its constituent trees are counted separately. `StandardScaler` is an additional fitted transform in each scaled logistic pipeline. In the inspected environment, scikit-learn was 1.9.1. Other library versions can supply different inherited defaults. (`forecast_model.py`, lines 139–148, 171–186, 245–259, 294–335)

### Candidate configurations

All use `RandomForestClassifier`, `random_state=42` and the resolved workers. The constructor leaves other settings to scikit-learn, including Gini, bootstrapping on, `min_samples_split=2` and no OOB score in the inspected version. (`forecast_model.py`, lines 17–23, 171–172; runtime `get_params()`)

| Candidate | Trees | Max depth | Min leaf | Max features | Class weight |
|---|---:|---:|---:|---|---|
| 1 | 200 | 12 | 4 | sqrt | None |
| 2 | 300 | 18 | 8 | .7 | balanced_subsample |
| 3 | 400 | None | 12 | sqrt | balanced |
| 4 | 500 | 10 | 16 | .8 | None |

### Inventory

In the table, MAIN training means the 12 horizon-1/2/3 TRAIN cohorts and THREE means only the three horizon-3 TRAIN cohorts. Full and fold row counts for both synthetic configurations appear in Part 4. Only the rows marked comparison or primary finals are evaluated in TEST. (`forecast_features.py`, lines 18–22; `forecast_pipeline.py`, lines 309–347; `forecast_model.py`, lines 175–189)

| Role | Algorithm and size | Input and creation step | Persistence |
|---|---|---|---|
| Block pilot | `StandardScaler → LogisticRegression(max_iter=400)`, 0 trees | First usable MAIN 500 m training fold, Step 5; `residual_block_size`, `forecast_model.py` lines 139–148 | Discarded. |
| MAIN selection | Four candidates, one RF clone per fold per candidate | MAIN fold rows, Step 5; `select_forest/crossfit`, lines 175–229 | Scores/parameters reported, models discarded. |
| THREE selection | Same grid; separate winner | THREE fold rows, Step 5; same functions/lines | Scores/parameters reported, models discarded. |
| MAIN and THREE calibration folds | Selected full-count RF, one per fold only if OOF cannot be reused | Corresponding TRAIN set, Step 6; `calibrate`, lines 245–251 | Discarded; default does not repeat these fits. |
| MAIN and THREE Platt fits | `LogisticRegression()`, 0 trees, one transformed predictor | Three-year OOF rows of corresponding model, Step 6; `calibrate`, lines 250–259 | Both parameter sets in report; forecast calibration fields in joblib. |
| `multi_horizon_rf` | Full RF with MAIN winner | All MAIN rows, Step 6; `run_forecast`, `forecast_pipeline.py` lines 325–327 | Evaluated and saved for forecast by default. |
| `three_year_only_rf` | Full RF with THREE winner | All THREE rows, Step 6; same lines | Evaluated, then discarded. |
| `hist_gradient_boosting` | `HistGradientBoostingClassifier(max_iter=100, random_state=42)`; observed 100 binary boosting trees in both synthetic cases | All MAIN rows/features, Step 6; `hgb_classifier/fit_benchmarks`, `forecast_model.py` lines 294–295, 322–335 | Comparison only. |
| `logistic_regression`, `d_edge_only`, optional `d_road_only` | One scaled logistic per name, `max_iter=400`, 0 trees | All MAIN rows; all columns, edge only, or road only, Step 6; `fit_benchmarks`, lines 322–331 | Comparisons only. |
| `without_d_edge`, `without_d_built`, `without_d_boundary`, `without_slope`, `without_hist_loss_rate`, optional `without_d_road` | One selected MAIN RF per name | All MAIN rows, drop named column, Step 6; `fit_benchmarks`, lines 332–335 | Comparisons only. |
| Sensitivity forests | MAIN settings, one per usable fold per size | MAIN folds for 1/2/5 km, Step 6; `block_sensitivity`, lines 280–291 | Discarded; metrics/intervals only. |
| Optional `rf_hgb_ensemble` | Wrapper averages fitted MAIN and HGB; fresh RF and HGB per ensemble fold, plus one Platt fit | All MAIN rows for component finals; MAIN folds and three-year OOF rows for calibration, Step 6; `AveragedClassifier`, lines 298–319; `run_forecast`, `forecast_pipeline.py` lines 331–343 | Comparison only; wrapper itself needs no extra final fit if HGB already exists. |
| Optional forecast-only refit | Selected MAIN RF plus its own RF calibration fold fits and Platt fit | Expanded 27 labeled transitions through 2026, Step 8; `run_forecast`, `forecast_pipeline.py` lines 410–442 | Saved instead of clean MAIN; no held-out metrics for the refit. |

The installed HGB defaults inspected include log loss, learning rate .1, max 31 leaves, min leaf 20 and automatic early stopping. Both inspected synthetic training sets produced 100 iterations with one tree each. Scaled logistic and Platt use the installed logistic defaults apart from the explicit iteration override for scaled logistic; the inspected solver is LBFGS and `C=1`. **UNKNOWN** is the actual HGB iteration count on a different input, and the actual selected forest counts before that input is processed. (`forecast_model.py`, lines 146, 254, 294–295, 322–335; runtime `get_params()` and in-memory HGB fits)

### Arithmetic

Let `Fm,F3` be usable MAIN/THREE selection folds; `S` the sum of usable sensitivity folds; `Tm,T3` the selected fitted RF tree counts; `P` 1 if the pilot fits and 0 otherwise; and `R` 1 if dated road predictors are present. For a successful default run the number of classifier fits is `P + 4*(Fm+F3) + 2 Platt + 2 finals + (8+2*R) benchmarks + S`. Default calibration reuses winning OOF, so repeated calibration RF fits contribute zero. RF trees are `1400*(Fm+F3) + (6+R+S)*Tm + T3`; add the actual binary HGB iterations for combined tree count. The formulas follow the four tree counts, the two main fits, one HGB, `2+R` logistic benchmarks and `5+R` ablation forests. (`forecast_model.py`, lines 17–23, 119–148, 175–259, 280–295, 322–335; `forecast_pipeline.py`, lines 313–347)

| Stage | Synthetic using default 5,000 cap | Synthetic using explicit 600 cap |
|---|---:|---:|
| Pilot | 1 classifier, 0 trees | 1 classifier, 0 trees |
| MAIN selection, 6 folds | 4×6 = 24 RF fits, 8,400 trees | 24 RF fits, 8,400 trees |
| THREE selection, 6 folds | 24 RF fits, 8,400 trees | 24 RF fits, 8,400 trees |
| Calibration | 2 logistic fits, 0 refitted RF trees | 2 logistic fits, 0 refitted RF trees |
| Primary finals | 2 RF fits, 500+500 trees | 2 RF fits, 500+500 trees |
| Benchmarks, roads present | 10 fits = 6 RF + 3 logistic + 1 HGB; 3,000 RF + 100 HGB trees | Same |
| Sensitivity | 5+0+0 = 5 RF fits, 2,500 trees | Same |
| **Total** | **68 classifier fits; 23,300 RF + 100 HGB = 23,400 trees** | **68 classifier fits; 23,400 trees** |

Both synthetic computations use 500 m selection blocks and candidate 4 for both winners. The 5,000-cap counts are **INFERRED** from reproduced folds and selected winners plus the code's fit loops, with HGB's count observed in memory. The 600-cap winners, CV and sensitivity agree with the existing report. Four scaler fits sit inside the 68 classifier fits. Both runs have 61 RF fits, six logistic fits and one HGB fit. Exact counts with arbitrary live/precomputed inputs are **UNKNOWN** without their cohort rows, dated-road availability, surviving folds and winners. (`forecast_model.py`, lines 119–168, 192–229, 280–335; `forecast_pipeline.py`, lines 313–347; saved evaluation report and read-only reproduction)

With a reduced selection budget, sum each candidate's capped tree count per fold; if the winning OOF cannot be reused, add the applicable MAIN/THREE calibration fold fits. Skipping benchmarks removes those fits; skipping sensitivity removes `S`. The ensemble adds `2*Fm` underlying fold classifier fits and one logistic Platt fit, plus a full HGB fit if absent. The refit adds its usable fold count plus one Platt and one full RF. Bootstrap replicates, TEST evaluation and forecast inference fit zero classifiers; the optional ensemble wrapper is not an additional trained tree ensemble on top of its two components. (`forecast_model.py`, lines 192–229, 245–291, 298–319, 338–360; `forecast_pipeline.py`, lines 318–347, 410–438)

### What one pixel passes through

An eligible TEST row in either synthetic configuration goes through **12 parallel estimator paths**: eight RFs (MAIN, THREE, six ablations), three logistic benchmarks, one HGB. Each RF uses 500 trees in these runs, for 4,000 RF tree predictions on that row. Only MAIN and THREE get their own Platt transformation. The ensemble, if enabled, adds a scored comparison path with its own calibration over two existing final component models; its wrapper calls both components to form the mean. With dated roads absent the unskipped benchmark total decreases by two. No blending occurs across the default TEST comparisons. (`forecast_model.py`, lines 241–242, 312–335, 338–360; `forecast_pipeline.py`, lines 150–155, 325–343)

A 2026 forecast row goes through **one selected RF and one scalar calibration**. The percentile rank is a group operation over all eligible forecast probabilities. Variance uses the same raw tree outputs; changing the forecast via refit replaces the one RF and its calibration. (`forecast_model.py`, lines 241–242, 338–360; `forecast_pipeline.py`, lines 410–442)

```text
TEST row ─┬─ MAIN RF mean  ── MAIN calibration  ── MAIN metrics
          ├─ THREE RF mean ── THREE calibration ── THREE metrics
          └─ each benchmark independently       ── its own metrics

2026 row ── MAIN (or refit) trees ─┬─ mean ── calibration ── probability ── rank over all rows
                                   └─ raw tree variance ─────────────────── uncertainty band
```

## Part 4 · Data shape and volume

The synthetic inputs contain 11 arrays of `[11,144,144]` float32 bands, corresponding to 20,736 cells per year and 207.36 grid hectares. Both synthetic configurations include the same dated road column for 21 features. Arbitrary input height/width and usable forest count are **UNKNOWN** without the bundle. The configured default permits at most `12*5000=60,000` sampled rows and `3*5000=15,000` three-year rows before class/spacing constraints. (`forecast_data.py`, lines 28–37, 222–268; `forecast_features.py`, lines 18–32, 292–318; `forecast_pipeline.py`, lines 297–310, 473–474)

| TRAIN transition | Eligible/observed synthetic forest | Positive before thinning | Kept at 600 | Kept at 5,000 |
|---|---:|---:|---:|---:|
| 2016→2017 | 18,642 | 227 | 332 | 332 |
| 2016→2018 | 18,642 | 444 | 492 | 492 |
| 2016→2019 | 18,642 | 634 | 600 | 600 |
| 2017→2018 | 18,415 | 217 | 328 | 328 |
| 2017→2019 | 18,415 | 407 | 476 | 476 |
| 2017→2020 | 18,415 | 629 | 600 | 606 |
| 2018→2019 | 18,198 | 190 | 276 | 276 |
| 2018→2020 | 18,198 | 412 | 454 | 454 |
| 2018→2021 | 18,198 | 624 | 586 | 582 |
| 2019→2020 | 18,008 | 222 | 310 | 310 |
| 2019→2021 | 18,008 | 434 | 492 | 492 |
| 2020→2021 | 17,786 | 212 | 312 | 312 |
| **MAIN rows** | | | **5,258** | **5,260** |
| **THREE rows** | | | **1,786** | **1,788** |

Counts use the saved 600 report and in-memory `_train_samples()` reproduction. Each retained cohort is 1:1. A higher cap can reduce an individual cohort count because class quotas affect the order in which greedily selected points reserve space (**INFERRED**, observed for 2018→2021). (`forecast_pipeline.py`, lines 86–126; `forecast_features.py`, lines 292–318)

| Data at fit/evaluation | 600 cap | 5,000 synthetic cap |
|---|---|---|
| MAIN / THREE feature matrices | 5,258×21 / 1,786×21 | 5,260×21 / 1,788×21 |
| Pilot fit rows | 2,781 | 2,784 |
| MAIN fit rows per selection fold | 2781, 1555, 1819, 1613, 2558, 2781 | 2784, 1558, 1819, 1616, 2557, 2784 |
| THREE fit rows per selection fold | 947, 531, 626, 552, 881, 947 | 948, 534, 626, 555, 880, 948 |
| 1 km sensitivity fit rows | 675, 53, 3219, 1849, 3219 | 677, 53, 3219, 1849, 3219 |
| TEST 2021→2024 / 2022→2025 / 2023→2026 | 17,574 / 17,375 / 17,187 | Same input masks and counts |
| Pooled TEST / observed events | 52,136 / 1,608 | Same input masks and counts |
| 2026 forest for map | 16,680 pixels, 166.80 ha | Same input mask and count |

The TEST event totals are 557, 544 and 507 respectively. At full evaluation each variant scores all eligible rows for its cohort. The 5,000 TEST/map counts follow from using the same source and eligibility rules (**INFERRED**), not from a 5,000-cap end-to-end run. The 600 saved manifest reports 16.68 high-risk hectares and 35 high-priority zones. (`forecast_model.py`, lines 119–148; `forecast_pipeline.py`, lines 136–176, 430–459; saved 600 evaluation/manifest and in-memory fold counts)

## Part 5 · Cost analysis

These are exclusive wall times from the existing `.cache/forecast-final-default/stage_timings.json` for 600 samples. No new output run was needed. (`performance.py`, `StageRecorder`, lines 22–45; `forecast_pipeline.py`, lines 504–528)

| Stage | Seconds |
|---|---:|
| Data acquisition | 0.565 |
| Validation | 0.493 |
| Train sample construction | 0.545 |
| RF selection | 47.442 |
| Calibration | 0.004 |
| Primary fits | 5.242 |
| Benchmarks | 25.739 |
| Block sensitivity | 9.511 |
| TEST evaluation | 6.143 |
| Forecast inference | 0.472 |
| Raster output | 0.044 |
| Zone construction / serialization | 0.092 / 0.045 |
| Other | 0.861 |
| **Total** | **97.199** |

**INFERRED compute cost.** Selection grows 16,800 trees in the inspected run; benchmarks add 3,000 forest trees and 100 boosting trees; sensitivity adds 2,500 trees plus bootstrap metric calculations. TEST evaluates 12 variants per row rather than one, and its effective workload grows with observed region area. Calibration is cheap with OOF reuse and can require substantial extra fitting with reduced selection settings. (`forecast_model.py`, lines 175–229, 245–291, 322–360; `forecast_pipeline.py`, lines 150–176, 313–347)

**INFERRED memory and I/O cost.** Live downloads, tile normalization, merge and file hashing can dominate cold-cache I/O; there is still yearly copy-and-hash and a full input hash on a warm run. Anchor and prior-feature arrays, EDT grids, optional neighborhood filters and pooled scores scale with region size. Pilot pairs scale quadratically, capped at 1,279,200 pairs for 1,600 rows. Forecast prediction avoids a trees×pixels buffer, but still holds the full feature matrix and output vectors/rasters. **UNKNOWN** are real-data wall time, peak RAM and provider latency, which were not measured here. (`gee_pipeline.py`, lines 106–126, 305–404; `forecast_data.py`, lines 97–121; `forecast_features.py`, lines 106–188, 191–225; `forecast_model.py`, lines 147–152, 338–360; `forecast_pipeline.py`, lines 150–176, 350–357, 444–453)

## Part 6 · Gaps and risks

- **TEST metadata is read before fitting.** Validation checks all 11 years' reflectance and TOA before training. The 2021 season is both a TRAIN endpoint and a TEST anchor. Fold grouping is repeated spatial CV across TRAIN cohorts, with no separate year purge inside CV. TEST regions can overlap in space across dates, and the pooled unit is a pixel-period. The refit intentionally uses later outcomes after clean evaluation. **INFERRED:** evaluation measures temporal transfer within this area, not geographical independence or accuracy of the refit. (`forecast_data.py`, lines 169–219; `forecast_features.py`, lines 18–22; `forecast_model.py`, lines 119–136; `forecast_pipeline.py`, lines 297–311, 374–381, 410–429)
- **Dates and provenance are limited by the data contract.** The pipeline checks date metadata it builds and the dates asserted by the road JSON. Input validation does not independently establish acquisition dates or prove that a precomputed manifest's declared provenance is correct. Live uses a current WDPA boundary for all years. **INFERRED:** if geometry or asserted road dates encode later information, date checks alone will not detect it. (`feature_policy.py`, lines 24–41; `forecast_features.py`, lines 35–83; `forecast_data.py`, lines 156–219; `gee_pipeline.py`, lines 168–206)
- **2016–2018 differs in source and history.** TOA fill is allowed only up to 2018. One B8-derived flag represents provenance even though fills can differ by band. No minimum SR reflectance observation count is imposed by the annual SR reducer. 2016 has no spectral history; zero trend/SD and a −1 historical loss rate represent unavailable support. **INFERRED:** sensor regime and missing history may affect spatial/temporal comparisons. (`forecast_data.py`, lines 51–73, 205–217; `forecast_features.py`, lines 106–146)
- **Target and calibration limits.** The label is satellite-classified forest to endpoint built, with no legal label or ground truth. Experimental training labels intentionally differ from default TEST labels. Missing follow-up can revert to endpoint-only persistence. Calibration assumes the observed TRAIN base rate is useful later; its slope is unconstrained. Stable top-area selection breaks equal-score ties by input order; the map instead uses average ranks. **INFERRED:** under shift, calibration and the top-area interpretation need separate scrutiny. The UI label “Average Forecast Confidence” refers to tree agreement. (`forecast_features.py`, lines 228–289; `forecast_model.py`, lines 44–91, 241–259; `forecast_pipeline.py`, lines 136–155, 436–459; `forecast_ui.py`, lines 97–102)
- **Documentation and behavior differ in a few places.** The README says the manifest publishes last, but CLI writes timing JSON afterward. The model card describes gain/lift and reliability per test cohort without stating they are emitted only for calibrated models. Its training-balance and cutoff descriptions describe defaults and do not mention changed ratios or the optional production refit. The exporter docstring calls the grid “native 10 m,” but the code sets an export grid and adds source bands from different collections; the README distinguishes grid spacing from effective source resolution. The precomputed-mode boundary error text also appears if the flag is given in synthetic mode. (`README.md`, lines 43, 55; `MODEL_CARD.md`, forecast section lines 60–72; `forecast_pipeline.py`, lines 155–159, 410–428, 500–501, 528; `forecast_data.py`, lines 74–82, 124–126)
- **Operational fallbacks and partial saves.** OSM failure may leave an empty patrol road layer, absent distance targets become 20 km, invalid requested ESZ is rejected after the helper's proxy write, and absent pilot folds use 500 m immediately. The cache key does not identify upstream collection revisions and the dashboard does not recompute manifest file digests. Metrics may exist even if later forecast writing fails. **UNKNOWN:** real-data model skill, real cache hit rate, and whether later provider data revisions affect a given run. (`gee_pipeline.py`, lines 190–206, 407–428; `forecast_features.py`, lines 86–90; `forecast_model.py`, lines 139–168; `forecast_data.py`, lines 85–121, 130–133; `forecast_pipeline.py`, lines 384–465; `forecast_ui.py`, lines 39–51)

## Part 7 · One-page summary

1. Run the forecast CLI with a required input mode and output folder. (`forecast_pipeline.py`, `main`, lines 468–492)
2. It uses eleven January–April rasters on a common 10 m grid. (`forecast_data.py`, `_export_year/validate_inputs`, lines 46–82, 156–219)
3. Synthetic mode makes deterministic demo data with seed 42. (`forecast_data.py`, `generate_demo`, lines 222–268)
4. Training uses twelve transitions with outcomes through 2021. (`forecast_features.py`, `TRAIN`, lines 18–19)
5. A positive is an observed tree-to-built endpoint transition under the default rule. (`forecast_features.py`, `anchor_predictors/_endpoint`, lines 191–199, 228–249)
6. Points are spaced within each transition and balanced by default. (`forecast_features.py`, `thin_sample`, lines 292–318)
7. Buffered spatial folds compare four Random Forest settings separately for all horizons and three-year-only data. (`forecast_model.py`, `buffered_folds/select_forest`, lines 119–136, 192–229)
8. Each winner gets a probability adjustment from three-year out-of-fold scores. (`forecast_model.py`, `calibrate`, lines 245–259)
9. The later three-year periods compare the two forests and their benchmarks. (`forecast_pipeline.py`, `_evaluate`, lines 129–176)
10. Both inspected synthetic settings yield **68 classifier fits and 23,400 trained trees**, with data-dependent counts elsewhere. (Part 3; `forecast_pipeline.py`, lines 311–347; `forecast_model.py`, lines 139–148, 175–335)
11. MAIN alone drives the default forecast. An optional refit takes its place after evaluation is saved. (`forecast_pipeline.py`, `run_forecast`, lines 372–442)
12. The map ranks eligible 2026 forest for a three-year horizon; the variance band measures disagreement across its trees. (`forecast_model.py`, `predict`, lines 338–360; `forecast_pipeline.py`, lines 430–452)
13. Find the estimator and evaluation in `model/`; map TIFFs, patrol GeoJSON, manifest and timing JSON are in the run root. (`forecast_pipeline.py`, lines 384–465, 528)
14. Streamlit reads those saved forecast files and can export patrol selections; it does not fit the forecast. (`forecast_ui.py`, `render_forecast_tabs/_patrol_tab`, lines 177–239)
15. Synthetic metrics verify execution on simulated data. Real model skill remains **UNKNOWN** in this review. (`forecast_data.py`, `generate_demo`, lines 222–268; `MODEL_CARD.md`, forecast evidence section)
