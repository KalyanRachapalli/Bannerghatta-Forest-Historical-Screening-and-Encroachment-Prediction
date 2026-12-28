# Streamlit feature inventory

Each row is one feature group. Related controls are listed together so they can be checked against the source. P = precomputed, D = display calculation, X = original execution or write action, C = conditional on the selected run.

| ID | Features and behavior | Source | Data and dependencies | Availability | New destination / approach |
|---|---|---|---|---|---|
| 01 | Project title, study scope, provenance banner and scientific warnings | app.py main; forecast_ui.render_forecast_tabs | Run config, forecast manifest | P/C | Overview and persistent provenance line |
| 02 | Input mode, masked GEE project, local bundle path, optional ESZ upload and configured boundary | app.py main sidebar | Earth Engine credentials, bundle, official polygon | X/C | Original app instructions |
| 03 | First/second dates, season matching and observation-window help | app.py main sidebar | Date inputs, composition settings | X/P | Saved comparisons by actual dates; new dates in original app |
| 04 | Vegetation and built change thresholds, robust MAD toggle | app.py main sidebar | Screening configuration | X/P | Run details and original app |
| 05 | Medium/high rank sliders, park and buffer toggle | app.py main, _classified_overlay | Percentile raster and boundaries | D | Overview layer controls and rank display filters |
| 06 | Pixel size, transition horizon, training samples and current road toggle | app.py main sidebar | Pipeline/model settings | X/P | Run details and original app |
| 07 | Run, live download opt-in, progress, cancel, saved-live load, cache clear, cache/error/wait messages | app.py main, _show_live_job | Worker, run cache | X/C | Saved run selector and original app |
| 08 | Overview change areas, usable imagery and high zone count | app.py main, _usable_coverage_percent | Screening arrays, boundary and overview outputs | P/D | Overview summary and historical quality |
| 09 | Overview/historical maps, layers, legend, pan/zoom and feature inspection | app.py _render_map | Boundaries, screening GeoJSON, rank raster | P/D | Overview/Historical maps |
| 10 | Seasonal/monsoon/low-coverage warnings, 31/61/91-day shares and mask | app.py _quality_summary, _low_coverage_overlay | Run config, data_quality.tif | P/D/C | Historical quality and map |
| 11 | Create reviewer sample with seed/per-stratum count, CSV/GeoJSON/design and guide | app.py main; validation_sampling.py | Candidate map, sample artifacts | X/P/C | Existing downloads; creation in original app |
| 12 | Reviewer point selector, annual image chips, point metadata and label form | app.py _annual_review_chip, main | Reviewer sample, annual composites; forms | X/D/C | Original app |
| 13 | Upload labels/design, build report; review status, counts, scenarios, accuracy, intervals and metrics | app.py main; validation_report.py | Independent reference labels/report | X/P/C | Saved report in Validation; submission in original app |
| 14 | Historic areas/coordinates and polygon downloads, change-summary CSV | app.py _change_summary_csv, main | Candidate and persistent GeoJSON, run config | P/D/C | Historical, Downloads |
| 15 | Hansen diagnostics and comparison cautions | app.py main | screening/hansen_comparison.json; optional model diagnostics | P/C | Historical diagnostics |
| 16 | Annual persistence and MAD sensitivity, counts and explanations | app.py main | Persistence and threshold JSON | P/C | Historical diagnostics |
| 17 | Candidate cause notes with fire/B12 caveats | app.py _cause_display_rows | GeoJSON properties, cause status and evidence | P/D/C | Polygon inspection and Historical diagnostics |
| 18 | Model availability/schema notes, synthetic warning, predictive scope and road caveats | app.py main | Model metadata, configuration | P/C | Model insights / Validation |
| 19 | TOA strata, annual coverage and temporal feature importance | app.py main | TOA JSON/CSV, annual coverage and importance | P/C | Spectral and Validation |
| 20 | Separate change types, eligible domains, metrics and raster exports | app.py main | Model metrics and two separate rank rasters | P/C | Insights and rank layers |
| 21 | Impurity/permutation feature importance chart | app.py main | feature_importance JSON/CSV | P/C | Model insights |
| 22 | Tree spread and bivariate rank uncertainty with exports | app.py main | Model uncertainty and bivariate TIFF | P/C | Rank layers, Downloads |
| 23 | Spatial CV metrics/design, baselines, ablations, gain/lift, block sensitivity | app.py main | model_metrics.json, model comparison CSV | P/C | Validation charts and tables |
| 24 | Temporal split comparisons, leakage guard and data limitations | app.py main | temporal_evaluation.json | P/C | Validation |
| 25 | Historical priority map/list, row selector, evidence card and annual polygon NDVI | app.py main, _polygon_ndvi_series | Ranked zones, annual composites, review artifacts | P/D/C | Patrol map/list; dynamic evidence series in original app |
| 26 | Historical field GeoJSON/KML/GPX/PDF and road/buffer caveats | app.py main; field_exports.py | Ranked polygons with saved distances | P/D/C | Patrol and Downloads |
| 27 | CHIRPS totals, drought warning and study limitations | app.py main | rainfall_context.json | P/C | Historical / Methodology |
| 28 | Forecast folder, completion/schema/generation and error states | forecast_ui.render_forecast_tabs, _reports | Forecast manifest, evaluation and TIFF tags | P/C | Forecast catalog and status |
| 29 | Forecast rank/probability/rank × uncertainty layer, map, legend, high-risk area, zone count, tree agreement and ESZ | forecast_ui._forecast_tab, _overlay | Tagged forecast TIFFs and manifest stats | P/D/C | Forecast map, cards and display threshold |
| 30 | Forecast importance and dated-road caveat | forecast_ui._forecast_tab | driver_importance, feature_names | P/C | Insights |
| 31 | Evaluation provenance, label rules, predictors, training/test cohorts, pooled cards and intervals | forecast_ui._accuracy_tab | forecast_evaluation.json and manifest | P/C | Forecast Validation |
| 32 | Benchmarks, horizon gain, reliability, gain/lift, ablations, TOA, block sensitivity | forecast_ui._accuracy_tab | Forecast evaluation | P/C | Forecast Validation |
| 33 | Forecast tier selection, first 20 ranked rows, positions, probability, rank, uncertainty and distances | forecast_ui._patrol_tab | forecast_patrol_zones.geojson | P/D/C | Patrol, synchronized rows and map |
| 34 | Forecast tier GeoJSON/KML/GPX/PDF exports | forecast_ui._patrol_tab; forecast_exports.py | Selected tier of saved zones and provenance | D/C | Patrol |
| 35 | Saved metadata, model/run settings, timings and artifact provenance | run_metadata.py; core/pipeline.py; forecast_pipeline.py | Config, manifests, timing JSON | P/C | Methodology, Runs and downloads |
| 36 | Before/after imagery and saved spectral indices | app.py reviewer chips; screening.py saved arrays; input sidecars | NIR/red/SWIR raster bands, screening NPZ | P/D/C | Spectral Explorer and annual year picker |

The inspection found no Review 1 deck among project files. Navigation follows the two pipeline workflows. Forecast catalogs contain saved synthetic runs and the inspected run directories contain no completed REAL forecast manifest.
