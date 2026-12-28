# Feature parity

Verification abbreviations: B = exercised in Chromium; A = compared with or exercised against a saved artifact; S = inspected code/source or checked documentation; O = available in original Streamlit. Tests cover representative runs. See the verification report for exact checks.

| Inventory | Original feature and source | Web destination | Status | Verification and limits |
|---|---|---|---|---|
| 01 | Scope and provenance, app.py / forecast_ui.py | Header and Overview | Fully implemented | B; synthetic runs require opt-in and retain the banner |
| 02 | Input mode, GEE identifier, bundle and ESZ upload, app.main | Pipeline & runs | Accessible through original Streamlit application | S/O; new ingestion and credentials stay in Streamlit |
| 03 | Date and season controls, app.main | Change screening | Implemented with equivalent interaction | B; actual saved date pairs in viewer; new composites and season settings in Streamlit |
| 04 | Screening thresholds and MAD, app.main | Change screening and Runs | Accessible through original Streamlit application | S/O; existing thresholds and sweep are inspectable, editing them requires original processing |
| 05 | Priority cutoffs and boundary toggle, app._classified_overlay | Overview map | Implemented with equivalent interaction | A/B; sliders recolor the saved rank; saved patrol files retain their own thresholds |
| 06 | Pixel size, transition, samples and roads, app.main | Pipeline & runs | Accessible through original Streamlit application | S/O; saved flags shown |
| 07 | Run, permission, progress, cancellation and cache actions, app.main / _show_live_job | Pipeline & runs | Accessible through original Streamlit application | S/O; viewer can select saved runs and reports missing outputs |
| 08 | Overview metrics, run_config, app._usable_coverage_percent | Overview | Fully implemented | A/B; counts from saved polygons, coverage from original helper |
| 09 | Main and historical maps, app._render_map | Overview and Change screening | Implemented with equivalent interaction | A/B; project layers work offline, original online basemap remains in Streamlit |
| 10 | Coverage, windows and warnings, config/data_quality | Change screening | Fully implemented | A/B; saved metadata and optional mask |
| 11 | Reviewer sample generation/downloads, validation_sampling.py | Downloads / Validation | Partially implemented | S/O; saved sample and guide are downloadable when present. Creation and seed/sample controls remain in Streamlit |
| 12 | Reviewer chips, point selector and form, app.main | Original Streamlit | Accessible through original Streamlit application | S/O; this read-only viewer has no reviewer data entry or per-point chip form |
| 13 | Review labels, design and area-adjusted report, validation_report.py | Model validation | Partially implemented | S/O; saved report inspectable. Uploads, edits and recomputation remain in Streamlit. Independent reviewer evidence depends on supplied labels |
| 14 | Change summaries and polygons, app._change_summary_csv and GeoJSON | Historical / Downloads | Fully implemented | A; original summary helper and byte-for-byte GeoJSON |
| 15 | Hansen comparison, saved diagnostics | Change screening | Implemented with equivalent interaction | B/S; saved diagnostic details and downloads |
| 16 | Persistence and MAD sensitivity, screening outputs | Change screening | Implemented with equivalent interaction | B/S; persistent layers and expandable saved summaries |
| 17 | Candidate cause notes, app._cause_display_rows | Change screening | Implemented with equivalent interaction | S; polygon popups expose saved attributes, plus availability report |
| 18 | Model scope, schema and road notes, model metadata | Insights / Validation | Implemented with equivalent interaction | A/B; does not deserialize a saved fitted estimator to render results |
| 19 | TOA strata, coverage, temporal importance, saved JSON | Explorer, Insights, Validation | Implemented with equivalent interaction | A/B; conditional on saved sidecars |
| 20 | Separate domain models, model metrics and GeoTIFFs | Overview, Insights, Downloads | Fully implemented | A/S; saved layers and domain metrics |
| 21 | Feature importance, per-run importance JSON | Model insights | Fully implemented | A/B; matched saved importance |
| 22 | Tree spread and bivariate layer, model TIFFs | Overview / Downloads | Fully implemented | A/S; rank and spread meanings separate from forecast probability |
| 23 | Spatial scores, baselines, ablations, gain, block sensitivity, model_metrics | Validation | Implemented with equivalent interaction | A/S; tables and expandable saved fields |
| 24 | Temporal scores, features and caveats, temporal_evaluation | Validation | Implemented with equivalent interaction | S; saved cohort information and caveats |
| 25 | Historical ranked areas and evidence, app._polygon_ndvi_series | Patrol | Fully implemented | B/A; selection synchronizes with the map, original NDVI helper |
| 26 | Historical field exports, field_exports.py | Patrol / Downloads | Fully implemented | A/S; reuse original GPX/KML/PDF helpers, GeoJSON as saved |
| 27 | CHIRPS and interpretation, rainfall_context.json | Change screening / Methodology | Implemented with equivalent interaction | S; saved totals/dates and drought flags are accessible |
| 28 | Forecast folder, completion and error states, forecast_ui._reports | Forecast / run selector | Implemented with equivalent interaction | B/A; use `--output` for extra roots, matching manifest and evaluation enforced |
| 29 | Forecast layers, stats, interpretation, forecast manifest and TIFF | Forecast | Fully implemented | B/A on a saved demo; probability slider changes display pixels only |
| 30 | Forecast importance and road caveat, driver_importance | Model insights | Fully implemented | B/S; actual model report fields |
| 31 | Test cohorts, pooled metrics and context, forecast_evaluation | Model validation | Fully implemented | B/A; exact pooled artifact equality, optional intervals |
| 32 | Benchmarks, ablations, calibration, gain and sensitivity, forecast reports | Model validation | Implemented with equivalent interaction | B/A; tables, gain chart and expandable details; absence follows artifacts |
| 33 | Forecast tiers, row limit and metrics, forecast_patrol_zones | Patrol | Fully implemented | B/A on a saved demo; existing tier order |
| 34 | Tier field exports, forecast_exports.py | Patrol | Fully implemented | B/A on a saved demo; four original formats |
| 35 | Provenance, pipeline settings and timing, saved manifests | Runs / Downloads | Fully implemented | B/S; JSON views redact private fields and local paths |
| 36 | Historical composites and spectral layers, AOI TIFF and NPZ | Satellite explorer | Implemented with equivalent interaction | B/A; synchronized false-color and saved index layers; historical stack lacks the blue and green bands required for true color |

Totals: **15 fully implemented, 14 with equivalent interaction, 2 partially implemented, and 5 accessible through original Streamlit**. Conditional data gaps include the absence of a completed real forecast and independent reference results for runs without reviewer labels. The current catalog contains existing synthetic forecast results for demonstration.
