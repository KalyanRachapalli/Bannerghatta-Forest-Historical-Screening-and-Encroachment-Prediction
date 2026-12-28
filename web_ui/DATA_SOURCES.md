# Data provenance

All artifact paths below are relative to the selected run. Historical date pairs and forecast horizons come from separate run markers. Values displayed as unavailable are absent or null in that run. Metadata links return JSON with private fields and absolute paths removed. Other download formats use the saved files or the original field export functions.

| Output | Source and field | Units, scope and display treatment |
|---|---|---|
| Run identity, dates and study settings | `run_config.json`: mode, actual_comparison_dates, model, grid, boundary and warnings; `forecast_manifest.json`: provenance, train, test, inference and stats.execution | Run periods and completion metadata. Forecast evaluations additionally match schema, key and provenance |
| Candidate areas and polygons | `run_config.json` screening_summary; `screening/vegetation_loss.geojson`, `new_built_up.geojson`, optional persistence files | Hectares and saved polygons for paired observations. Use exact original export geometry and properties; display in WGS84 |
| Boundary and roads | `input/aoi_boundaries.geojson` or `inputs/aoi_boundaries.geojson`; corresponding OSM GeoJSON, when saved | Official mask when recorded and applied; otherwise analytical proxy. Named vector features retain their source geometry |
| Historical composites and indices | `input/aoi_stack.tif` bands 1–3/4–6; annual composite bands 1–3; `screening/screening_arrays.npz` named spatial arrays | False color uses NIR/red/SWIR with fixed display stretch. NDVI/NDBI and differences are precomputed unitless values, displayed with a fixed color range |
| Coverage and timing windows | `run_config.json` actual_composite_windows_used and compositing.quality_summary; `input/data_quality.tif` bands 2 and 5; NPZ valid_mask; `input/annual_coverage.json` | Pixel shares in percent, scene and pixel counts. Usable coverage uses the original function and selected study mask |
| Historical support layers | Hansen comparison JSON/TIF, persistence and threshold reports, cause evidence schema/status, rainfall_context.json | Saved stats only; rainfall in mm, area in ha, thresholds in index units; no-data and unavailable sources remain explicit |
| Historical rank and uncertainty | `model/change_susceptibility.tif`, optional separate domain rasters, `susceptibility_uncertainty.tif`, `rank_uncertainty_bivariate.tif` | 0–100 percentile rank, tree-score spread in percentage points and nine saved categories. Display cutoffs do not change stored pixels |
| Forecast rank and probability | `forecast_3yr_2026_2029.tif` band 2 rank, band 1 calibrated probability, and `forecast_3yr_uncertainty.tif` band 1 | Percentile rank and probability 0–1 over eligible forest. Forecast classes use rank 80 and 90 cutoffs. Bivariate view uses existing display cutoffs on saved tree uncertainty |
| Forecast summary | `forecast_manifest.json` stats for standing forest, high-risk area, zone count and average tree agreement | Hectares, count and share from saved run; unaffected by the temporary probability filter |
| Patrol priorities and evidence | `model/high_susceptibility_zones.geojson` and `forecast_patrol_zones.geojson`; annual composites for polygon NDVI | Historical ranks sort by saved mean rank and use projected centroids, as in Streamlit. Forecast tiers retain saved order and 20-zone cap. Distances are metres; polygon area is ha |
| Model importance and validation | `model/feature_importance.json`, `model/temporal_feature_importance.json`, spatial metrics and temporal evaluation; forecast_evaluation.json and horizon comparison | Impurity and permutation scores are identified by method. CV, holdout, temporal and independent reviewer results remain separately labeled |
| Independent review | Optional `validation/validation_report.json` and approved sample files | Results depend on saved reviewer evidence |
| Stage timing | `stage_timings.json` | Seconds, with saved stage labels and shares. No inferred run time |

Raster PNG overlays use nearest-neighbor reprojection to EPSG:3857. Bounds in the API are WGS84 latitude/longitude pairs for Leaflet. Nodata is transparent. The native TIFFs remain available for GIS use.
