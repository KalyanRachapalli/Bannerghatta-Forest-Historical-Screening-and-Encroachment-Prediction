# Verification report

## Repository and data inspected

The original app combines four historical tabs and three forecast tabs. Historical results come from the core pipeline and include a local input bundle, saved index arrays, screening polygons, rank rasters and validation reports. Forecast results have their own completion manifest, calibrated probability and rank rasters, held-out evaluation and patrol artifacts. Review input and execution controls live in Streamlit.

The default catalog discovered 37 historical runs (8 real and 29 synthetic) and 43 synthetic forecast runs. No completed real forecast manifest was found in the scanned folders. The verified historical run was `.cache/runs/6ed6d6d6d8246ee4`, actual dates 2024-01-01 and 2026-02-01. The verified forecast demo was `.cache/forecast-final-default` with its saved 2026–2029 horizon. The browser showed the real forecast empty state before demo opt-in.

## Browser

The local server was exercised with Playwright and the installed Chromium-based Google Chrome. The final browser check passed across all ten navigation sections. It used map zoom, historical date controls, spectral layer switching and annual data, patrol row selection and NDVI evidence, forecast display threshold via keyboard, forecast model and patrol tier selection, technical disclosures, downloadable GPX, multiple runs, reload, and presentation mode.

Tested layouts were 1440 × 900, 1280 × 720 and 390 × 844. Verified responsive widths without horizontal page overflow and the collapsible mobile sidebar. Inspected desktop and mobile screenshots. The final run reported no JavaScript exceptions, console errors, failed local responses, or attempted external requests. External requests were blocked during the test.

Two earlier browser runs exposed a missing accessible slider label and an interaction error when navigating away during Leaflet animation. The final passing browser run includes both fixes.

## Artifacts and server

- Verified exact historical comparison dates and screening summary against the run configuration, and eleven discovered annual GeoTIFFs.
- Matched historical feature importance and spatial metrics and the forecast demo’s pooled metrics against their original JSON files.
- Matched a downloaded screening GeoJSON byte for byte with the saved file. Confirmed historical change CSV and all four forecast export formats.
- Verified the historical rank raster extent against a Rasterio coordinate transform to within 0.001 degrees and checked transparent nodata.
- Verified that raising the probability cutoff hides pixels in the display PNG.
- Verified historical patrol polygon count against the original GeoJSON and annual NDVI evidence via the original helper.
- Verified rejected path traversal, private artifact requests, unknown layers, invalid thresholds, disallowed Host values, malformed JSON and missing saved outputs.
- JavaScript syntax checks passed. Both catalog/HTTP tests passed.

## Original project integrity

The work started with existing Python edits and untracked scripts and documentation. Compared SHA-256 for all 86 original tracked and visible untracked source files with the pre-implementation snapshot. No mismatch. Compared paths, sizes and last-write ticks for 4,974 files in the existing output and cache directories. No difference. Git reported only the pre-existing changes plus `web_ui/`. `git diff --check` passed.

The original Streamlit AppTest opened all three forecast tabs using the existing saved forecast and a separate cache location under `web_ui/generated/`. Streamlit emitted a pre-existing width parameter deprecation warning. No new analysis was required for the check.

## Limits

Browser checks use representative saved runs. The production forecast experience could only be exercised with labeled saved synthetic results. Independent review reports remain conditional on supplied labels. The historic satellite inputs support false color; true-color display would require additional bands. Review form submissions and new runs stay in Streamlit. See [the feature mapping](FEATURE_MAPPING.md) for all 36 groups.
