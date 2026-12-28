# Approved model audit fixes

The historical model continues to use its existing training, ranking and same-fold baseline calculations. The dashboards now display the repeated spatial mean and standard deviation, plus the separate road-only and forest-edge-only comparison rows. An unavailable baseline has no fabricated score. The warning threshold applies to the mean historical spatial ROC-AUC.

Both dashboards clip field KML against the saved study geometry. The exporter uses the official ESZ when it is present in the run boundary and otherwise uses the analytical buffer. New forecast results preserve that boundary alongside their output. For older local forecast runs, the saved input fingerprint identifies a matching archive boundary. If the boundary is unavailable, the dashboard reports that it cannot export clipped KML.

## Run a rolling forecast backtest

From the repository root, point the command at a forecast input bundle with annual rasters and a matching forecast inputs manifest:

    .\.venv\Scripts\python.exe -B forecast_backtest.py --inputs <bundle> --output <results>/model/forecast_backtest.json

The result can be opened as JSON. Saving it in the model directory of a corresponding forecast run also exposes it on Model validation. In the local dashboard, use **Evaluation workflow** to switch between forecast validation and historical susceptibility validation.

For each candidate cutoff X, the forecast starts with year X's imagery and tests the endpoint three years later. The model uses only outcomes through X, and each training row uses features dated at or before its own anchor. Platt calibration uses buffered spatial out-of-fold training scores at that cutoff. Precision at the top 5% allocates tied scores proportionally. Distance to existing built land is an ordinal baseline, so it has no probability calibration.

The existing real 2021–2026 archive yielded zero eligible cutoffs. The synthetic 2016–2026 bundle yielded five scored cutoffs from 2019 through 2023, with forest ROC-AUC from 0.721 to 0.729. Synthetic results verify the computation and the report format.

## Regression checks

- Equal and reversed dates stop before ingestion in every core mode. Streamlit also stopped on equal-date input. The season-alignment probe covers leap day and effective equal dates.
- In the browser, the saved historical map showed the weak-rank warning and the evaluation view showed both baseline rows plus mean ± SD.
- The two checked dashboard KML downloads had zero vertices outside their saved study boundaries at a coordinate tolerance of 1e-10 degrees. The regression fixtures include a zone split by the boundary, a fully outside zone, and invalid geometry.
- The full suite reported 159 passed and one skipped. The skip requires the optional PyTorch dependency.

## Before and after

| Check | Original audit | After fixes |
|---|---|---|
| Invalid date probe | Equal and reversed values reached ingestion | Both rejected before ingestion |
| KML containment on the audited runs | 21 historical and 5 forecast vertices outside their study areas | Zero outside in the corresponding dashboard exports |
| Real repeated spatial ROC-AUC | 0.4894 ± 0.1031 | Exactly reproduced, now displayed beside the rank with the weak-ranking notice |
| Real comparison models, spatial CV ROC-AUC | Forest edge only 0.4759 ± 0.1186, road only 0.4218 ± 0.1266 | Both scores reproduced and displayed next to the Random Forest |
| Downloaded-bundle patches | 178 loss patches (163.68 ha), 133 built-up patches (121.84 ha) | Identical counts and areas, training hash and validation metrics |
| Synthetic paired-observation and forecast metrics | Historical and forecast metrics recorded in the original audit | Historical holdout/CV and pooled forecast metrics matched. Two forecast cohort values differed by less than 3 × 10⁻¹⁶. |
| Real paired forecast | Probability and uncertainty rasters and prioritized polygons from the original run | Both raster hashes matched, and polygon geometry and attributes matched. The GeoJSON collection name changed because it includes the temporary serialization filename. |
| Rolling three-year test | No rolling report available | Five synthetic cutoffs evaluated. The real archive has zero eligible cohorts and reports no scores. |

Baseline package and model details are in [the original audit](audit_report.md). The verified offline rerun returned exit code 0 for all eight commands in the [after-audit JSON](../work/model-audit-after/audit_results.json). It reused the saved real inputs for an identical-input comparison.
