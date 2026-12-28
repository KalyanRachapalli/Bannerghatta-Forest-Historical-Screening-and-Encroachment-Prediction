# Evaluation summary

## Hansen comparison diagnostics (real saved live data)

The controlled comparisons use the saved 20 m live bundle at `.cache/live-final-20m`; the original bundle was read only. The baseline rasterization reproduces the saved Hansen result: precision **1.77%** and recall **57.47%** for vegetation-loss candidates against Hansen 2023–2024 loss-year codes.

| Comparison | Precision | Change vs baseline | Recall | Change vs baseline |
|---|---:|---:|---:|---:|
| Baseline, all valid optical pixels | 1.77% | — | 57.47% | — |
| Baseline-forest domain (past NDVI ≥ 0.4) | 1.77% | 0.00 pp | 74.11% | +16.64 pp |
| Retrospective persistence filter | 3.85% | +2.08 pp | 32.81% | −24.66 pp |
| One-pixel spatial tolerance | 3.26% | +1.49 pp | 65.35% | +7.88 pp |

The baseline-forest subset removes Hansen loss pixels outside the spectral baseline-forest proxy, while leaving the screening candidates unchanged because the candidate rule already requires baseline NDVI ≥ 0.4. The persistence filter reduces the candidate count and raises precision while lowering recall. The one-pixel comparison counts a prediction as matched when it is within one 8-neighbour pixel of a Hansen pixel and vice versa; the many-to-one spatial match is descriptive.

These results compare different datasets and definitions, not field truth. Date-window and definition mismatches cannot be separated with the available labels. Baseline forest is a past-composite NDVI proxy rather than an independent forest map, and persistence is retrospective and reuses annual imagery. See `model/hansen_diagnostics.json` and `.csv` for counts and definitions.

## What the model can and cannot claim

The spatial model can claim that its **relative susceptibility rank** orders screening-flagged change better than random under the saved live spatial split, measured against labels created by the screening rules. The saved live 20 m metrics are holdout ROC-AUC **0.749**, top-5/10/20% capture **8.6%/18.0%/32.4%**, and spatial-CV ROC-AUC **0.629 ± 0.040**. These describe agreement with the screening labels, not independent change-map accuracy.

The model cannot claim a future forecast: the 2023→2026 temporal holdout is near random (ROC-AUC **0.497** with SR+TOA and **0.489** with SR-only) and uses only two eligible training pairs. It also cannot claim independent change-map accuracy until independent reviewer labels and the matching sampling-design file are supplied.

## App consistency and verifier status

The saved `model_metrics.json` values match the app: spatial CV ROC-AUC displays as **0.63 ± 0.04**; holdout capture is **8.6%/18.0%/32.4%** at 5/10/20%; temporal values are **0.497/0.489**; Hansen precision/recall display as **1.77%/57.47%**; persistence counts are **9,293 of 35,330** vegetation-loss candidates and **12,355 of 42,087** built-up candidates. No discrepancy was found.

The synthetic verifier completed in a new folder and is only an offline software check. A fresh live verifier could not start because the current environment lacks `GEE_PROJECT_ID` (and Earth Engine authentication). The saved live bundle was compared instead; it was not regenerated or modified. A fresh live rerun needs the project ID and authenticated Earth Engine access.

## Remaining limits and inputs

- The 5 km ESZ proxy remains in use until a legally notified official ESZ GeoJSON is supplied and passes validation. No official boundary was supplied here.
- OSM roads have no reliable historical vintage and are excluded from the temporal model.
- Dry-season phenology can resemble vegetation loss; current labels are based on single-date comparison composites.
- Only two temporal training pairs were eligible; more independent events and labels are needed for temporal skill assessment.
- Hansen and screening have different definitions and date windows. Their mismatch cannot be separated using the current inputs.
- CHIRPS uses a comparison-period rainfall difference as an anomaly proxy, not a long-term climatological anomaly.
- FIRMS real-data joining needs `FIRMS_MAP_KEY`; the rule-based cause labels are not calibrated. dNBR is unavailable for bundles without B12.
- Independent change-map accuracy needs roughly 200–300 reviewer labels as a starting point, the matching `validation_sample_design.json`, and date-matched independent imagery or field evidence. In **Change screening**, generate and download a sample, select each sample location, inspect reference imagery, enter reviewer/label/change type/confidence/notes/source/date, then save. Alternatively, upload the completed CSV/GeoJSON and its matching design JSON and select **Build area-adjusted validation report**.
