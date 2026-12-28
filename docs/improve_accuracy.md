# Forecast accuracy experiments

All model choices used TRAIN outcomes through 2021. The three reserved TEST periods always use Dynamic World endpoint argmax labels. Synthetic results check correctness and **do not demonstrate real-world accuracy**.

The diagnostic runs use 600 maximum samples per cohort, two workers, seed 42, `--fast`, and `--select-trees 50`. The standard screening control scored **0.45034 ± 0.01091** on MAIN and **0.44806 ± 0.01979** on THREE. Fixed 100-tree MAIN controls for matched feature and treatment comparisons scored **0.44983 ± 0.01121**. The objective is the mean of per-fold (average precision + top-10% capture) / 2. The uncertainty after ± is the standard deviation across folds. Repeated spatial folds are dependent. Timings are local stage measurements and reflect some concurrent verification load.

## TRAIN results

| Experiment | CV objective (mean ± fold SD) | Delta vs matched control | Runtime | Decision |
|---|---:|---:|---:|---|
| Halving, MAIN | 0.45034 ± 0.01091 | +0.00000 | 4.35 s selection, both horizons | Keep opt-in. Verify winner agreement before using on a real run. |
| Temporal forward CV, MAIN | 0.47810 ± 0.01697 | +0.04593 vs matched spatial 0.43217 ± 0.01976 | 1.96 s total, both horizons | Keep as a diagnostic. Forward validation uses different cohorts and fold composition. |
| Temporal forward CV, THREE | Unavailable | — | — | The pre-2022 three-year cohorts cannot form a split with the embargo. |
| Cross-cohort deduplication, MAIN | 0.46589 ± 0.01863 | +0.01606 vs 0.44983 ± 0.01121 | 3.40 s | Keep opt-in. The delta is smaller than the adjusted fold SD and the validation population changes. |
| Wide RF search, MAIN | 0.45424 ± 0.01156 | +0.00390 | 5.84 s selection, both horizons | Retain the four-candidate default. |
| Wide RF search, THREE | 0.44263 ± 0.02439 | −0.00543 | Same run | Retain the four-candidate default. |
| Tuned HGB, MAIN | 0.45151 ± 0.01215 | +0.02171 vs default HGB 0.42980 ± 0.01607 | 4.04 s tuning and default comparator | Validate first among the model changes. Tuning and scoring used the same folds. |
| RF + tuned HGB, MAIN | 0.45184 ± 0.01207 | +0.00201 vs fixed RF control | 2.22 s ensemble after HGB tuning | Keep ensemble opt-in. |
| All extra features | 0.45205 ± 0.00577 | +0.00222 | 3.37 s | Keep the base predictor set as default. |
| Extras without built neighborhood | 0.45012 ± 0.01120 | −0.00193 vs all extras | 2.84 s | No individual gain above noise. |
| Extras without loss neighborhood | 0.45055 ± 0.00761 | −0.00150 vs all extras | 2.77 s | No individual gain above noise. |
| Extras without recent NDVI trend | 0.44995 ± 0.00666 | −0.00210 vs all extras | 3.27 s | No individual gain above noise. |
| Extras without anchor TOA flag | 0.45162 ± 0.00663 | −0.00043 vs all extras | 3.39 s | No individual gain above noise. |
| Per-band anchor TOA flags | 0.44896 ± 0.00778 | −0.00087 | 2.60 s | Check on real early-year imagery. Synthetic flags share the same mask. |
| Drop TOA rows from fold training | 0.44820 ± 0.01317 | −0.00163 | 2.44 s | Keep the current training coverage. This kept the same validation rows. |
| Recency weights, 2-year half-life | 0.44984 ± 0.01256 | +0.00001 | 2.40 s | Keep uniform weights. |
| Persistent endpoint | 0.44983 ± 0.01121 | +0.00000 | 2.96 s | Keep endpoint argmax. Synthetic conversions persist by construction. |
| Built threshold 0.55 | 0.44983 ± 0.01121 | +0.00000 | 3.21 s | Keep endpoint argmax. The synthetic labels were identical. |
| Built threshold 0.70 | 0.41688 ± 0.05961 | −0.03295 | 2.40 s | Keep endpoint argmax. This comparison scores a changed target. |
| Built threshold 0.85 | 0.28812 ± 0.10010 | −0.16171 | 1.63 s | Keep endpoint argmax. The reduced target has distinctly different prevalence and scores. |

The deduplication run started with 5,258 rows, 3,417 unique pixels, 977 recurring pixels and 1,841 repeat rows. It retained 1,980 rows after deduplication and rebalancing. The TOA exclusion flagged 370 rows from anchor imagery, its history or the endpoint. At probability thresholds 0.70 and 0.85, 1,631 and 3,168 labels changed from argmax, respectively. All rules covered 219,567 eligible pixel-periods, with zero excluded or added. Positives fell from 4,652 to 3,021 and 1,484. Changes to prevalence and target make these objectives different from clean TRAIN and the reserved argmax TEST.

## TRAIN-only calibration

| Calibrator | CV objective | Objective delta vs Platt | Prior-weighted Brier (mean ± fold SD) | Decision |
|---|---:|---:|---:|---|
| Platt | 0.44801 ± 0.01368 | — | 0.032010 ± 0.000299 | Keep current calibration. |
| Isotonic | 0.43589 ± 0.01560 | −0.01212 | 0.033488 ± 0.002052 | Keep experimental. |
| Platt with anchor year | 0.44450 ± 0.00943 | −0.00351 | 0.032152 ± 0.000387 | Keep experimental. |

The calibration comparison took 0.14 s after RF OOF scoring. Reliability bins and per-fold Brier values are in the evaluation JSON. The calibrator fits use a second buffered split of the TRAIN OOF pool and adjust to the three-year training-area event rate. The underlying RF scores come from the original spatial cross-fit, so this check does not estimate the uncertainty of fully nested calibration. Recheck year terms under temporal transfer before considering them for a forward forecast.

## Reserved TEST reporting

The default synthetic replay uses nine 500 m blocks and 200 valid paired draws. All three pixel-periods from a geographic block are resampled together. Pooled MAIN PR-AUC is 0.09112 (95% interval 0.08259 to 0.10460), and top-10% capture is 37.94% (33.71% to 41.09%). The paired MAIN-minus-THREE PR-AUC difference is +0.00590 (−0.00505 to +0.01438). The paired capture difference is +3.98 percentage points (+0.06 to +8.64). These intervals are conditional on the frozen predictions, evaluation labels, block size and block coverage. Nine distinct blocks give limited precision. This check does not drive model selection.

## Real-bundle validation order

1. Compare forward and buffered CV, label prevalence and cohort overlap. Check whether deduplication removes too many positives or loses useful older transitions. Reevaluate probability and persistence rules against comparable independently checked labels.
2. Check 2016–2018 reflectance coverage and calibration by SR/TOA strata. Verify that band availability, recency and exclusions behave as intended. Compare calibration with a fully nested temporal protocol on TRAIN.
3. Repeat halving versus exhaustive selection, then test extra features, wider RF search, HGB and the ensemble with the same TRAIN splits and a frozen evaluation protocol. Add a repeatable optional LightGBM environment if that comparison is needed. No LightGBM dependency was added.
4. Possible future predictors enter [forecast_features.py](../forecast_features.py) through `anchor_predictors()`, after alignment to `profile` and before the final `column_stack`. Compute antecedent Sentinel-1 SAR summaries per anchor, dated OSM density alongside the existing road rasterization, and the latest eligible population grid sampled at `pixels`. Add each name to the relevant feature tuple and each observation date to `feature_dates()` so the cutoff check covers it. These features were not implemented.
