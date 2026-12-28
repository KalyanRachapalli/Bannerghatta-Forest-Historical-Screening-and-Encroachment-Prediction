# Forecast changes

All switches below are opt-in except the automatic choice of Random Forest workers and the live annual cache. The original CLI options, artifact names, and top-level forecast manifest fields still apply. The manifest records optional stage status and the map's model under `stats.execution`. The evaluation report includes the same run settings under `execution`.

| Flag | Default | Effect |
|---|---|---|
| `--n-jobs N` | `-1` | Automatic Random Forest worker count. Uses up to two workers at 1,000 samples or fewer and up to four otherwise, leaving one CPU free when possible. A positive value requests that many workers, up to available CPUs. |
| `--select-trees N` | Full candidate tree counts | Caps the number of trees in each candidate's CV fit. The winner uses its full tree count for calibration and final training unless `--fast` applies. |
| `--select-fraction F` | `1.0` | Uses a deterministic, class-stratified fraction of each buffered training fold for selection. Validation uses the entire corresponding fold. |
| `--fast` | Off | Caps each cohort at 600 samples and each final forest at 100 trees. Uses 75 trees per selection candidate by default and skips the standalone benchmarks and block sensitivity. |
| `--skip-benchmarks` | Off | Skips the standalone HGB, logistic, distance-only and ablation fits. The optional ensemble can still fit HGB as its component. |
| `--skip-block-sensitivity` | Off | Preserves the 1, 2 and 5 km sensitivity rows with an explicit `skipped` status. |
| `--eval-negative-fraction F` | `1.0` | Keeps all held-out positives and samples negatives by reflectance stratum. Uses inverse inclusion weights to estimate full-area metrics. |
| `--persistent-labels` | Off | Requires positive training outcomes to be built in both the endpoint and the next eligible year. If the following year is beyond the training cutoff or unavailable, uses the endpoint label. Positive pixels with unknown follow-up in an available year are excluded. |
| `--built-prob-threshold P` | Off | Uses annual Dynamic World built probability for training labels. Live inputs export an additional band on request. Precomputed inputs need that band for the years that the label rule reads. |
| `--extra-features` | Off | Adds built and forest-loss neighborhood fractions, recent NDVI slope and declining-year count, and a flag for the anchor imagery's reflectance source. |
| `--neg-ratio N` | `1` | Spatially samples N negatives per positive, up to the cohort sample budget. Calibration uses the observed prevalence on the actual out-of-fold samples. |
| `--ensemble` | Off | Calibrates and evaluates an equal-weight Random Forest and HGB average. The main Random Forest supplies the forecast raster. |
| `--refit-final` | Off | Writes the clean TEST evaluation first. Then refits the selected Random Forest settings with labeled transitions through 2026 and recalibrates it for the forecast. The refit has no held-out TEST metrics. With dated road predictors, this also requires 2024 and 2025 snapshots. |

The live annual download cache is stored under `forecast_downloads/` inside `SATELLITE_SCREENING_CACHE_DIR`, or the repository's `.cache/` by default. The cache key includes the export recipe and year. The receipt stores the key, scene counts and raster SHA-256. An entry is rebuilt if the receipt or raster fails verification. Use a separate cache directory when deliberately refreshing source inputs. Earth Engine setup, region lookup, and road handling still run when annual rasters are cached.

The analysis dashboard can open both earlier and current output directories. It identifies skipped stages, weighted evaluation, and forecast refits when those options appear in the saved metadata.

For a local smoke test using PowerShell:

```powershell
python forecast_pipeline.py --mode synthetic --output .cache/forecast-fast --samples 600 --fast
```

## New CLI options

| Option | Default | Effect |
|---|---|---|
| `--halving` | Off | Screens four Random Forest candidates with a quarter of the selection rows and tree budget. Rescores the best two on the full requested budget. |
| `--ablation-trees N` | Winning MAIN tree count | Overrides the number of trees in each feature-removal benchmark. It has no effect when the ablations are skipped. |
| `--skip-ablations` | Off | Skips `without_*` comparisons and records the skipped stage. `--fast` and `--skip-benchmarks` also skip it. |
| `--temporal-cv` | Off | Reports a forward TRAIN check with a full year between train outcomes and validation anchors, alongside buffered spatial CV. |
| `--cross-cohort-spacing` | Off | Retains each exact sampled coordinate once in cohort order, preserves each retained cohort's requested class ratio and reports the effect. It changes training data. |
| `--wide-search` | Off | Uses halving on 12 Random Forest configurations, including `max_samples`. It may select different models. |
| `--tuned-hgb` | Off | Selects HGB parameters and boosting rounds on buffered TRAIN folds. The chosen HGB is used by the standalone benchmark and by `--ensemble` when enabled. |
| `--calibration-study` | Off | Reports Platt, isotonic and Platt with anchor year on TRAIN out-of-fold predictions. The map continues to use Platt. |
| `--feature-study` | Off | Reports matched TRAIN CV for base predictors, all extras and four feature group removals. Use the existing `--extra-features` separately to fit the map with those predictors. |
| `--toa-study` | Off | Reports per-band TOA predictors, TRAIN-only exclusions and recency weights. Older bundles without per-band flags still support the exclusion and weighting comparisons. |
| `--label-study` | Off | Compares argmax, persistence and built-probability thresholds 0.55, 0.70 and 0.85 in TRAIN. Older bundles without built probabilities can still compare argmax with persistence. |

The existing `--n-jobs` flag controls tree fits and inference. Candidate-fold tasks share a bounded worker pool whose individual forests and native math run serially when the pool has multiple workers. The timing file is written before the CLI publishes the completion manifest. Manifest execution settings record the options and skipped stages. All existing output filenames and the manifest schema identifier are retained.

The evaluation JSON and CSV include pooled spatial-block confidence intervals. The existing horizon comparison files report paired MAIN-minus-THREE intervals for PR-AUC and top-10% capture. The Accuracy tab displays training provenance, the label rule, class ratio and predictors. Held-out metrics always relate to the clean evaluation models. An optional refit through 2026 has no held-out metrics.

## Optional image-model foundation (not connected to the run path)

| New module or file | Default | Effect |
|---|---|---|
| `forecast_chips.py` | Not called by existing CLI/app | Lazy raster chip reads, Jan–Apr date assertion for each anchor, validity masks, train-index normalization, 2016 history padding, and helpers to add chip radius to spatial purges. |
| `deep_models.py` | Not called by existing CLI/app | Lazy optional PyTorch builders for `cnn`, `unet`, `temporal`, and `fusion`; bounded trainer; masked BCE; aspect-excluding augmentation; overlap blended dense tiling. |
| `forecast_embeddings.py` | Not called by existing CLI/app | Optional PCA fit on training embeddings only, capped at 16 components. Does not acquire data. |
| `requirements-deep.txt`, `environment-deep.yml` | Separate optional install | Add PyTorch; base requirements remain unchanged. |
| `docs/MODEL_SOURCES.md` | Documentation only | Records license/input review and states pretrained sources were not downloaded or run. |
| `docs/deep_model_comparison.md` | Documentation only | Records all model scores as NOT RUN and the remaining integration work. No new flags were added because no deep model is currently connected to evaluation or forecast output. |

This change does not alter the default Random Forest model, forecast output filenames, manifest schema, or labels. The base environment and synthetic mode do not import PyTorch. No architecture, image model, pretrained weight, GPU path, historical susceptibility replacement, deep ensemble, TEST comparison or model-map output has been run or selected. Do not treat the builder modules as an end-to-end deep forecasting feature until `deep_model_comparison.md`'s integration work is complete.
