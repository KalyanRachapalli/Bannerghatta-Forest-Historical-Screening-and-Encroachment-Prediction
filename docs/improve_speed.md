# Forecast speed and regression results

Command for each replay: `python forecast_pipeline.py --mode synthetic --samples 600 --output <new-folder>`. These are local cold-output runs. Synthetic acquisition creates local data. No Earth Engine requests were made.

The saved deep dive run took 97.20 s, with 47.4 s in selection, 25.7 s in benchmarks, 9.5 s in block sensitivity, 6.1 s in TEST scoring and 5.2 s in primary fits. The fresh pre-change replay below took 73.84 s and spent 46.5% in selection. The baseline selected candidate 4 for both horizons. Six folds per design and four candidates account for 48 selection forests and 16,800 trees. The default full run fit 68 classifiers including the variogram pilot, calibration fits, benchmarks and sensitivity fits, with 23,300 RF trees and 100 HGB rounds.

## Exclusive stage seconds

| Stage | Baseline | Phase 1 | Phase 2 | Phase 3 | Phase 4 |
|---|---:|---:|---:|---:|---:|
| data_acquisition | 0.358 | 0.319 | 0.396 | 0.303 | 0.344 |
| validation | 0.285 | 0.226 | 0.335 | 0.231 | 0.253 |
| train_samples | 0.370 | 0.328 | 0.466 | 0.277 | 0.326 |
| select_forest | 34.335 | 33.149 | 26.345 | 28.350 | 28.980 |
| calibrate | 0.003 | 0.003 | 0.003 | 0.003 | 0.004 |
| fit_primary | 4.633 | 4.625 | 4.951 | 4.874 | 5.123 |
| fit_benchmarks | 20.701 | 20.924 | 22.252 | 22.302 | 22.244 |
| block_sensitivity | 7.333 | 7.305 | 8.034 | 8.621 | 7.834 |
| evaluate | 4.678 | 4.633 | 4.812 | 6.019 | 5.209 |
| test_intervals | — | — | — | — | 1.879 |
| forecast_inference | 0.362 | 0.414 | 0.248 | 0.307 | 0.276 |
| raster_writing | 0.022 | 0.035 | 0.025 | 0.027 | 0.028 |
| zone_writing | 0.054 | 0.073 | 0.057 | 0.071 | 0.057 |
| zone_serialization | 0.038 | 0.050 | 0.034 | 0.041 | 0.040 |
| other | 0.666 | 1.439 | 0.706 | 0.829 | 0.653 |
| **Total** | **73.84** | **73.52** | **68.66** | **72.26** | **73.25** |

Phase 2 reduced RF selection by 7.99 s (23.3%) and full runtime by 5.17 s (7.0%) in these replays. The Phase 4 replay finished 0.59 s below the fresh baseline and added 1.88 s of TEST uncertainty. A concurrent Phase 4 replay took 89.31 s. Selection and benchmark wall time varied with load, so differences across single runs are descriptive. The largest remaining costs in the stable replay were selection (28.98 s) and the benchmark models (22.24 s).

Candidate/fold jobs distribute existing fits and bound native and tree workers inside folds. Benchmark fits still use full tree budgets by default. At 100 samples with a 12-tree selection cap, building 30-tree feature ablations took 0.68 s for the whole benchmark stage. Skipping the ablations took 0.21 s for the remaining benchmarks. The original forecast code already reads importance from the fitted MAIN forest and does no permutation-fit work in that stage. Feature-removal retrains measure a different comparison and are retained by default.

Chunked inference lowered variance-stage time from 0.36 s to 0.25 s in Phase 2. Evaluation reuses feature batches and preserves the column layout passed to each estimator. The 500 m selection block in this synthetic fixture does not match 1/2/5 km sensitivity blocks, so the new matched-size OOF reuse provides no benefit in this run. Batching bootstrap draws preserves the sensitivity tie order. Neither block sensitivity nor TEST scoring shows a measured stage speedup here.

## Halving at full tree budgets

Each row reports selection wall time using two fold workers. Both modes selected the 500-tree configuration with depth 10, minimum leaf size 16 and `max_features=0.8`.

| Synthetic seed | Model | Exhaustive (s) | Halving (s) | Winner matched |
|---:|---|---:|---:|---|
| 42 | MAIN | 19.737 | 17.605 | Yes |
| 42 | THREE | 10.708 | 9.030 | Yes |
| 91 | MAIN | 20.453 | 17.442 | Yes |
| 91 | THREE | 11.708 | 7.571 | Yes |

Halving remains optional because a quarter-budget screen can discard the eventual exhaustive winner.

## Regression checks

- Phase 1 matched all 48 TEST rows to within 2.8e-17, with exact raster arrays and matching selected configurations. The Phase 1 checkout passed all six golden and CLI-order tests.
- Phase 2 passed all seven baseline and worker-equivalence tests. The 48 TEST rows matched to within 1.08e-7, isolated to a pooled logistic PR-AUC and smaller floating-point differences. Both raster arrays matched exactly.
- Phase 3 default replay preserved the Phase 2 results and passed all eight golden and diagnostic tests at that checkout. Individual opt-in flag runs and a 600-sample combined run with a 2:1 training ratio, ensemble and refit completed.
- Phase 4 preserved the previous matrix layout for explicitly selected full-column benchmarks. Both raster arrays and both selection winners matched exactly. Across all 48 old TEST rows the maximum difference was 2.8e-17 in one ablation Brier score. Pooled uncertainty adds columns without changing the old point metrics.
- Headless Streamlit AppTest loaded the Forecast, Accuracy and Patrol tabs in 4.12 s for the fresh process's first run. It then opened the skipped-ablation and combined refit runs in 0.72 s and 0.62 s. The refit disclaimer remained visible. The offline suite passed 66 tests, repository-wide Ruff passed, and CI-target mypy reported no issues in two source files.

For a quick fresh synthetic run:

```powershell
python forecast_pipeline.py --mode synthetic --samples 600 --fast --output .cache/forecast-quick-new
```

The 600-sample experiment control with the additional `--select-trees 50 --n-jobs 2` settings took 13.06 s. Opening completed artifacts avoids fitting models again.
