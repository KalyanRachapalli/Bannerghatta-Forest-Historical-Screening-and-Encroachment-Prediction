# Pipeline performance investigation — 2026-12-02

## Confirmed cause and limits of reproduction

The regression is a cache hit being treated as a request to rebuild all stages. In an isolated copy of a completed run, a complete cache loaded in 0.1247 s with zero core pipeline calls. Removing only `screening/screening_arrays.npz` immediately invoked the full live-mode pipeline (captured using a mock which stopped before network activity). After the fix, the missing-array case regenerated locally in 0.4239 s with zero core calls; a complete cache loaded in 0.1359 s.

An actual saved-live copy loaded with ingestion forbidden: Saved live copy load seconds: 1.2796161999576725 pipeline calls: 0 valid pixels: 369147

The existing `.cache/live-final-20m` actually lacks both `screening_arrays.npz` and `run_metadata.json`. The latter is an unused alias of `run_config.json`; requiring it also invalidated this saved run. It is no longer required to render the app. Authoritative config and manifest remain required. Different schema hashes intentionally select different runs; no incompatible schema is silently substituted. The UI explicitly offers the saved live run instead.

Source: `app.py` `_required_run_artifacts` and `_run_or_load` (lines 145–213). The prior missing-artifact branch and the caught-array-error branch both invoked `run_pipeline`. The prior active-run check also assigned `run_requested=True` on widget reruns. Now only an explicit Run analysis action can rebuild; live cache misses additionally require the requested download opt-in.

No synthetic hang or 120-second stack dump occurred. The measured baseline was 42.434 s at 30 m and 54.314 s at 20 m. Live network delay was not reproduced: the actual CLI attempt failed with missing GEE_PROJECT_ID before network activity. This investigation establishes the rebuild regression, not a measured Earth Engine server stall.

## Stage timings

Exclusive times subtract nested stages, so shares sum to 100%. Individual printed STAGE lines are inclusive. Sampling aggregates main and domain sampling; exports aggregate raster/vector export functions. Model orchestration includes persistence of fitted models, domain training and remaining model output work. Screening includes persistence and cause-evidence sidecars; synthetic mode makes no FIRMS requests. Hansen is unavailable for synthetic inputs and returns immediately.

Single-run measurements on this machine; timing variation and some overlap with diagnostic work mean these are observed durations, not benchmark guarantees. The final two verifier runs were sequential.


| Stage | 30 m before (s) | Before share | 30 m after (s) | 20 m before (s) | 20 m after (s) |
|---|---:|---:|---:|---:|---:|
| ingest | 4.000 | 9.43% | 3.976 | 11.277 | 8.949 |
| exports | 2.595 | 6.11% | 2.917 | 5.234 | 7.096 |
| Hansen comparison | 0.000 | 0.00% | 0.000 | 0.000 | 0.000 |
| screening | 0.744 | 1.75% | 0.712 | 1.572 | 1.458 |
| driver stack | 0.604 | 1.42% | 0.472 | 1.152 | 1.149 |
| sampling | 0.175 | 0.41% | 0.163 | 0.268 | 0.268 |
| ablations/comparators | 19.367 | 45.64% | 11.253 | 16.784 | 11.600 |
| HGB comparison | 0.462 | 1.09% | 0.483 | 0.445 | 0.507 |
| spatial CV | 2.390 | 5.63% | 1.485 | 2.435 | 1.981 |
| randomized search | 4.850 | 11.43% | 2.328 | 4.792 | 2.331 |
| block-size sensitivity/bootstrap | 1.582 | 3.73% | 1.558 | 1.669 | 1.672 |
| importance | 0.246 | 0.58% | 0.558 | 0.262 | 0.550 |
| temporal evaluation | 3.072 | 7.24% | 2.783 | 5.202 | 5.555 |
| model orchestration | 1.401 | 3.30% | 1.953 | 2.053 | 2.389 |
| metadata | 0.945 | 2.23% | 0.795 | 1.169 | 2.399 |
| pipeline overhead | 0.001 | 0.00% | 0.001 | 0.000 | 0.001 |
| **Total** | **42.434** | 100% | **31.436** | **54.314** | **47.906** |


## Changes and repeated-work audit

- Local legacy-array regeneration occurs only when the remaining required artifacts exist. Corrupt arrays now raise a visible error, with no fallback into ingestion. Regression tests check the cache hit, one-time local repair, repeat hit, corrupt cache, absent metadata alias and live-miss guard with pipeline calls forbidden.
- Cache logs include parameter hash, checked directory, found artifacts and missing artifacts. Existing session state already reuses the completed run across display widget changes. There is no need to cache the mutable side-effecting core runner with st.cache. Missing artifacts no longer force a rerun automatically.
- `ml_model.py` spatial CV/comparator loop (around lines 488–580) is the main measured cost: ablations/comparators alone consumed 19.367 s / 45.64% at 30 m. There were nine usable scored spatial folds and 19 comparison entries in that run. These are repeated fits by design, not an infinite loop. Outer CV is sequential. Original randomized search already used a single-job RF inside joblib parallel search; nested CV parallelism was not established as a cause.
- Model execution jobs are now sequential for the spatial RF/search/permutation/domain stages. No sample limits, seeds, splits, folds, estimator counts, parameters searched, bootstrap iterations, importance repeats, labels or metrics formulas changed. This reduces dispatch overhead on the measured small fits without reducing evaluation. FAST_MODE was not added: the measured runs complete under a minute and the request prohibits changing evaluation metrics.
- High-zone vectorization is done by core and read from its saved GeoJSON by the app. The app calculates annual NDVI for the selected evidence polygon, reopening yearly rasters (11 years), and reloads the model on app reruns. Field exports use already enriched zones. Their combined app path passed the four-tab fixture in 6.57 s; these paths were not established as the pipeline bottleneck, so their logic was retained. Driver distance grids use array/scipy operations; sampling has Python thinning loops, measured below one second in these runs. No per-pixel Python-loop bottleneck was established.
- `performance.py` uses perf_counter and a context-local recorder; core emits timing JSON/table even when a stage raises. `st.status` shows the current stage.
- `verify_pipeline.py` dumps all thread stacks every 120 seconds and has a 600-second watchdog that captures stacks and exits 124. All measured runs finished earlier, so there is no hang traceback to report.
- `gee_pipeline.py:141–144` sets a 120-second EE RPC deadline and maximum two retries, including calls used for initialization/getInfo/download URL construction. Existing tile HTTP downloads already use a 120-second socket timeout and four attempts (`_download_image`). These are per-request bounds, not a guarantee for an entire live run. Scene-count getInfo calls occur in adaptive-window/year loops (around lines 237, 262); they remain required data queries. Live operation with these limits remains unverified without credentials.
- The saved-live button reads the actual nested run_config dates, grid and thresholds; it displays saved provenance rather than the sidebar's proposed new settings. No automatic switch to live or synthetic data occurs.

## Metrics comparison


- 30 m: every numeric metric, sample digest, fold result, temporal metric and comparison result matches exactly in the final run. Full JSON comparison also matches after normalizing baseline text encoding and the output-directory paths. No numeric field was excluded.

- 20 m: every numeric metric, sample digest, fold result, temporal metric and comparison result matches exactly in the final run. Full JSON comparison also matches after normalizing baseline text encoding and the output-directory paths. No numeric field was excluded.


An intermediate 30 m run had a temporal validation ROC-AUC rounding difference of 1.11e-16 in the unchanged parallel temporal model. The final run matches exactly. No temporal logic was modified.

## Verification output

The four-tab AppTest uses deterministic local fixture artifacts, not a newly trained live model. Final targeted app/cache checks:


```text
..                                                                       [100%]
============================= slowest 3 durations =============================
6.57s call     tests/test_app_streamlit.py::test_streamlit_synthetic_tabs_render_without_exceptions
4.60s call     tests/test_pipeline.py::test_app_cache_hit_reads_saved_screening_artifacts_only
0.01s setup    tests/test_app_streamlit.py::test_streamlit_synthetic_tabs_render_without_exceptions
2 passed, 29 deselected in 14.56s
```

```text
All checks passed!
```

```text
Success: no issues found in 2 source files
```

Full final suite:
```text
..........................................                               [100%]
42 passed in 75.39s (0:01:15)
```


30 m verifier actual last two lines (exit 0):
```text
  C:\Users\kalya\Documents\Codex\2026-11-23\files-pasted-by-the-user-build\.cache\perf-final-30-20261202\run_config.json
  C:\Users\kalya\Documents\Codex\2026-11-23\files-pasted-by-the-user-build\.cache\perf-final-30-20261202\run_manifest.json
```

20 m verifier actual last two lines (exit 0):
```text
  C:\Users\kalya\Documents\Codex\2026-11-23\files-pasted-by-the-user-build\.cache\perf-final-20-20261202\run_config.json
  C:\Users\kalya\Documents\Codex\2026-11-23\files-pasted-by-the-user-build\.cache\perf-final-20-20261202\run_manifest.json
```

Live verifier actual last line (exit 2):
```text
verify_pipeline.py: error: GEE_PROJECT_ID is required. Run `earthengine authenticate`, then set GEE_PROJECT_ID before running the pipeline.
```


## Remaining cost and demo settings

Use offline synthetic mode, 30 m, 5,000 target samples (spatial thinning retained 3,309 in this run). Final observed core time is about half a minute on this machine. Reusing a completed cache avoids training entirely. Use Load saved live run for a live-data demonstration without new downloads; missing arrays are repaired locally. A fresh live run still needs Earth Engine authentication and GEE_PROJECT_ID and can spend additional time on required remote composites/exports. No estimate for that unmeasured live duration is asserted.

All pre-existing .cache, work and .venv directories were preserved. Runs and audit copies use new .cache/perf-* directories. Raw logs are retained under .cache/performance-evidence-20261202 after completion. Source locations above identify the measured paths; timings alone do not establish a memory or server-quota problem.
