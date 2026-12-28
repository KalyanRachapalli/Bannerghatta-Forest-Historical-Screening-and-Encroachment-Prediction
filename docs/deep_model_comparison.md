# Optional deep model comparison status

Status: **NOT RUN; no model is selected as a winner.** Checked 2026-12-03. PyTorch and GPU drivers are absent, there is no real-data run with image chips, and no buffered-fold image model scores exist. The RF remains the only production model.

## Fair-comparison contract

The current forecast uses four Random Forest candidates and chooses by mean fold objective `(PR-AUC + top-10% capture) / 2` with the existing buffered spatial folds. A valid image comparison must reuse the exact TRAIN rows, labels, folds and metric implementation. It must add the chip radius to the existing half-block purge for the image-model folds. TEST cohorts 2021→2024, 2022→2025 and 2023→2026 remain reserved and may not be used for model or hyperparameter selection.

| Model | Required spatial CV objective mean ± std | Paired fold delta vs RF | PR-AUC / top-10% capture | Calibrated Brier | Train / inference cost | Decision |
|---|---:|---:|---:|---:|---:|---|
| Existing Random Forest | Existing saved baseline only; no matched image run in this task | Baseline | Existing evaluation artifacts | Existing calibration path | Existing stage timings | Keep as default |
| CNN patch classifier | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | Not selected |
| Small U-Net | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | Not selected |
| Temporal CNN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | Not selected |
| Tabular-image fusion | NOT RUN | NOT RUN | NOT RUN | NOT RUN | NOT RUN | Not selected |
| Pretrained encoders | Excluded after license/input review; see `MODEL_SOURCES.md` | NOT RUN | NOT RUN | NOT RUN | NOT RUN | Not selected |

There is no stable-label analysis, no seed-ensemble variance comparison, and no model that exceeds fold-to-fold variation. It would be misleading to report a winner.

## Implemented building blocks

- `forecast_chips.py` lazily reads annual forecast bundle rasters into 17/33/65-pixel chips and represents the 2016 history gap as zero data plus validity mask.
- Every annual chip's date range is asserted to end by April 30 of its anchor year. Spatial folds can be purged by the 500 m example's 410 m minimum (250 m existing half-block plus 160 m chip radius).
- Per-channel normalization is fitted from explicitly supplied training indices. The provided optional trainer has early stopping on a caller-supplied validation loader, a time budget, gradient clipping, cosine scheduling and a best-checkpoint save.
- Four optional model architectures exist in `deep_models.py`; tiled overlap blending is available for dense output. The tiny CPU architecture/training test is skipped in this environment because PyTorch is not installed.
- `forecast_embeddings.py` has a TRAIN-only PCA helper capped at 16 components. It does not fetch satellite embeddings.

## Not yet integrated or validated

The model builders and data utilities are not connected to `forecast_pipeline.py`, the Streamlit forecast UI, or `ml_model.py`. There is no `--deep-model`/`--ensemble-deep` CLI path, no historical image-model replacement, no matched fold-training harness, no OOF probability calibration, no refit integration, no deep model manifest card, no stable-label study, and no forecast-map model switch. The historical annual sidecars currently expose six bands (`b4`, `b8`, `b11`, elevation, TOA fallback, `b12`) rather than the 11-band forecast chip schema; the historical path needs a specifically designed dated-chip adapter/export before an image comparison can be fair. No real-data or Earth Engine mode was run.

## What is needed before considering a winner

1. Install the optional environment and run each architecture on a tiny synthetic CPU fixture to exercise architecture, loss masking, checkpointing and deterministic seeds.
2. Build and verify a historical chip adapter using only dates before each historical anchor cutoff.
3. Integrate the fold runner with exact RF folds plus chip-radius purge; fit normalization inside each TRAIN fold and calibration only from OOF TRAIN scores.
4. Compare paired fold objectives and standard deviations, then run the Dynamic World stable-label analysis and report inference latency and peak memory.
5. Only after a model wins beyond fold noise, enable the explicit CLI/app option for TEST evaluation and 2026→2029 inference. Keep the default RF metrics and rasters unchanged.

Synthetic metrics measure execution on generated data only; they do not establish real-world accuracy. Forecast and historical labels are satellite-derived proxies, which limits achievable agreement with actual encroachment.

## Optional PyTorch test

`test_tiny_cpu_training_is_seeded_and_masked_loss_ignores_unlabelled_pixels` in
`tests/test_deep_models.py` runs only when Python can import the optional PyTorch
package. The project environment for the Slack hardening checks has no PyTorch,
so the expected result is one skip. The adjacent missing-dependency test verifies
that the model entry points explain how to install the optional stack.

To exercise the training test deliberately in an environment with PyTorch, install
the dependencies in `requirements-deep.txt` and run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs tests/test_deep_models.py
```
