"""Leakage-aware three-year transition evaluation for annual raster sidecars."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from scipy.ndimage import distance_transform_edt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from feature_policy import assert_features_precede_labels, assert_features_precede_t0
from performance import timed

TEMPORAL_FEATURES = ("slope_deg", "ndvi_prior_mean", "ndbi_prior_mean", "elevation_m", "distance_to_buffer_edge_m")


def temporal_feature_periods(pair: tuple[int, int]) -> list[dict[str, Any]]:
    """Declare annual predictor windows that end before the transition's t0."""
    start, _end = pair
    first_year = max(2016, start - 5)
    last_year = start - 1
    baseline_start, baseline_end = f"{first_year}-01-01", f"{last_year}-04-30"
    return [
        {"name": "slope_deg", "start": None, "end": None, "temporal_scope": "static", "period": "static terrain"},
        {"name": "ndvi_prior_mean", "start": baseline_start, "end": baseline_end, "temporal_scope": "dated", "period": f"SR annual means {first_year}–{last_year}; strictly before t0"},
        {"name": "ndbi_prior_mean", "start": baseline_start, "end": baseline_end, "temporal_scope": "dated", "period": f"SR annual means {first_year}–{last_year}; strictly before t0"},
        {"name": "elevation_m", "start": None, "end": None, "temporal_scope": "static", "period": "static terrain"},
        {"name": "distance_to_buffer_edge_m", "start": None, "end": None, "temporal_scope": "static", "period": "fixed analysis geometry"},
    ]

LOGGER = logging.getLogger(__name__)
def temporal_split(transition_years: int, first_year: int = 2016, last_year: int = 2026):
    """Create transition windows while reserving pre-t0 years for predictors."""
    if transition_years not in (1, 2, 3):
        raise ValueError("transition_years must be 1, 2, or 3")
    # Train rolling transitions through 2020. Labels are defined on changes
    # after each baseline composite, so 2018->2020 and 2020->2022 have
    # non-overlapping target periods even though the 2020 image is shared as
    # training endpoint / validation baseline. Predictors always end before t0.
    test = (2023, 2026)
    validation = (2020, 2022)
    earliest_start = first_year + 1  # at least one annual predictor year exists
    latest_start = min(2020 - transition_years, last_year - transition_years)
    train = tuple((start, start + transition_years)
                  for start in range(earliest_start, latest_start + 1))
    return train, (validation,), (test,)


def _prior_mean_indices(annual_directory: Path, transition_start: int, nodata: float,
                        sr_only: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Average yearly NDVI/NDBI using annual composites before transition t0."""
    years = range(max(2016, transition_start - 5), transition_start)
    ndvi_stack, ndbi_stack = [], []
    shape = None
    for year in years:
        path = annual_directory / f"annual_{year}.tif"
        if not path.is_file():
            continue
        with rasterio.open(path) as src:
            image = src.read()
            year_nodata = float(src.nodata if src.nodata is not None else nodata)
        if shape is None:
            shape = image.shape[1:]
        if image.shape[1:] != shape:
            raise ValueError("Temporal predictor annual composites are not grid-aligned.")
        valid = np.all(np.isfinite(image[:3]) & (image[:3] != year_nodata), axis=0)
        if sr_only:
            valid &= image[4] == 0
        ndvi = np.divide(image[1] - image[0], image[1] + image[0], out=np.full_like(image[0], np.nan), where=np.abs(image[1] + image[0]) > 1e-6)
        ndbi = np.divide(image[2] - image[1], image[2] + image[1], out=np.full_like(image[0], np.nan), where=np.abs(image[2] + image[1]) > 1e-6)
        ndvi_stack.append(np.where(valid, ndvi, np.nan))
        ndbi_stack.append(np.where(valid, ndbi, np.nan))
    if not ndvi_stack:
        return None
    ndvi_array, ndbi_array = np.stack(ndvi_stack), np.stack(ndbi_stack)
    ndvi_count, ndbi_count = np.isfinite(ndvi_array).sum(axis=0), np.isfinite(ndbi_array).sum(axis=0)
    prior_ndvi = np.divide(np.nansum(ndvi_array, axis=0), ndvi_count,
                           out=np.full(shape, np.nan, dtype="float32"), where=ndvi_count > 0)
    prior_ndbi = np.divide(np.nansum(ndbi_array, axis=0), ndbi_count,
                           out=np.full(shape, np.nan, dtype="float32"), where=ndbi_count > 0)
    valid = np.isfinite(prior_ndvi) & np.isfinite(prior_ndbi)
    if not valid.any():
        return None
    return prior_ndvi.astype("float32"), prior_ndbi.astype("float32"), valid


def _metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, Any]:
    predicted = (probability >= 0.5).astype("uint8")
    return {
        "samples": int(y.size), "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)) if np.unique(y).size == 2 else None,
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


def _pair_samples(annual_directory: Path, pair: tuple[int, int], driver_data: np.ndarray,
                  driver_names: list[str], driver_valid: np.ndarray, boundary_distance: np.ndarray, nodata: float, seed: int,
                  sr_only: bool, cap_per_class: int = 1200) -> tuple[np.ndarray, np.ndarray] | None:
    start, end = pair
    with rasterio.open(annual_directory / f"annual_{start}.tif") as a, rasterio.open(annual_directory / f"annual_{end}.tif") as b:
        before, after = a.read(), b.read()
    prior = _prior_mean_indices(annual_directory, start, nodata, sr_only)
    if prior is None:
        return None
    prior_ndvi, prior_ndbi, prior_valid = prior
    valid = driver_valid & np.all(np.isfinite(before[:3]) & (before[:3] != nodata), axis=0) & np.all(np.isfinite(after[:3]) & (after[:3] != nodata), axis=0)
    valid &= prior_valid
    if sr_only:
        valid &= (before[4] == 0) & (after[4] == 0)
    ndvi0 = np.divide(before[1] - before[0], before[1] + before[0], out=np.full_like(before[0], np.nan), where=np.abs(before[1] + before[0]) > 1e-6)
    ndvi1 = np.divide(after[1] - after[0], after[1] + after[0], out=np.full_like(after[0], np.nan), where=np.abs(after[1] + after[0]) > 1e-6)
    ndbi0 = np.divide(before[2] - before[1], before[2] + before[1], out=np.full_like(before[0], np.nan), where=np.abs(before[2] + before[1]) > 1e-6)
    ndbi1 = np.divide(after[2] - after[1], after[2] + after[1], out=np.full_like(after[0], np.nan), where=np.abs(after[2] + after[1]) > 1e-6)
    dndvi, dndbi = ndvi1 - ndvi0, ndbi1 - ndbi0
    positive = valid & (ndvi0 >= 0.4) & ((dndvi <= -0.15) | ((dndbi >= 0.10) & (dndvi <= -0.10)))
    negative = valid & (ndvi0 >= 0.4) & ~positive & (dndvi > -0.05)
    rng = np.random.default_rng(seed + start)
    sampled_x, sampled_y = [], []
    for label, mask in ((0, negative), (1, positive)):
        rows, cols = np.where(mask)
        if rows.size == 0:
            return None
        take = rng.choice(rows.size, min(cap_per_class, rows.size), replace=False)
        rows, cols = rows[take], cols[take]
        # Predictors come only from the baseline composite. Target-period
        # deltas are reserved for labels and never enter the feature matrix.
        spectral = np.stack([prior_ndvi[rows, cols], prior_ndbi[rows, cols]], axis=1)
        spatial = driver_data[:, rows, cols].T
        elevation = before[3, rows, cols, None]
        buffer_edge = boundary_distance[rows, cols, None]
        # Keep only time-invariant roadway/terrain/geometry predictors. Forest
        # edge and built-up distances are derived from the current comparison
        # stack; Hansen proximity is fixed to 2022 and can post-date old labels.
        # OSM road geometry has no historical vintage in this bundle. Exclude
        # it from temporal fits so modern road construction cannot leak into
        # earlier label windows; it remains in the current spatial model and
        # its road-only baseline comparison.
        safe = [i for i, name in enumerate(driver_names) if name == "slope_deg"]
        static_spatial = spatial[:, safe] if safe else np.empty((rows.size, 0))
        sampled_x.append(np.column_stack([static_spatial, spectral, elevation, buffer_edge]))
        sampled_y.append(np.full(rows.size, label, dtype="uint8"))
    return np.concatenate(sampled_x), np.concatenate(sampled_y)


@timed('temporal evaluation')
def evaluate_temporal_series(annual_directory: Path, stack_path: Path, boundaries_path: Path, drivers: Any,
                             nodata: float = -9999.0, seed: int = 42, transition_years: int = 2) -> dict[str, Any]:
    """Evaluate requested-length pairs with leakage-safe temporal holdouts."""
    annual_directory = Path(annual_directory)
    train_def, validation_def, test_def = temporal_split(transition_years)
    for pair in (*train_def, *validation_def, *test_def):
        for year in pair:
            if not (annual_directory / f"annual_{year}.tif").exists():
                return {"status": "unavailable", "reason": f"Missing annual composite for {year}.", "train_pairs": [], "validation_pairs": [], "test_pairs": []}
    with rasterio.open(stack_path) as src:
        nodata = float(src.nodata if src.nodata is not None else nodata)
        transform, _crs, shape = src.transform, src.crs, (src.height, src.width)
    boundaries = gpd.read_file(boundaries_path)
    if boundaries.crs is None:
        raise ValueError("Boundary sidecar has no CRS; cannot build temporal buffer-distance feature.")
    if "name" in boundaries:
        buffer_rows = boundaries[boundaries["name"].astype(str).str.contains("buffer", case=False, na=False)]
        boundaries = buffer_rows if not buffer_rows.empty else boundaries
    geometries = [g for g in boundaries.to_crs(drivers.crs).geometry if g is not None and not g.is_empty]
    if not geometries:
        raise ValueError("No usable analytical boundary geometry for temporal features.")
    inside = geometry_mask(geometries, out_shape=shape, transform=transform, invert=True)
    pixel_size = (abs(transform.a) + abs(transform.e)) / 2.0
    boundary_distance = distance_transform_edt(inside, sampling=(pixel_size, pixel_size)).astype("float32")
    def collect(pairs: tuple[tuple[int, int], ...], sr_only: bool) -> tuple[np.ndarray, np.ndarray, list[str]]:
        xs, ys, used = [], [], []
        for pair in pairs:
            sample = _pair_samples(annual_directory, pair, drivers.data, drivers.names, drivers.valid_mask, boundary_distance, nodata, seed, sr_only)
            if sample is None:
                LOGGER.warning("Skipping sparse transition %d->%d (missing one class or valid coverage).", *pair)
                continue
            xs.append(sample[0]); ys.append(sample[1]); used.append(f"{pair[0]}->{pair[1]}")
        if not xs:
            return np.empty((0, len(TEMPORAL_FEATURES))), np.empty(0, dtype="uint8"), used
        return np.concatenate(xs), np.concatenate(ys), used
    output: dict[str, Any] = {
        "transition_years": transition_years,
        "pair_definition": {"train": [list(p) for p in train_def], "validation": [list(p) for p in validation_def], "test": [list(p) for p in test_def]},
        "leakage_note": "Predictors end before each transition baseline (t0). Training pairs end by 2020; validation labels are post-2020 through 2022; the held-out 2023->2026 label period is separate. No extra full-year gap is required. Adjacent rolling training pairs can share annual endpoint imagery; temporal scores are exploratory when fewer than three training pairs are usable.",
        "feature_names": list(TEMPORAL_FEATURES),
        "excluded_temporal_features": [{"name": "distance_to_roads_m", "reason": "OSM road layer has no historical acquisition vintage; omitted from temporal model to avoid possible future-information leakage. It remains in spatial CV baselines."}],
        "feature_periods_by_pair": {
            f"{start}->{end}": temporal_feature_periods((start, end))
            for start, end in (*train_def, *validation_def, *test_def)
        },
        "comparisons": {},
    }
    for name, sr_only in (("with_toa_fallback", False), ("sr_only", True)):
        train_x, train_y, train_pairs = collect(train_def, sr_only)
        val_x, val_y, val_pairs = collect(validation_def, sr_only)
        test_x, test_y, test_pairs = collect(test_def, sr_only)
        for start, end in (*train_def, *validation_def, *test_def):
            features = temporal_feature_periods((start, end))
            assert_features_precede_labels(
                features,
                f"{start + 1}-01-01", f"{end}-04-30",
            )
            # t0 is the baseline transition year. Predictors must finish
            # before that annual Jan-April composite begins.
            assert_features_precede_t0(features, f"{start}-01-01")
        result: dict[str, Any] = {"candidate_train_pairs": [f"{a}->{b}" for a,b in train_def], "candidate_validation_pairs": [f"{a}->{b}" for a,b in validation_def], "candidate_test_pairs": [f"{a}->{b}" for a,b in test_def],
                                  "eligible_train_pairs": train_pairs, "eligible_validation_pairs": val_pairs, "eligible_test_pairs": test_pairs,
                                  "train_pairs_used": train_pairs, "validation_pairs_used": val_pairs, "test_pairs_used": test_pairs,
                                  "train_samples": int(train_y.size), "validation_samples": int(val_y.size), "test_samples": int(test_y.size)}
        result["evaluation_strength"] = "exploratory" if len(train_pairs) < 3 else "temporal_holdout"
        if np.unique(train_y).size < 2 or np.unique(test_y).size < 2:
            result["status"] = "insufficient_classes"
            result["reason"] = "At least one class is missing in training or held-out test samples; metrics are not estimated."
            output["comparisons"][name] = result
            continue
        chosen = {"n_estimators": 100, "max_depth": 8, "min_samples_leaf": 2}
        if np.unique(val_y).size == 2:
            candidates = [(100, 6, 2), (100, 8, 2), (200, 10, 3)]
            scored = []
            for n_trees, depth, leaf in candidates:
                candidate = RandomForestClassifier(n_estimators=n_trees, max_depth=depth, min_samples_leaf=leaf, class_weight="balanced", random_state=seed, n_jobs=-1)
                candidate.fit(train_x, train_y)
                probs = candidate.predict_proba(val_x)[:, 1]
                scored.append((roc_auc_score(val_y, probs), candidate, (n_trees, depth, leaf)))
            _, model, best = max(scored, key=lambda row: row[0])
            chosen = {"n_estimators": best[0], "max_depth": best[1], "min_samples_leaf": best[2]}
            result["validation"] = _metrics(val_y, model.predict_proba(val_x)[:, 1])
        else:
            model = RandomForestClassifier(**chosen, class_weight="balanced", random_state=seed, n_jobs=-1).fit(train_x, train_y)
            result["validation"] = {"status": "insufficient_classes"}
        result["status"] = "ok"
        result["hyperparameters"] = chosen
        result["test"] = _metrics(test_y, model.predict_proba(test_x)[:, 1])
        result["feature_importance"] = [
            {"feature": feature, "importance": float(value)}
            for feature, value in zip(output["feature_names"], model.feature_importances_)
        ]
        output["comparisons"][name] = result
    return output
