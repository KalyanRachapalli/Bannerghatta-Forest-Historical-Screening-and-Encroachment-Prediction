"""Spatially validated relative change-susceptibility modeling."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import geopandas as gpd
import joblib
import numpy as np
import rasterio
import sklearn
from rasterio.features import geometry_mask, rasterize, shapes
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree
from shapely.geometry import shape
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV

from atomic_io import atomic_path
from config import (
    BLOCK_SIZE_METERS,
    DEFAULT_TOTAL_SAMPLES,
    MAX_DISTANCE_GRID_PIXELS,
    MAX_SAMPLES_PER_BLOCK_FRACTION,
    MIN_HOLDOUT_BLOCKS,
    MIN_TOTAL_BLOCKS,
    PAST_END,
    PAST_START,
    PRESENT_END,
    PRESENT_START,
    RANDOM_SEED,
    RASTER_NODATA,
    TARGET_CRS,
)
from feature_policy import assert_features_precede_t0
from field_exports import enrich_patrol_zones
from performance import measure, record_detail, timed
from screening import ScreeningResult
from toa_stratification import (
    fallback_share_bin,
    period_fallback_share,
    sampled_fallback_shares,
    score_by_stratum,
    write_stratification,
)

LOGGER = logging.getLogger(__name__)


@dataclass
class DriverStack:
    """Aligned driver array and metadata used by the classifier."""

    data: np.ndarray
    names: list[str]
    valid_mask: np.ndarray
    transform: rasterio.Affine
    crs: rasterio.crs.CRS
    feature_periods: list[dict[str, Any]] | None = None


@dataclass
class ModelResult:
    """Model outputs exposed to the dashboard and data-download controls."""

    probability_path: Path
    high_zones_path: Path
    high_zones: gpd.GeoDataFrame
    metrics: dict[str, Any]
    feature_importance: list[dict[str, float | str | None]]
    uncertainty_path: Path | None = None


def _distance_to(source: np.ndarray, pixel_size: float) -> np.ndarray:
    """Return Euclidean distance in meters to true pixels.

    A missing source produces a constant far-distance layer rather than invalid
    samples; this keeps an otherwise valid driver schema for sparse AOIs.
    """
    if not source.any():
        far_distance = float(np.hypot(*source.shape) * pixel_size)
        return np.full(source.shape, far_distance, dtype="float32")
    return distance_transform_edt(~source, sampling=(pixel_size, pixel_size)).astype("float32")


def _road_mask(roads_path: Path, out_shape: tuple[int, int], transform: rasterio.Affine, crs: rasterio.crs.CRS) -> np.ndarray:
    """Rasterize WGS84 roads onto the analysis grid, including all line geometries."""
    roads = gpd.read_file(Path(roads_path))
    if roads.empty:
        return np.zeros(out_shape, dtype=bool)
    if roads.crs is None:
        raise ValueError("osm_roads.geojson has no CRS.")
    roads = roads.to_crs(crs)
    geometries = [geometry for geometry in roads.geometry if geometry is not None and not geometry.is_empty]
    if not geometries:
        return np.zeros(out_shape, dtype=bool)
    return rasterize(((geometry, 1) for geometry in geometries), out_shape=out_shape, transform=transform, fill=0, all_touched=True, dtype="uint8").astype(bool)


def _prior_spectral_indices(annual_directory: Path, t0: str, shape: tuple[int, int], nodata: float,
                            maximum_years: int = 5) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Average annual SR indices from at most five years strictly before t0."""
    from datetime import date
    cutoff = date.fromisoformat(t0)
    eligible_years = list(range(max(2016, cutoff.year - maximum_years), cutoff.year))
    ndvi_layers, ndbi_layers, used = [], [], []
    for year in eligible_years:
        path = annual_directory / f"annual_{year}.tif"
        if not path.is_file():
            continue
        with rasterio.open(path) as src:
            annual = src.read()
            if (src.height, src.width) != shape:
                raise ValueError(f"Annual predictor {year} is not aligned with the analysis grid.")
            annual_nodata = float(src.nodata if src.nodata is not None else nodata)
        valid = np.all(np.isfinite(annual[:3]) & (annual[:3] != annual_nodata), axis=0)
        if annual.shape[0] >= 5:
            valid &= (annual[4] == 0)  # avoid mixing TOA fallback into SR feature baselines
        ndvi = (annual[1] - annual[0]) / np.where(np.abs(annual[1] + annual[0]) > 1e-8, annual[1] + annual[0], np.nan)
        ndbi = (annual[2] - annual[1]) / np.where(np.abs(annual[2] + annual[1]) > 1e-8, annual[2] + annual[1], np.nan)
        ndvi_layers.append(np.where(valid, ndvi, np.nan).astype("float32"))
        ndbi_layers.append(np.where(valid, ndbi, np.nan).astype("float32"))
        used.append(year)
    if not used:
        raise ValueError(f"No usable SR annual predictor composite exists before t0={t0}; refusing same-window predictor leakage.")
    ndvi_array, ndbi_array = np.stack(ndvi_layers), np.stack(ndbi_layers)
    ndvi_count = np.isfinite(ndvi_array).sum(axis=0)
    ndbi_count = np.isfinite(ndbi_array).sum(axis=0)
    ndvi_mean = np.divide(np.nansum(ndvi_array, axis=0), ndvi_count,
                          out=np.full(shape, np.nan, dtype="float32"), where=ndvi_count > 0).astype("float32")
    ndbi_mean = np.divide(np.nansum(ndbi_array, axis=0), ndbi_count,
                          out=np.full(shape, np.nan, dtype="float32"), where=ndbi_count > 0).astype("float32")
    if not np.isfinite(ndvi_mean).any() or not np.isfinite(ndbi_mean).any():
        raise ValueError(f"No common SR predictor pixels exist before t0={t0}.")
    return ndvi_mean, ndbi_mean, f"{used[0]}-01-01", f"{used[-1]}-04-30"


@timed('driver stack')
def build_driver_stack(stack_path: Path, roads_path: Path, screening: ScreeningResult,
                       pixel_limit: int = MAX_DISTANCE_GRID_PIXELS,
                       boundaries_path: Path | None = None, include_osm_roads: bool = True,
                       feature_t0: str = PAST_START) -> DriverStack:
    """Assemble leakage-safe drivers from baseline imagery, terrain, roads, and earlier clearing."""
    with rasterio.open(Path(stack_path)) as dataset:
        data = dataset.read().astype("float32")
        transform, crs = dataset.transform, dataset.crs
        nodata = float(dataset.nodata if dataset.nodata is not None else RASTER_NODATA)
    if crs is None:
        raise ValueError("aoi_stack.tif has no CRS.")
    height, width = data.shape[1:]
    if height * width > pixel_limit:
        LOGGER.warning("Grid has %d pixels, exceeding the distance-memory limit of %d. Rebuild the input bundle at its configured fallback scale before modeling.", height * width, pixel_limit)
        raise MemoryError("Analysis grid exceeds configured distance-transform memory limit; use the fallback scale.")
    pixel_size = (abs(transform.a) + abs(transform.e)) / 2.0
    prior_ndvi, prior_ndbi, prior_start, prior_end = _prior_spectral_indices(
        Path(stack_path).parent / "annual_composites", feature_t0, (height, width), nodata,
    )
    prior_valid = np.isfinite(prior_ndvi) & np.isfinite(prior_ndbi)
    forest = prior_valid & (prior_ndvi >= 0.4)
    forest_edge = forest & ~binary_erosion(forest, structure=np.ones((3, 3), dtype=bool), border_value=0)
    built = prior_valid & (prior_ndbi > 0) & (prior_ndvi < 0.2)
    drivers = [_distance_to(forest_edge, pixel_size), _distance_to(built, pixel_size), data[6],
               prior_ndvi, prior_ndbi]
    names = ["distance_to_forest_edge_m", "distance_to_built_up_m", "slope_deg", "ndvi_baseline", "ndbi_baseline"]
    if include_osm_roads:
        roads = _road_mask(roads_path, (height, width), transform, crs)
        drivers.insert(0, _distance_to(roads, pixel_size))
        names.insert(0, "distance_to_roads_m")
    if boundaries_path is not None and Path(boundaries_path).exists():
        boundary_frame = gpd.read_file(boundaries_path)
        if boundary_frame.crs is not None and "name" in boundary_frame:
            analysis_rows = boundary_frame.loc[boundary_frame["name"] == "analytical_buffer_5km"]
            if not analysis_rows.empty:
                analysis_geometry = analysis_rows.to_crs(crs).geometry.union_all()
                analysis_mask = geometry_mask([analysis_geometry], out_shape=(height, width), transform=transform, invert=True)
                analysis_edge = analysis_mask & ~binary_erosion(analysis_mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
                drivers.append(_distance_to(analysis_edge, pixel_size))
                names.append("distance_to_buffer_edge_m")
    feature_periods: list[dict[str, Any]] = [
        {"name": "distance_to_forest_edge_m", "start": prior_start, "end": prior_end, "temporal_scope": "dated"},
        {"name": "distance_to_built_up_m", "start": prior_start, "end": prior_end, "temporal_scope": "dated"},
        {"name": "slope_deg", "start": None, "end": None, "temporal_scope": "static"},
        {"name": "ndvi_baseline", "start": prior_start, "end": prior_end, "temporal_scope": "dated"},
        {"name": "ndbi_baseline", "start": prior_start, "end": prior_end, "temporal_scope": "dated"},
    ]
    assert_features_precede_t0(feature_periods, feature_t0)
    historical = data[7]
    historical_valid = np.isfinite(historical) & (historical != nodata)
    historical_source = historical_valid & (historical > 0)
    if historical_source.any() and feature_t0 >= "2023-01-01":
        drivers.append(_distance_to(historical_source, pixel_size))
        names.append("historical_clearing_proximity_m")
        feature_periods.append({"name": "historical_clearing_proximity_m", "start": "2001-01-01", "end": "2022-12-31", "temporal_scope": "dated"})
        assert_features_precede_t0([feature_periods[-1]], feature_t0)
    else:
        LOGGER.warning("Pre-t0 historical clearing is unavailable for cutoff %s; excluding its distance predictor.", feature_t0)
    if include_osm_roads:
        feature_periods.append({"name": "distance_to_roads_m", "start": None, "end": None,
                                "temporal_scope": "static", "vintage": "unknown/current snapshot; not temporally verified"})
    combined = np.stack(drivers).astype("float32")
    valid = screening.valid_mask & np.all(np.isfinite(combined), axis=0) & prior_valid
    return DriverStack(combined, names, valid, transform, crs, feature_periods)


def _block_groups(rows: np.ndarray, cols: np.ndarray, transform: rasterio.Affine, block_size: int) -> np.ndarray:
    """Assign raster samples to EPSG:32643 spatial blocks."""
    xs = transform.c + (cols + 0.5) * transform.a
    ys = transform.f + (rows + 0.5) * transform.e
    return (np.floor(xs / block_size).astype("int64") * 10_000_000 + np.floor(ys / block_size).astype("int64"))


def _derive_block_size(labels: np.ndarray, valid: np.ndarray, transform: rasterio.Affine,
                       fallback: int = BLOCK_SIZE_METERS) -> tuple[int, dict[str, Any]]:
    """Estimate the label spatial-dependence range with a sampled variogram."""
    rows, cols = np.where(valid & (labels != 255))
    if rows.size < 50:
        return int(fallback), {"method": "fallback", "reason": "fewer than 50 labeled pixels"}
    rng = np.random.default_rng(RANDOM_SEED)
    take = rng.choice(rows.size, min(8_000, rows.size), replace=False)
    rows, cols = rows[take], cols[take]
    xy = np.column_stack([transform.c + (cols + 0.5) * transform.a,
                          transform.f + (rows + 0.5) * transform.e])
    values = (labels[rows, cols] == 1).astype("float32")
    if np.unique(values).size < 2:
        return int(fallback), {"method": "fallback", "reason": "single-class label sample"}
    k = min(9, len(xy))
    distances, indices = cKDTree(xy).query(xy, k=k, workers=-1)
    pair_distance = distances[:, 1:].ravel()
    pair_semivariance = (values[:, None] - values[indices[:, 1:]]) ** 2 * 0.5
    pair_semivariance = pair_semivariance.ravel()
    sill = float(np.var(values))
    edges = np.arange(0, 10_250, 250, dtype="float64")
    bin_ids = np.digitize(pair_distance, edges) - 1
    empirical = []
    for index in range(len(edges) - 1):
        values_in_bin = pair_semivariance[bin_ids == index]
        empirical.append(float(np.mean(values_in_bin)) if values_in_bin.size >= 30 else None)
    range_m = None
    for index in range(1, len(empirical) - 1):
        if empirical[index] is not None and empirical[index + 1] is not None and empirical[index] >= 0.95 * sill and empirical[index + 1] >= 0.95 * sill:
            range_m = float(edges[index + 1])
            break
    if range_m is None:
        range_m = float(fallback)
    block_size = int(np.clip(round((2 * range_m) / 250.0) * 250, 500, 5_000))
    return block_size, {"method": "empirical nearest-neighbor semivariogram of binary screening labels",
                        "sampled_pixels": len(xy), "sill": sill,
                        "lag_edges_m": edges[:-1].astype(int).tolist(), "semivariance": empirical,
                        "estimated_range_m": range_m, "block_size_m": block_size,
                        "fallback_used": range_m == float(fallback)}


def _purge_nearby_training(train_indices: np.ndarray, validation_indices: np.ndarray,
                           xy: np.ndarray, gap_meters: float) -> np.ndarray:
    """Remove training samples within the requested distance of validation points."""
    if gap_meters <= 0 or train_indices.size == 0 or validation_indices.size == 0:
        return train_indices
    tree = cKDTree(xy[validation_indices])
    distances, _ = tree.query(xy[train_indices], k=1, workers=-1)
    return train_indices[distances > gap_meters]


@timed('sampling')
def _balanced_samples(labels: np.ndarray, valid: np.ndarray, transform: rasterio.Affine, total_samples: int, block_size: int, cap_fraction: float, seed: int, min_distance_m: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select balanced pixels, cap block contributions, and enforce spacing."""
    rng = np.random.default_rng(seed)
    pixel_size = (abs(transform.a) + abs(transform.e)) / 2.0
    min_distance = float(min_distance_m or max(30.0, pixel_size * 3.0))
    class_target = max(1, total_samples // 2)
    chosen_rows: list[np.ndarray] = []
    chosen_cols: list[np.ndarray] = []
    chosen_labels: list[np.ndarray] = []
    for label in (0, 1):
        rows, cols = np.where(valid & (labels == label))
        if rows.size == 0:
            raise ValueError(f"No training pixels are available for class {label}.")
        target = min(class_target, rows.size)
        if target < class_target:
            LOGGER.warning("Class %d has only %d available samples; requested %d.", label, target, class_target)
        groups = _block_groups(rows, cols, transform, block_size)
        block_cap = max(1, int(np.ceil(class_target * cap_fraction)))
        pool: list[int] = []
        for group in rng.permutation(np.unique(groups)):
            candidates = np.flatnonzero(groups == group)
            rng.shuffle(candidates)
            pool.extend(candidates[:block_cap].tolist())
            if len(pool) >= target * 4:
                break
        # Spatial hash implements deterministic Poisson-style thinning with a
        # minimum distance, avoiding clusters of adjacent pixels in one patch.
        selected: list[int] = []
        buckets: dict[tuple[int, int], list[tuple[float, float]]] = {}
        min_distance_sq = min_distance * min_distance
        for candidate in rng.permutation(np.asarray(pool, dtype="int64")):
            x = transform.c + (cols[candidate] + 0.5) * transform.a
            y = transform.f + (rows[candidate] + 0.5) * transform.e
            cell = (int(np.floor(x / min_distance)), int(np.floor(y / min_distance)))
            nearby = [point for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                      for point in buckets.get((cell[0] + dx, cell[1] + dy), [])]
            if any((x - px) ** 2 + (y - py) ** 2 < min_distance_sq for px, py in nearby):
                continue
            selected.append(int(candidate))
            buckets.setdefault(cell, []).append((x, y))
            if len(selected) >= target:
                break
        if len(selected) < target:
            LOGGER.warning("Block and %dm spatial thinning limited class %d to %d/%d samples.", min_distance, label, len(selected), target)
        chosen_rows.append(rows[selected])
        chosen_cols.append(cols[selected])
        chosen_labels.append(np.full(len(selected), label, dtype="uint8"))
    return np.concatenate(chosen_rows), np.concatenate(chosen_cols), np.concatenate(chosen_labels)


def _scores(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    """Calculate robust binary classification scores, marking one-class AUC unavailable."""
    predicted = (probabilities >= 0.5).astype("uint8")
    ranked = np.argsort(probabilities)[::-1]
    positives = int(np.sum(y_true == 1))
    top_k = {f"top_{int(fraction * 100)}pct_capture": float(np.sum(y_true[ranked[:max(1, int(np.ceil(len(ranked) * fraction)))]] == 1) / positives) if positives else None for fraction in (0.05, 0.10, 0.20)}
    precision_at_k = {f"precision_at_{int(fraction * 100)}pct": float(np.sum(y_true[ranked[:max(1, int(np.ceil(len(ranked) * fraction)))]] == 1) / max(1, int(np.ceil(len(ranked) * fraction)))) for fraction in (0.05, 0.10, 0.20)}
    curve = []
    base_rate = positives / max(len(y_true), 1)
    for fraction in np.arange(0.05, 1.001, 0.05):
        selected = ranked[:max(1, int(np.ceil(len(ranked) * fraction)))]
        capture = float(np.sum(y_true[selected] == 1) / positives) if positives else None
        precision = float(np.sum(y_true[selected] == 1) / len(selected))
        curve.append({"top_fraction": float(fraction), "cumulative_gain": capture,
                      "lift": float(capture / fraction) if capture is not None and fraction else None,
                      "precision_at_fraction": precision,
                      "positives_in_selected": int(np.sum(y_true[selected] == 1)),
                      "positive_base_rate": float(base_rate)})
    return {
        "positive_class_base_rate": float(np.mean(y_true == 1)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if np.unique(y_true).size == 2 else None,
        "pr_auc": float(average_precision_score(y_true, probabilities)) if np.unique(y_true).size == 2 else None,
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=[0, 1]).tolist(),
        "gain_lift_curve": curve,
        **top_k,
        **precision_at_k,
    }


@timed('block-size sensitivity/bootstrap')
def _block_sensitivity(x: np.ndarray, y: np.ndarray, xy: np.ndarray, block_sizes: list[int],
                       seed: int, parameters: dict[str, Any]) -> list[dict[str, Any]]:
    """Refit across block choices and obtain group-cluster bootstrap AUC intervals."""
    output = []
    for variant, size in enumerate(sorted(set(block_sizes))):
        gx, gy = np.floor(xy[:, 0] / size).astype("int64"), np.floor(xy[:, 1] / size).astype("int64")
        groups = gx * 10_000_000 + gy
        unique = np.random.default_rng(seed + variant).permutation(np.unique(groups))
        held: list[int] = []
        count_by_class = {0: 0, 1: 0}
        target_groups = max(1, int(np.ceil(len(unique) * 0.2)))
        for group in unique:
            held.append(int(group))
            current = groups == group
            for label in (0, 1):
                count_by_class[label] += int(np.sum(y[current] == label))
            if len(held) >= target_groups and all(v > 0 for v in count_by_class.values()):
                break
        test = np.isin(groups, held)
        valid_idx, train_idx = np.flatnonzero(test), np.flatnonzero(~test)
        gap = size / 2.0
        train_idx = _purge_nearby_training(train_idx, valid_idx, xy, gap)
        if np.unique(y[valid_idx]).size < 2 or np.unique(y[train_idx]).size < 2:
            output.append({"block_size_m": size, "status": "insufficient_classes_after_buffer"})
            continue
        model = RandomForestClassifier(**parameters, class_weight="balanced", random_state=seed + variant, n_jobs=1)
        model.fit(x[train_idx], y[train_idx])
        prediction = model.predict_proba(x[valid_idx])[:, 1]
        auc = float(roc_auc_score(y[valid_idx], prediction))
        valid_groups = groups[valid_idx]
        group_ids = np.unique(valid_groups)
        rng = np.random.default_rng(seed + 2_000 + variant)
        boot = []
        for _ in range(300):
            draw = rng.choice(group_ids, size=group_ids.size, replace=True)
            picked = np.concatenate([np.flatnonzero(valid_groups == g) for g in draw])
            if np.unique(y[valid_idx[picked]]).size == 2:
                boot.append(float(roc_auc_score(y[valid_idx[picked]], prediction[picked])))
        output.append({"block_size_m": size, "buffer_gap_m": gap, "status": "ok", "roc_auc": auc,
                       "group_bootstrap_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if boot else None,
                       "bootstrap_replicates": len(boot), "holdout_samples": int(valid_idx.size)})
    return output


def train_spatial_model(drivers: DriverStack, screening: ScreeningResult, total_samples: int = DEFAULT_TOTAL_SAMPLES, block_size: int | None = None, cap_fraction: float = MAX_SAMPLES_PER_BLOCK_FRACTION, min_holdout_blocks: int = MIN_HOLDOUT_BLOCKS, min_total_blocks: int = MIN_TOTAL_BLOCKS, seed: int = RANDOM_SEED, annual_directory: Path | None = None) -> tuple[RandomForestClassifier, dict[str, Any], list[dict[str, float | str | None]]]:
    """Train a random forest with held-out spatial blocks and spatial-only CV."""
    positives = screening.vegetation_loss_mask | screening.new_built_up_mask
    pixel_size = (abs(drivers.transform.a) + abs(drivers.transform.e)) / 2.0
    # Index arrays preserve nodata as NaN. Require finite past NDVI and dNDVI
    # explicitly so an invalid reflectance pixel cannot enter class 0 merely
    # because ancillary distance/slope drivers are available there.
    usable = (
        screening.valid_mask
        & drivers.valid_mask
        & np.isfinite(screening.ndvi_past)
        & np.isfinite(screening.dndvi)
    )
    tiers = (("strict", 0.40, -0.05), ("relaxed", 0.30, -0.10))
    negative = np.zeros_like(positives, dtype=bool)
    for tier_name, ndvi_min, dndvi_min in tiers:
        negative = usable & ~positives & (screening.ndvi_past >= ndvi_min) & (screening.dndvi > dndvi_min)
        if negative.any():
            if tier_name != "strict":
                LOGGER.warning("Class 0 needed relaxed thresholds (NDVI >= %.2f, dNDVI > %.2f).", ndvi_min, dndvi_min)
            break
    if not negative.any():
        usable_dndvi = screening.dndvi[usable]
        median_dndvi = float(np.nanmedian(usable_dndvi)) if usable_dndvi.size else float("nan")
        raise ValueError(
            f"No stable-forest pixels for class 0: {int(usable.sum())} usable pixels, "
            f"{int((usable & (screening.ndvi_past >= 0.3)).sum())} with past NDVI >= 0.3, "
            f"median dNDVI {median_dndvi:.3f}. Check the Earth Engine export and Jan-Apr date windows."
        )
    separated_negative = negative & (_distance_to(positives, pixel_size) >= 100.0)
    if separated_negative.any():
        negative = separated_negative
    else:
        LOGGER.warning("No stable forest pixels remain 100 m from detected change; using all undisturbed forest for class 0.")
    labels = np.full(positives.shape, 255, dtype="uint8")
    labels[negative] = 0
    labels[positives & drivers.valid_mask] = 1
    if block_size is None:
        selected_block_size, block_size_diagnostic = _derive_block_size(labels, drivers.valid_mask, drivers.transform)
    else:
        selected_block_size = int(block_size)
        block_size_diagnostic = {"method": "user/configured", "block_size_m": selected_block_size}
    buffer_gap_meters = selected_block_size / 2.0
    rows, cols, y = _balanced_samples(labels, drivers.valid_mask & (labels != 255), drivers.transform, total_samples, selected_block_size, cap_fraction, seed)
    x = drivers.data[:, rows, cols].T
    record_detail(kind="model_input", grid_shape=list(drivers.valid_mask.shape),
                  samples=int(x.shape[0]), features=int(x.shape[1]))
    groups = _block_groups(rows, cols, drivers.transform, selected_block_size)
    xy = np.column_stack([drivers.transform.c + (cols + 0.5) * drivers.transform.a,
                          drivers.transform.f + (rows + 0.5) * drivers.transform.e])
    unique_groups = np.unique(groups)
    low_confidence = unique_groups.size < min_total_blocks
    holdout_count = max(min_holdout_blocks, int(np.ceil(unique_groups.size * 0.2)))
    holdout_count = min(holdout_count, max(1, unique_groups.size - 2))
    if unique_groups.size < min_total_blocks or holdout_count < min_holdout_blocks:
        low_confidence = True
        LOGGER.warning("Low-confidence validation: only %d spatial blocks (%d hold-out).", unique_groups.size, holdout_count)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_groups)
    holdout_groups_list: list[int] = []
    class_counts = {label: 0 for label in (0, 1)}
    for group in shuffled:
        members = groups == group
        for label in (0, 1):
            class_counts[label] += int(np.sum(y[members] == label))
        holdout_groups_list.append(int(group))
        if len(holdout_groups_list) >= holdout_count and all(value > 0 for value in class_counts.values()):
            break
    holdout_groups = np.asarray(holdout_groups_list, dtype="int64")
    test_mask = np.isin(groups, holdout_groups)
    train_mask = ~test_mask
    train_indices = np.flatnonzero(train_mask)
    test_indices = np.flatnonzero(test_mask)
    purged_train = _purge_nearby_training(train_indices, test_indices, xy, buffer_gap_meters)
    if purged_train.size and np.unique(y[purged_train]).size == 2:
        train_mask[:] = False
        train_mask[purged_train] = True
    if np.unique(y[train_mask]).size < 2:
        raise ValueError("Spatial hold-out left fewer than two training classes; adjust AOI or sampling settings.")
    # Sequential jobs avoid repeated joblib dispatch costs on these small spatial fits.
    # Keep samples, seeds, folds, estimators and evaluation repetitions unchanged.
    with measure('spatial CV'):
        model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1, class_weight="balanced")
        model.fit(x[train_mask], y[train_mask])
        cv_summary: dict[str, dict[str, float | None]] = {}
        fold_details: list[dict[str, Any]] = []
        comparison_folds: dict[str, list[dict[str, Any]]] = {}
        strata_truth: list[np.ndarray] = []
        strata_probability: list[np.ndarray] = []
        strata_share: list[np.ndarray] = []
        strata_groups: list[np.ndarray] = []
        pixel_fallback_share = sampled_fallback_shares(annual_directory, rows, cols) if annual_directory else None
        skipped_folds: list[dict[str, Any]] = []
        remaining_groups = np.unique(groups[train_mask])
        splits = min(5, remaining_groups.size)
        if splits >= 2:
            if splits < 5:
                LOGGER.warning("Reducing spatial CV folds to %d because blocks are scarce.", splits)
                low_confidence = True
            fold_scores: list[dict[str, Any]] = []
            road_idx = [i for i, name in enumerate(drivers.names) if name == "distance_to_roads_m"]
            group_masks = {
                "rf_without_buffer_edge": [i for i, name in enumerate(drivers.names) if name != "distance_to_buffer_edge_m"],
                "rf_without_roads": [i for i, name in enumerate(drivers.names) if name != "distance_to_roads_m"],
                "rf_without_spectral": list(range(len(drivers.names))),
                "rf_without_terrain": [i for i, name in enumerate(drivers.names) if name not in {"slope_deg", "elevation_m"}],
                "rf_without_historical_clearing": [i for i, name in enumerate(drivers.names) if "historical" not in name],
            }
            if "distance_to_buffer_edge_m" in drivers.names:
                group_masks["rf_without_buffer_edge"] = [i for i, name in enumerate(drivers.names) if name != "distance_to_buffer_edge_m"]
            spectral_names = {"ndvi_baseline", "ndbi_baseline"}
            group_masks["rf_without_spectral"] = [i for i, name in enumerate(drivers.names) if name not in spectral_names]
            for feature_index, feature_name in enumerate(drivers.names):
                group_masks[f"rf_without_{feature_name}"] = [i for i in range(len(drivers.names)) if i != feature_index]
            outer_indices = np.flatnonzero(train_mask)
            outer_groups = groups[outer_indices]
            repeated_splits: list[tuple[np.ndarray, np.ndarray]] = []
            for repeat in range(3):
                shuffled_groups = np.random.default_rng(seed + repeat).permutation(np.unique(outer_groups))
                for held_groups in np.array_split(shuffled_groups, splits):
                    validation_index = np.flatnonzero(np.isin(outer_groups, held_groups))
                    training_index = np.flatnonzero(~np.isin(outer_groups, held_groups))
                    training_index = _purge_nearby_training(training_index, validation_index,
                                                            xy[outer_indices], buffer_gap_meters)
                    if training_index.size and np.unique(y[outer_indices[training_index]]).size == 2 and np.unique(y[outer_indices[validation_index]]).size == 2:
                        repeated_splits.append((training_index, validation_index))
                    else:
                        skipped_folds.append({"repeat": repeat + 1, "fold": len(skipped_folds) + 1,
                                              "reason": "one class absent after spatial buffer purge",
                                              "training_pixels": int(training_index.size),
                                              "validation_pixels": int(validation_index.size)})
            for repeat_fold, (train_index, validation_index) in enumerate(repeated_splits):
                outer_train_index, outer_valid_index = outer_indices[train_index], outer_indices[validation_index]
                x_train, x_valid = x[outer_train_index], x[outer_valid_index]
                y_train, y_valid = y[outer_train_index], y[outer_valid_index]
                fold_model = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=2,
                                                    random_state=seed + repeat_fold, n_jobs=1, class_weight="balanced")
                fold_model.fit(x_train, y_train)
                fold_score = _scores(y_valid, fold_model.predict_proba(x_valid)[:, 1])
                fold_score["repeat_fold"] = repeat_fold
                fold_scores.append(fold_score)
                if pixel_fallback_share is not None:
                    strata_truth.append(y_valid)
                    strata_probability.append(fold_model.predict_proba(x_valid)[:, 1])
                    strata_share.append(pixel_fallback_share[outer_valid_index])
                    strata_groups.append(groups[outer_valid_index])
                edge_idx = [i for i, name in enumerate(drivers.names) if name == "distance_to_forest_edge_m"]
                comparators: dict[str, tuple[Any, list[int]]] = {
                    "distance_to_road_only": (LogisticRegression(class_weight="balanced", max_iter=500), road_idx),
                    "forest_edge_only": (LogisticRegression(class_weight="balanced", max_iter=500), edge_idx),
                    "logistic_all_features": (LogisticRegression(class_weight="balanced", max_iter=500), list(range(x.shape[1]))),
                    "random_score_control": (DummyClassifier(strategy="uniform", random_state=seed), list(range(x.shape[1]))),
                    "hist_gradient_boosting": (HistGradientBoostingClassifier(max_iter=100, learning_rate=0.08,
                        max_leaf_nodes=15, l2_regularization=1.0, random_state=seed + repeat_fold), list(range(x.shape[1]))),
                }
                for comparison_name, feature_indices in group_masks.items():
                    if feature_indices and len(feature_indices) < x.shape[1]:
                        comparators[comparison_name] = (RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=seed, n_jobs=1), feature_indices)
                for label, (comparator, indices) in comparators.items():
                    if not indices or len(np.unique(y_train)) < 2 or len(np.unique(y_valid)) < 2:
                        continue
                    with measure("HGB comparison" if label == "hist_gradient_boosting" else "ablations/comparators"):
                        comparator.fit(x_train[:, indices], y_train)
                        values = comparator.predict_proba(x_valid[:, indices])[:, 1] if hasattr(comparator, "predict_proba") else comparator.decision_function(x_valid[:, indices])
                        if label == "hist_gradient_boosting":
                            values = 1.0 / (1.0 + np.exp(-values))
                        score = _scores(y_valid, values)
                        comparison_folds.setdefault(label, []).append(score)
            fold_details = fold_scores
            for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "top_5pct_capture", "top_10pct_capture", "top_20pct_capture", "precision_at_5pct", "precision_at_10pct", "precision_at_20pct"):
                values = [score[metric] for score in fold_scores if score[metric] is not None]
                cv_summary[metric] = {"mean": float(np.mean(values)) if values else None, "std": float(np.std(values)) if values else None}
        else:
            LOGGER.warning("Too few spatial blocks for GroupKFold validation.")
            low_confidence = True
            repeated_splits = []
    with measure('randomized search'):
        tuning: dict[str, Any] = {"status": "unavailable", "reason": "Insufficient buffered spatial folds."}
        if splits >= 2 and len(repeated_splits) >= 2 and np.unique(y[train_mask]).size == 2:
            search_folds = repeated_splits[:min(5, len(repeated_splits))]
            search = RandomizedSearchCV(
                RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=1),
                param_distributions={"n_estimators": [100, 150, 200], "max_depth": [None, 8, 12],
                                     "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", 0.8]},
                n_iter=4, scoring="roc_auc", cv=search_folds, random_state=seed,
                n_jobs=1, refit=True, error_score="raise",
            )
            try:
                search.fit(x[train_mask], y[train_mask])
                model = search.best_estimator_
                tuning = {"status": "ok", "best_parameters": search.best_params_,
                          "buffered_group_cv_roc_auc": float(search.best_score_),
                          "candidate_fits": int(search.n_iter * len(search_folds))}
            except (ValueError, RuntimeError) as exc:
                tuning = {"status": "unavailable", "reason": f"Randomized search failed: {exc}"}
    final_parameters_for_eval = tuning.get("best_parameters", {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 2})
    sensitivity_sizes = [1_000, 2_000, 5_000]
    block_sensitivity = _block_sensitivity(x, y, xy, sensitivity_sizes, seed, final_parameters_for_eval)
    holdout_probabilities = model.predict_proba(x[test_mask])[:, 1]
    holdout = _scores(y[test_mask], holdout_probabilities)
    if holdout["roc_auc"] is None:
        LOGGER.warning("Hold-out contains one class; permutation importance and ROC-AUC are unavailable.")
        low_confidence = True
    importance: list[dict[str, float | str | None]] = [{"driver": name, "impurity_importance": float(value), "permutation_importance": None} for name, value in zip(drivers.names, model.feature_importances_)]
    with measure('importance'):
        if holdout["roc_auc"] is not None:
            permutation = permutation_importance(model, x[test_mask], y[test_mask], scoring="roc_auc", n_repeats=8, random_state=seed, n_jobs=1)
            for row, value in zip(importance, permutation.importances_mean):
                row["permutation_importance"] = float(value)
    comparison_summary = {name: {metric: {"mean": float(np.mean([s[metric] for s in scores if s.get(metric) is not None])) if any(s.get(metric) is not None for s in scores) else None, "std": float(np.std([s[metric] for s in scores if s.get(metric) is not None])) if any(s.get(metric) is not None for s in scores) else None} for metric in ("roc_auc", "pr_auc", "top_5pct_capture", "top_10pct_capture", "top_20pct_capture", "precision_at_5pct", "precision_at_10pct", "precision_at_20pct")} for name, scores in comparison_folds.items()}
    comparison_summary["random_forest_all_features"] = {metric: cv_summary.get(metric) for metric in ("roc_auc", "pr_auc", "top_5pct_capture", "top_10pct_capture", "top_20pct_capture", "precision_at_5pct", "precision_at_10pct", "precision_at_20pct")}
    for name, reason in {
        "distance_to_road_only": "Not applicable: a road-only fit could not be estimated in every spatial CV fold.",
        "forest_edge_only": "Not applicable: a forest-edge-only fit could not be estimated in every spatial CV fold.",
        "rf_without_roads": "Not applicable: the run excludes road distance already or the feature was unavailable.",
        "logistic_all_features": "Not applicable: logistic regression could not be estimated in every spatial CV fold.",
        "random_score_control": "Not applicable: random-control scores could not be estimated in every spatial CV fold.",
        "hist_gradient_boosting": "Not applicable: histogram gradient-boosting scores could not be estimated in every buffered spatial CV fold.",
        "rf_without_buffer_edge": "Not applicable: buffer-edge distance is not a predictor in the current spatial RF.",
        "rf_without_spectral": "Not applicable: the spectral ablation could not be estimated with the available features or buffered folds.",
        "rf_without_terrain": "Not applicable: terrain features were unavailable or absent from the feature schema.",
        "rf_without_historical_clearing": "Not applicable: historical-clearing proximity was unavailable or absent from the feature schema.",
    }.items():
        comparison_summary.setdefault(name, {"status": "not_applicable", "reason": reason})
    training_digest = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
    metrics: dict[str, Any] = {"spatial_cv": cv_summary, "spatial_cv_folds": fold_details, "model_comparisons": comparison_summary, "holdout": holdout, "low_confidence_validation": low_confidence, "total_blocks": int(unique_groups.size), "holdout_blocks": int(holdout_count), "samples": int(y.size), "feature_names": drivers.names, "training_data_sha256": training_digest,
                              "spatial_validation_design": {"block_size_m": selected_block_size, "block_size_diagnostic": block_size_diagnostic, "buffer_gap_m": buffer_gap_meters, "minimum_sample_spacing_m": max(30.0, pixel_size * 3.0), "group_kfold_repeats": 3, "buffer_purging": True, "skipped_folds": skipped_folds, "hyperparameter_search": tuning},
                              "block_size_sensitivity": block_sensitivity}
    if strata_truth:
        metrics["toa_fallback_spatial_cv"] = score_by_stratum(
            np.concatenate(strata_truth), np.concatenate(strata_probability),
            np.concatenate(strata_share), grouping=np.concatenate(strata_groups),
        )
    # The production model learns from all balanced samples after validation.
    final_parameters = tuning.get("best_parameters", {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 2})
    final_model = RandomForestClassifier(**final_parameters, random_state=seed, n_jobs=1, class_weight="balanced")
    with measure("final model training"):
        final_model.fit(x, y)
    return final_model, metrics, importance


def train_domain_model(drivers: DriverStack, screening: ScreeningResult, domain: str,
                       total_samples: int = DEFAULT_TOTAL_SAMPLES, seed: int = RANDOM_SEED,
                       block_size: int = BLOCK_SIZE_METERS) -> tuple[RandomForestClassifier, DriverStack, dict[str, Any]]:
    """Fit a separate loss or built-up classifier and return its prediction domain."""
    if domain == "vegetation_loss":
        domain_mask = screening.valid_mask & (screening.ndvi_past >= 0.4)
        positive = screening.vegetation_loss_mask & domain_mask
        negative = domain_mask & ~positive & (screening.dndvi > -0.05)
        if not negative.any():
            negative = domain_mask & ~positive
    elif domain == "built_up":
        preexisting_built = screening.valid_mask & (screening.ndbi_past > 0.0) & (screening.ndvi_past < 0.2)
        domain_mask = screening.valid_mask & ~preexisting_built
        positive = screening.new_built_up_mask & domain_mask
        negative = domain_mask & ~positive
    else:
        raise ValueError("domain must be 'vegetation_loss' or 'built_up'.")
    labels = np.full(domain_mask.shape, 255, dtype="uint8")
    labels[negative] = 0
    labels[positive] = 1
    sampling_valid = domain_mask & drivers.valid_mask & (labels != 255)
    rows, cols, y = _balanced_samples(labels, sampling_valid, drivers.transform, total_samples,
                                      block_size, MAX_SAMPLES_PER_BLOCK_FRACTION, seed)
    x = drivers.data[:, rows, cols].T
    groups = _block_groups(rows, cols, drivers.transform, block_size)
    unique = np.unique(groups)
    holdout_count = min(max(1, int(np.ceil(unique.size * 0.2))), max(1, unique.size - 1))
    test_mask = np.isin(groups, np.random.default_rng(seed + 100).permutation(unique)[:holdout_count])
    train_mask = ~test_mask
    if np.unique(y[train_mask]).size < 2:
        train_mask = np.ones(y.shape, dtype=bool)
        test_mask = np.zeros(y.shape, dtype=bool)
    model = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=seed, n_jobs=1)
    model.fit(x[train_mask], y[train_mask])
    holdout = _scores(y[test_mask], model.predict_proba(x[test_mask])[:, 1]) if test_mask.any() and np.unique(y[test_mask]).size == 2 else {"status": "insufficient_spatial_holdout_classes"}
    prediction_drivers = DriverStack(drivers.data, drivers.names, drivers.valid_mask & domain_mask,
                                     drivers.transform, drivers.crs)
    return model, prediction_drivers, {"domain": domain, "domain_pixels": int(domain_mask.sum()),
                                       "positive_pixels": int(positive.sum()), "negative_pixels": int(negative.sum()),
                                       "training_samples": int(y.size), "spatial_holdout": holdout,
                                       "score_interpretation": "domain-specific empirical percentile rank, not calibrated probability"}


@timed('exports')
def predict_probability_raster(model: RandomForestClassifier, drivers: DriverStack, output_path: Path, chunk_rows: int = 1_024) -> Path:
    """Write an empirical 0–100 percentile-rank raster (not calibrated probabilities)."""
    output_path = Path(output_path)
    height, width = drivers.valid_mask.shape
    profile = {"driver": "GTiff", "height": height, "width": width, "count": 1, "dtype": "float32", "crs": drivers.crs, "transform": drivers.transform, "nodata": RASTER_NODATA, "compress": "deflate"}
    with atomic_path(output_path) as temporary:
        with rasterio.open(temporary, "w", **profile) as target:
            for start in range(0, height, chunk_rows):
                end = min(height, start + chunk_rows)
                valid = drivers.valid_mask[start:end]
                block = np.full((end - start, width), RASTER_NODATA, dtype="float32")
                if valid.any():
                    features = drivers.data[:, start:end, :].transpose(1, 2, 0)[valid]
                    block[valid] = model.predict_proba(features)[:, 1].astype("float32") * 100.0
                target.write(block, 1, window=((start, end), (0, width)))
        # Balanced training does not produce population-calibrated probabilities.
        # Convert the RF score distribution to empirical percentile ranks.
        bins = 10_000
        histogram = np.zeros(bins, dtype="int64")
        with rasterio.open(temporary, "r+") as target:
            for start in range(0, height, chunk_rows):
                end = min(height, start + chunk_rows)
                values = target.read(1, window=((start, end), (0, width)))
                valid = np.isfinite(values) & (values != RASTER_NODATA)
                if valid.any():
                    histogram += np.histogram(values[valid], bins=bins, range=(0.0, 100.0))[0]
            total = int(histogram.sum())
            if total:
                midrank = (np.cumsum(histogram) - histogram / 2.0) / total * 100.0
                for start in range(0, height, chunk_rows):
                    end = min(height, start + chunk_rows)
                    values = target.read(1, window=((start, end), (0, width)))
                    valid = np.isfinite(values) & (values != RASTER_NODATA)
                    if valid.any():
                        indices = np.floor(np.clip(values[valid], 0, 100) / 100.0 * bins).astype("int64")
                        indices = np.minimum(indices, bins - 1)
                        values[valid] = midrank[indices].astype("float32")
                        target.write(values, 1, window=((start, end), (0, width)))
            target.update_tags(SCORE_TYPE="empirical_percentile_rank", SCORE_RANGE="0-100",
                               DISCLAIMER="Relative ranking only; not calibrated future probabilities or confirmed change.")
    return output_path


@timed('exports')
def predict_uncertainty_raster(model: RandomForestClassifier, drivers: DriverStack, output_path: Path, chunk_rows: int = 512) -> Path:
    """Write per-pixel standard deviation across tree votes (rank uncertainty)."""
    output_path = Path(output_path)
    height, width = drivers.valid_mask.shape
    profile = {"driver": "GTiff", "height": height, "width": width, "count": 1, "dtype": "float32", "crs": drivers.crs, "transform": drivers.transform, "nodata": RASTER_NODATA, "compress": "deflate"}
    with atomic_path(output_path) as temporary, rasterio.open(temporary, "w", **profile) as target:
        for start in range(0, height, chunk_rows):
            end = min(height, start + chunk_rows)
            valid = drivers.valid_mask[start:end]
            block = np.full((end - start, width), RASTER_NODATA, dtype="float32")
            if valid.any():
                features = drivers.data[:, start:end, :].transpose(1, 2, 0)[valid]
                votes = np.stack([tree.predict_proba(features)[:, 1] for tree in model.estimators_], axis=0)
                block[valid] = votes.std(axis=0).astype("float32") * 100.0
            target.write(block, 1, window=((start, end), (0, width)))
    return output_path


def build_bivariate_priority_raster(rank_path: Path, uncertainty_path: Path, output_path: Path) -> Path:
    """Encode relative-rank and vote-uncertainty bins as a 3x3 GeoTIFF class."""
    with rasterio.open(rank_path) as rank_src, rasterio.open(uncertainty_path) as uncertainty_src:
        if (rank_src.width, rank_src.height, rank_src.transform, rank_src.crs) != (uncertainty_src.width, uncertainty_src.height, uncertainty_src.transform, uncertainty_src.crs):
            raise ValueError("Rank and uncertainty rasters must be grid-aligned to build the bivariate layer.")
        profile = rank_src.profile.copy()
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        profile.update(count=1, dtype="uint8", nodata=255, compress="deflate")
        rank = rank_src.read(1)
        uncertainty = uncertainty_src.read(1)
        valid = np.isfinite(rank) & np.isfinite(uncertainty) & (rank != RASTER_NODATA) & (uncertainty != RASTER_NODATA)
        rank_bin = np.digitize(rank, [33.333, 66.667]).astype("uint8")
        uncertainty_bin = np.digitize(uncertainty, [33.333, 66.667]).astype("uint8")
        classes = np.full(rank.shape, 255, dtype="uint8")
        classes[valid] = rank_bin[valid] * 3 + uncertainty_bin[valid] + 1
    with atomic_path(output_path) as temporary, rasterio.open(temporary, "w", **profile) as target:
        target.write(classes, 1)
        target.set_band_description(1, "Bivariate relative-rank x vote-uncertainty class (1-9)")
        target.update_tags(LEGEND="rank low/medium/high by uncertainty low/medium/high; class=rank_bin*3+uncertainty_bin+1",
                           DISCLAIMER="Relative screening rank and model vote spread; not probability or a confidence interval.")
    return Path(output_path)


@timed('exports')
def vectorize_high_zones(probability_path: Path, high_threshold: float = 70.0, min_area_hectares: float = 0.25) -> gpd.GeoDataFrame:
    """Smooth and vectorize high-susceptibility zones using the raster transform."""
    with rasterio.open(Path(probability_path)) as dataset:
        rank_score = dataset.read(1)
        valid = rank_score != RASTER_NODATA
        smooth = gaussian_filter(np.where(valid, rank_score, 0.0), sigma=1.0)
        binary = valid & (smooth >= high_threshold)
        closed = cv2.morphologyEx(binary.astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 3), dtype="uint8")).astype(bool)
        records: list[dict[str, Any]] = []
        for number, (geometry, value) in enumerate(shapes(closed.astype("uint8"), mask=closed, transform=dataset.transform), start=1):
            if value != 1:
                continue
            polygon = shape(geometry).simplify(abs(dataset.transform.a) * 0.5, preserve_topology=True)
            area_ha = polygon.area / 10_000.0 if dataset.crs.to_string() == TARGET_CRS else gpd.GeoSeries([polygon], crs=dataset.crs).to_crs(TARGET_CRS).area.iloc[0] / 10_000.0
            if area_ha < min_area_hectares:
                continue
            mask = geometry_mask([polygon], out_shape=rank_score.shape, transform=dataset.transform, invert=True) & valid
            records.append({"id": number, "risk_class": "High", "mean_rank": float(rank_score[mask].mean()), "area_ha": float(area_ha), "geometry": polygon})
        if not records:
            return gpd.GeoDataFrame({"id": [], "risk_class": [], "mean_rank": [], "area_ha": []}, geometry=[], crs=dataset.crs)
        return gpd.GeoDataFrame(records, geometry="geometry", crs=dataset.crs)


@timed('model orchestration')
def run_susceptibility_model(stack_path: Path, roads_path: Path, screening: ScreeningResult,
                             output_directory: Path, total_samples: int = DEFAULT_TOTAL_SAMPLES,
                             high_threshold: float = 70.0, transition_years: int = 2,
                             include_osm_roads: bool = True, feature_t0: str = PAST_START) -> ModelResult:
    """Train, predict, vectorize, and persist all Module 2 outputs."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    boundaries_path = Path(stack_path).parent / "aoi_boundaries.geojson"
    drivers = build_driver_stack(stack_path, roads_path, screening, boundaries_path=boundaries_path,
                                 include_osm_roads=include_osm_roads, feature_t0=feature_t0)
    annual_directory = Path(stack_path).parent / "annual_composites"
    model, metrics, importance = train_spatial_model(
        drivers, screening, total_samples=total_samples,
        annual_directory=annual_directory if annual_directory.is_dir() else None,
    )
    model_path = output_directory / "random_forest.joblib"
    with tempfile.NamedTemporaryFile(dir=output_directory, prefix="random_forest.", suffix=".part", delete=False) as temp_model:
        temporary_model_path = Path(temp_model.name)
    try:
        joblib.dump(model, temporary_model_path, compress=3)
        temporary_model_path.replace(model_path)
    finally:
        temporary_model_path.unlink(missing_ok=True)
    domain_summaries: dict[str, Any] = {}
    for domain_name in ("vegetation_loss", "built_up"):
        try:
            domain_model, domain_drivers, domain_summary = train_domain_model(
                drivers, screening, domain_name, total_samples=total_samples,
            )
            stem = "vegetation_loss" if domain_name == "vegetation_loss" else "built_up"
            domain_model_path = output_directory / f"{stem}_model.joblib"
            with tempfile.NamedTemporaryFile(dir=output_directory, prefix=stem + ".", suffix=".part", delete=False) as stream:
                domain_tmp = Path(stream.name)
            try:
                joblib.dump(domain_model, domain_tmp, compress=3)
                domain_tmp.replace(domain_model_path)
            finally:
                domain_tmp.unlink(missing_ok=True)
            domain_raster = predict_probability_raster(
                domain_model, domain_drivers, output_directory / f"{stem}_susceptibility.tif",
            )
            domain_summary.update({"status": "available", "model_path": str(domain_model_path),
                                   "prediction_path": str(domain_raster)})
        except ValueError as exc:
            domain_summary = {"status": "unavailable", "reason": str(exc)}
            LOGGER.warning("Separate %s model unavailable: %s", domain_name, exc)
        domain_summaries[domain_name] = domain_summary
    metrics["separate_domain_models"] = domain_summaries
    model_metadata = {
        "model_file": model_path.name,
        "model_class": "sklearn.ensemble.RandomForestClassifier",
        "sklearn_version": sklearn.__version__,
        "feature_names": drivers.names,
        "training_samples": int(metrics["samples"]),
        "training_data_sha256": metrics["training_data_sha256"],
        "training_parameters": model.get_params(),
        "score_interpretation": "empirical percentile rank; not calibrated probability",
    }
    metadata_path = output_directory / "model_artifact_metadata.json"
    metadata_tmp = metadata_path.with_suffix(".json.part")
    metadata_tmp.write_text(json.dumps(model_metadata, indent=2, allow_nan=False), encoding="utf-8")
    metadata_tmp.replace(metadata_path)
    metrics["feature_periods"] = drivers.feature_periods or []
    metrics["label_period"] = {"t0": feature_t0, "baseline": [PAST_START, PAST_END], "comparison": [PRESENT_START, PRESENT_END], "label_definition": "thresholded NDVI/NDBI change candidates"}
    stratification: dict[str, Any] = {
        "definition": "Spatial bins use the sampled validation blocks' mean pixel-level annual fallback share. Temporal bins use the area-weighted fallback share across annual composites in each held-out transition window.",
        "bins": {"0%": "zero observed fallback", "0-1%": "greater than zero and at most 1%", ">1%": "greater than 1%"},
        "spatial_cv": metrics.get("toa_fallback_spatial_cv", []), "temporal": [],
        "annual_fallback_share": [],
        "limitations": "Strata are descriptive, repeated spatial CV folds reuse observations, and thin or empty strata are not interpretable as stable performance estimates.",
    }
    if annual_directory.is_dir() and boundaries_path.is_file():
        from temporal_model import evaluate_temporal_series

        temporal = evaluate_temporal_series(annual_directory, Path(stack_path), boundaries_path, drivers, transition_years=transition_years)
        metrics["temporal_evaluation"] = temporal
        test_pairs = temporal.get("pair_definition", {}).get("test", [])
        if test_pairs:
            test_start, test_end = test_pairs[0]
            share = period_fallback_share(annual_directory, int(test_start), int(test_end))
            if share is not None:
                stratum = fallback_share_bin(share)
                for name, result in temporal.get("comparisons", {}).items():
                    test_metrics = result.get("test")
                    if test_metrics:
                        stratification["temporal"].append({
                            "model": name, "transition_pair": f"{test_start}->{test_end}",
                            "fallback_share": share, "fallback_share_bin": stratum,
                            "samples": int(test_metrics.get("samples", 0)),
                            "accuracy": test_metrics.get("accuracy"), "precision": test_metrics.get("precision"),
                            "recall": test_metrics.get("recall"), "roc_auc": test_metrics.get("roc_auc"),
                            "status": result.get("evaluation_strength", result.get("status", "available")),
                        })
        for annual_path in sorted(annual_directory.glob("annual_*.tif")):
            try:
                year = int(annual_path.stem.rsplit("_", 1)[1])
            except ValueError:
                continue
            share = period_fallback_share(annual_directory, year, year)
            if share is not None:
                stratification["annual_fallback_share"].append({
                    "year": year, "fallback_share": share,
                    "fallback_share_percent": share * 100,
                    "fallback_share_bin": fallback_share_bin(share),
                })
        shares = [row["fallback_share"] for row in stratification["annual_fallback_share"]]
        if shares and max(shares) < 0.002:
            stratification["interpretation"] = (
                "TOA fallback was below about 0.2% of valid pixels per year in this run; SR/TOA mixing is unlikely to matter. "
                "Thin strata remain descriptive and should not be over-interpreted."
            )
        else:
            stratification["interpretation"] = "Fallback shares vary across years; inspect stratum sample counts and do not over-interpret thin strata."
        metrics["three_year_baseline"] = {
            "description": "Existing current-window susceptibility model; spatial CV and spatial holdout are retained for context and are not directly equivalent to the temporal test split.",
            "spatial_cv": metrics.get("spatial_cv"),
            "holdout": metrics.get("holdout"),
        }
        with atomic_path(output_directory / "temporal_evaluation.json") as temporary:
            temporary.write_text(json.dumps(temporal, indent=2), encoding="utf-8")
        temporal_importance = [
            {"comparison": comparison, **row}
            for comparison, result in temporal.get("comparisons", {}).items()
            for row in result.get("feature_importance", [])
        ]
        with atomic_path(output_directory / "temporal_feature_importance.json") as temporary:
            temporary.write_text(json.dumps(temporal_importance, indent=2), encoding="utf-8")
        with atomic_path(output_directory / "temporal_feature_importance.csv") as temporary, temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["comparison", "feature", "importance"])
            writer.writeheader()
            writer.writerows(temporal_importance)
    else:
        stratification["status"] = "unavailable"
        stratification["reason"] = "Annual composite sidecars are unavailable."
    metrics["toa_fallback_stratification"] = stratification
    write_stratification(output_directory, stratification)
    probability_path = predict_probability_raster(model, drivers, output_directory / "change_susceptibility.tif")
    uncertainty_path = predict_uncertainty_raster(model, drivers, output_directory / "susceptibility_uncertainty.tif")
    build_bivariate_priority_raster(probability_path, uncertainty_path,
                                                     output_directory / "rank_uncertainty_bivariate.tif")
    high_zones = vectorize_high_zones(probability_path, high_threshold=high_threshold)
    high_zones = enrich_patrol_zones(high_zones, Path(roads_path), boundaries_path)
    high_path = output_directory / "high_susceptibility_zones.geojson"
    with atomic_path(high_path) as temporary:
        high_zones.to_crs("EPSG:4326").to_file(temporary, driver="GeoJSON")
    with atomic_path(output_directory / "model_metrics.json") as temporary:
        temporary.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    comparison_rows = []
    for name, score_set in metrics.get("model_comparisons", {}).items():
        row = {"model": name}
        row["status"] = score_set.get("status", "evaluated")
        for metric, summary in score_set.items():
            if isinstance(summary, dict):
                row[f"{metric}_mean"] = summary.get("mean")
                row[f"{metric}_std"] = summary.get("std")
        comparison_rows.append(row)
    comparison_fields = sorted({key for row in comparison_rows for key in row}) or ["model"]
    with atomic_path(output_directory / "model_comparison.csv") as temporary, temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=comparison_fields); writer.writeheader(); writer.writerows(comparison_rows)
    with atomic_path(output_directory / "feature_importance.json") as temporary:
        temporary.write_text(json.dumps(importance, indent=2, allow_nan=False), encoding="utf-8")
    with atomic_path(output_directory / "feature_importance.csv") as temporary, temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["driver", "impurity_importance", "permutation_importance"])
            writer.writeheader()
            writer.writerows(importance)
    return ModelResult(probability_path, high_path, high_zones, metrics, importance, uncertainty_path)
