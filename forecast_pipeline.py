"""Train, evaluate and publish the separate 2026–2029 forecast artifact set."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
import sklearn
from rasterio.features import shapes
from scipy.stats import rankdata
from shapely.geometry import shape
from threadpoolctl import threadpool_limits

from atomic_io import atomic_path
from config import PipelineSettings
from feature_policy import assert_forecast_cohorts
from forecast_data import (
    BAND_TOA,
    BUILT_PROB_BAND,
    NODATA,
    PAIR_YEARS,
    SCHEMA,
    YEARS,
    acquire_live_inputs,
    annual_path,
    generate_demo,
    local_forecast_years,
    validate_inputs,
    write_json,
)
from forecast_experiments import (
    calibration_cv,
    compare_features,
    compare_labels,
    compare_toa,
    drop_cohort_duplicates,
    duplicate_counts,
    temporal_cv,
    tune_hgb,
)
from forecast_features import (
    EXTRA_FEATURES,
    FEATURES,
    REFIT,
    TEST,
    TRAIN,
    anchor_predictors,
    feature_dates,
    labeled_outcomes,
    read_roads,
    thin_sample,
)
from forecast_model import (
    CANDIDATES,
    SEED,
    WIDE_CANDIDATES,
    AveragedClassifier,
    Samples,
    block_sensitivity,
    buffered_folds,
    calibrate,
    crossfit,
    evaluation_sample,
    fit_benchmarks,
    forest,
    hgb_classifier,
    model_metrics,
    objective_summary,
    predict,
    predict_comparisons,
    residual_block_size,
    select_forest,
    shared_block_size,
)
from forecast_uncertainty import paired_intervals, pooled_intervals
from gee_pipeline import EarthEngineSetupError
from performance import StageRecorder, _active, measure, timed
from run_metadata import _sha256
from slack_integration import notify as slack_notify
from slack_integration.messages import FORECAST as SLACK_FORECAST

LOGGER = logging.getLogger(__name__)
DISCLAIMER = "Verify on the ground before action. Probabilities estimate the satellite-derived forest-to-built conversion proxy."
MAIN = "multi_horizon_rf"
THREE = "three_year_only_rf"
ENSEMBLE = "rf_hgb_ensemble"
MANIFEST = "forecast_manifest.json"
BOUNDARY_FILE = "aoi_boundaries.geojson"
PAIRED = "paired_snapshot_rf"
PAIRED_FEATURES = ("d_edge", "d_built", "d_boundary", "slope", "elevation", "aspect_sin", "aspect_cos",
                   "ndvi", "nbr", "bsi", "rain_anomaly")
PAIRED_NOTE = ("Three-year probabilities are scenario estimates from a five-year satellite-derived transition. "
               "The conversion assumes a constant annual change rate. Verify on the ground before action.")


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with atomic_path(path) as temporary, temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _save_export_boundary(inputs, output):
    source = inputs / BOUNDARY_FILE
    destination = output / BOUNDARY_FILE
    if source.resolve() != destination.resolve():
        with atomic_path(destination) as temporary:
            shutil.copyfile(source, temporary)


@timed("train_samples")
def _train_samples(root, profile, inside, geometry, roads, sample_target, spacing, *,
                   persistence=False, built_prob_threshold=None, extra_features=False, neg_ratio=1,
                   cohorts=TRAIN, outcome_cutoff=2021, toa_diagnostics=False):
    if any(end > outcome_cutoff for _, end in cohorts):
        raise ValueError("Sample outcomes must not extend beyond their explicit training cutoff.")
    arrays, counts, dates, toa_rows = [], [], {}, []
    feature_options = {"extra_features": True} if extra_features else {}
    by_anchor = {}
    for anchor, end in cohorts:
        by_anchor.setdefault(anchor, []).append(end)
    horizon_col = FEATURES.index("horizon_years")
    for anchor, endpoints in sorted(by_anchor.items()):
        x, xy, pixels, anchor_toa, dates[str(anchor)] = anchor_predictors(root, anchor, profile, inside, geometry, roads.get(anchor), **feature_options)
        if toa_diagnostics:
            with rasterio.open(annual_path(root, anchor)) as annual:
                desc = annual.descriptions
                if all(band in desc for band in BAND_TOA):
                    index = [desc.index(band) + 1 for band in BAND_TOA]
                    band_flags = annual.read(index)[:, pixels[0], pixels[1]].T
                    band_flags[band_flags == NODATA] = np.nan
                else:
                    band_flags = np.full((len(x), len(BAND_TOA)), np.nan, dtype="float32")
        for end in endpoints:
            label_counts = {}
            eligible, endpoint_labels, endpoint_toa = labeled_outcomes(
                root, end, pixels, persistence=persistence, built_prob_threshold=built_prob_threshold,
                outcome_cutoff=outcome_cutoff, diagnostics=label_counts if persistence or built_prob_threshold is not None else None,
            )
            horizon = end - anchor
            labelled = np.flatnonzero(eligible)
            y = endpoint_labels[eligible]
            chosen = labelled[thin_sample(y, xy[eligible], sample_target, spacing, SEED + anchor * 10 + horizon,
                                          neg_ratio=neg_ratio)]
            if toa_diagnostics:
                any_toa = (anchor_toa | endpoint_toa)[chosen] | np.any(band_flags[chosen] == 1, axis=1)
                toa_rows.append(np.column_stack((any_toa, band_flags[chosen])))
            sampled_positives = int(endpoint_labels[chosen].sum())
            if not len(chosen):
                LOGGER.warning("Cohort %s to %s has no usable samples from both classes.", anchor, end)
            counts.append({"anchor": anchor, "endpoint": end, "horizon": horizon, "forest_pixels": len(x),
                           "observed": len(y), "positives": int(y.sum()), "sampled": len(chosen),
                           "sampled_positives": sampled_positives, "sampled_negatives": len(chosen) - sampled_positives,
                           "positive_fraction": float(y.mean()) if len(y) else None,
                           "sampled_positive_fraction": sampled_positives / len(chosen) if len(chosen) else None, **label_counts})
            # Share the per-anchor float32 matrix. Set the horizon only on selected rows.
            sample_x = x[chosen]
            sample_x[:, horizon_col] = horizon
            arrays.append(Samples(sample_x, endpoint_labels[chosen],
                                  xy[chosen], np.full(len(chosen), horizon, dtype="uint8"),
                                   np.full(len(chosen), anchor, dtype="uint16")))
    if not sum(row["sampled"] for row in counts):
        raise ValueError("No training cohorts contain both observed forest-to-built events and negatives.")
    columns = (np.concatenate([getattr(data, name) for data in arrays]) for name in ("x", "y", "xy", "horizon", "anchor"))
    return Samples(*columns, toa=np.concatenate(toa_rows) if toa_diagnostics else None), counts, dates


@timed("evaluate")
def _evaluate(root, profile, inside, geometry, roads, models, calibration, dates, *,
              block_size, negative_fraction=1., extra_features=False):
    cohorts, summary, details = [], [], {"gain_lift": [], "reliability": [], "toa_fallback": []}
    pooled = {name: [] for name in models}
    pooled_truth, pooled_weights, pooled_xy = [], [], []
    feature_options = {"extra_features": True} if extra_features else {}
    for anchor, end in TEST:
        label = f"{anchor}->{end}"
        x, xy, pixels, toa, dates[str(anchor)] = anchor_predictors(root, anchor, profile, inside, geometry, roads.get(anchor), **feature_options)
        observed, labels, endpoint_toa = labeled_outcomes(root, end, pixels)
        y = labels[observed]
        fallback = (toa | endpoint_toa)[observed]
        record = {"cohort": label, "standing_forest_pixels": len(labels), "observed_endpoint_pixels": len(y), "models": {}}
        selected, weights = evaluation_sample(y, fallback, negative_fraction, SEED + anchor)
        chosen = np.flatnonzero(observed)[selected]
        x = x[chosen]
        pooled_xy.append(xy[chosen])
        x[:, FEATURES.index("horizon_years")] = 3
        y, fallback = y[selected], fallback[selected]
        pooled_truth.append(y)
        if weights is not None:
            pooled_weights.append(weights)
        for name, probabilities in predict_comparisons(models, x).items():
            if name in calibration:
                probabilities = calibration[name].apply(probabilities)
            pooled[name].append(probabilities.astype("float32"))
            metrics = model_metrics(y, probabilities, curves=name in calibration, weights=weights)
            record["models"][name] = metrics
            summary.append(_metrics_row(label, name, metrics, name in calibration))
            for curve in ("gain_lift", "reliability"):
                details[curve].extend({"cohort": label, "model": name, **row} for row in metrics.get(curve, []))
            if name == MAIN:
                for flag, stratum in ((False, "sr_only"), (True, "any_toa_in_predictors_or_endpoint")):
                    mask = fallback == flag
                    metrics = model_metrics(y[mask], probabilities[mask], weights=None if weights is None else weights[mask])
                    details["toa_fallback"].append({"stratum": stratum, **_metrics_row(label, name, metrics, True)})
        cohorts.append(record)
    pooled_scores = {}
    truth = np.concatenate(pooled_truth)
    weights = np.concatenate(pooled_weights) if pooled_weights else None
    pooled_predictions = {name: np.concatenate(scores) for name, scores in pooled.items()}
    for name, scores in pooled_predictions.items():
        metrics = model_metrics(truth, scores, curves=name in calibration, weights=weights)
        pooled_scores[name] = metrics
        summary.append(_metrics_row("pooled_pixel_periods", name, metrics, name in calibration))
        for curve in ("gain_lift", "reliability"):
            details[curve].extend({"cohort": "pooled_pixel_periods", "model": name, **row}
                                  for row in metrics.get(curve, []))
    with measure("test_intervals"):
        uncertainty, draws = pooled_intervals(truth, np.concatenate(pooled_xy), pooled_predictions, block_size, weights)
    for row in summary:
        if row["cohort"] == "pooled_pixel_periods":
            for key, value in uncertainty["models"].get(row["model"], {}).items():
                row[f"{key}_ci95_low"], row[f"{key}_ci95_high"] = value
    return cohorts, pooled_scores, summary, details, uncertainty, draws


def _metrics_row(cohort, model, metrics, calibrated):
    row = {"cohort": cohort, "model": model, "calibrated": calibrated}
    row.update({key: metrics.get(key) for key in ("status", "pixels", "positives", "area_ha", "event_rate",
                                                  "pr_auc", "roc_auc", "brier_score")})
    if "evaluated_samples" in metrics:
        row["evaluated_samples"] = metrics["evaluated_samples"]
    for k, values in metrics.get("top_area", {}).items():
        for name in ("precision", "capture", "lift"):
            row[f"{name}_top_{k}"] = values[name]
    return row


@timed("zone_writing")
def _zones(profile, pixels, probability, percentile, uncertainty, geometry, roads_path, provenance):
    """Summarize actual high/medium forest pixels in 250 m patrol cells."""
    ro, co = pixels
    n_cols = (profile["width"] + 24) // 25
    cell = (ro // 25) * n_cols + co // 25
    tier = np.where(percentile >= 90, 2, np.where(percentile >= 80, 1, 0))
    include = tier > 0
    ids = (cell * 2 + tier).astype("int32")
    frame = pd.DataFrame({"id": ids[include], "mean_rank": percentile[include],
                          "mean_probability": probability[include], "mean_uncertainty": uncertainty[include]})
    # Polygonize the selected forest cells, excluding nodata and lower-tier pixels.
    grid = np.zeros((profile["height"], profile["width"]), dtype="int32")
    grid[ro[include], co[include]] = ids[include]
    records = [{"id": int(key), "geometry": shape(geom)}
               for geom, key in shapes(grid, mask=grid > 0, transform=profile["transform"])]
    if not records:
        return gpd.GeoDataFrame(geometry=[], crs=4326)
    polygons = gpd.GeoDataFrame(records, crs=profile["crs"]).dissolve(by="id")
    grouped = frame.groupby("id")
    polygons = polygons.join(grouped.mean())
    polygons["area_ha"] = grouped.size() * .01
    polygons["tier"] = np.where(polygons.index % 2 == 0, "High Risk", "Medium Risk")
    points = polygons.geometry.representative_point()
    polygons["analysis_boundary_distance_m"] = points.distance(geometry.boundary)
    if roads_path:
        roads_geometry = gpd.read_file(roads_path).to_crs(profile["crs"]).geometry.union_all()
        polygons["nearest_road_distance_m"] = points.distance(roads_geometry) if not roads_geometry.is_empty else None
    else:
        polygons["nearest_road_distance_m"] = None
    gps = points.to_crs(4326)
    polygons["latitude"], polygons["longitude"] = gps.y, gps.x
    polygons["provenance"] = provenance
    polygons["disclaimer"] = DISCLAIMER
    polygons = polygons.sort_values("mean_rank", ascending=False).to_crs(4326).reset_index(drop=True)
    polygons.insert(0, "priority", np.arange(1, len(polygons) + 1))
    return polygons


@timed("raster_writing")
def _write_raster(path, profile, bands, descriptions, provenance, cache_key, base_year=2026, *,
                  observed_end=None, disclaimer=DISCLAIMER):
    profile = dict(profile, count=len(bands), dtype="float32", nodata=NODATA, compress="deflate",
                   tiled=True, blockxsize=128, blockysize=128, predictor=3)
    with atomic_path(path) as temporary, rasterio.open(temporary, "w", **profile) as target:
        for index, (array, label) in enumerate(zip(bands, descriptions, strict=True), 1):
            target.write(array.astype("float32", copy=False), index)
            target.set_band_description(index, label)
        target.update_tags(FORECAST_SCHEMA=SCHEMA, DATA_PROVENANCE=provenance, BASELINE=str(base_year), ENDPOINT=str(base_year + 3),
                           CACHE_KEY=cache_key, DISCLAIMER=disclaimer)
        if observed_end is not None:
            target.update_tags(OBSERVED_ENDPOINT=str(observed_end))


def _three_year_area_rate(counts):
    rows = [row for row in counts if row["horizon"] == 3]
    return sum(row["positives"] for row in rows) / max(1, sum(row["observed"] for row in rows))


def _sample_digest(training):
    digest = hashlib.sha256()
    for array in (training.x, training.y, training.xy, training.horizon):
        digest.update(array.tobytes())
    return digest.hexdigest()


def _validate_options(sample_target, spacing, neg_ratio, built_prob_threshold, eval_negative_fraction,
                      select_trees, select_fraction, fast, n_jobs, ablation_trees=None):
    if neg_ratio < 1 or neg_ratio >= sample_target:
        raise ValueError("--neg-ratio must be positive and smaller than the sample target.")
    if not 2 <= sample_target <= 20_000 or not np.isfinite(spacing) or spacing < 10:
        raise ValueError("Use 2–20,000 samples per cohort and a minimum spacing of at least 10 m.")
    if built_prob_threshold is not None and not 0 < built_prob_threshold <= 1:
        raise ValueError("--built-prob-threshold must be in (0, 1].")
    if not 0 < eval_negative_fraction <= 1:
        raise ValueError("--eval-negative-fraction must be in (0, 1].")
    if ablation_trees is not None and ablation_trees < 1:
        raise ValueError("--ablation-trees must be positive.")
    if select_trees is not None and select_trees < 1:
        raise ValueError("--select-trees must be positive.")
    if not 0 < select_fraction <= 1:
        raise ValueError("--select-fraction must be in (0, 1].")
    if fast and neg_ratio >= min(sample_target, 600):
        raise ValueError("--neg-ratio must be smaller than the fast sample target.")
    if n_jobs != -1 and n_jobs < 1:
        raise ValueError("Use --n-jobs -1 for automatic selection, or a positive number.")


def run_paired_forecast(inputs: Path, output: Path, *, base_year=2026, sample_target=5000, spacing=30.,
                        n_jobs=-1, select_trees=None, fast=False, neg_ratio=1, patrol_roads=None,
                        built_prob_threshold=None, publish_manifest=True):
    """Fit one observed five-year transition, then project a three-year scenario."""
    if base_year not in PAIR_YEARS:
        raise ValueError("A two-snapshot archive supports forecast base years 2021 and 2026.")
    if (output / MANIFEST).exists():
        raise ValueError(f"Forecast output already exists at {output}. Choose a new output folder.")
    _validate_options(sample_target, spacing, neg_ratio, built_prob_threshold, 1., select_trees, 1., fast, n_jobs, None)
    first, last = PAIR_YEARS
    with measure("validation"):
        source, profile, inside, geometry, official, health = validate_inputs(inputs, years=PAIR_YEARS)
    provenance = source["provenance"]
    columns = [FEATURES.index(name) for name in PAIRED_FEATURES]

    with measure("train_samples"):
        x, xy, pixels, _, _ = anchor_predictors(inputs, first, profile, inside, geometry, spatial_only=True)
        observed, labels, _ = labeled_outcomes(inputs, last, pixels, built_prob_threshold=built_prob_threshold)
        y = labels[observed]
        limit = min(sample_target, 600) if fast else sample_target
        chosen = thin_sample(y, xy[observed], limit, spacing, SEED, neg_ratio=neg_ratio)
        if not len(chosen):
            raise ValueError("2021–2026 needs observed examples of both conversion and continued forest eligibility.")
        selected = np.flatnonzero(observed)[chosen]
        sampled = labels[selected]
        population_counts = np.bincount(y, minlength=2)
        sample_counts = np.bincount(sampled, minlength=2)
        weights = (population_counts / sample_counts)[sampled]
        fit_x = x[selected][:, columns]
        del xy, y, selected, chosen
    params = dict(CANDIDATES[0])
    params["n_estimators"] = min(select_trees or 75, 100) if fast else select_trees or params["n_estimators"]
    workers = min(2, joblib.cpu_count()) if n_jobs == -1 else min(n_jobs, joblib.cpu_count())
    with measure("forest_fit"):
        model = forest(params, n_jobs=workers).fit(fit_x, sampled, sample_weight=weights)

    retrospective = base_year == first
    comparison = [first, last] if retrospective else None
    with measure("forecast_inference"):
        if not retrospective:
            del x, observed, labels
            x, _, pixels, _, _ = anchor_predictors(inputs, base_year, profile, inside, geometry, spatial_only=True)
        else:
            # Display actual five-year Dynamic World labels, independently of an optional training threshold.
            observed, labels, _ = labeled_outcomes(inputs, last, pixels)
        if not len(x):
            raise ValueError(f"The {base_year} composite contains no eligible standing forest.")
        five_year_probability, spread = predict(model, x, columns=columns, variance=True, moment_jobs=workers)
        del x
        probability = 1 - (1 - np.clip(five_year_probability, 0, 1)) ** (3 / (last - first))
        percentile = (rankdata(probability, method="average") - .5) / len(probability) * 100

    if patrol_roads is None and (inputs / "osm_roads.geojson").is_file():
        patrol_roads = inputs / "osm_roads.geojson"
    input_files = [inputs / "download_manifest.json", inputs / "aoi_boundaries.geojson",
                   *(annual_path(inputs, year) for year in PAIR_YEARS)]
    if patrol_roads:
        input_files.append(patrol_roads)
    execution = {"forecast_model": PAIRED, "fast": fast, "n_jobs": workers, "retrospective": retrospective,
                 "training_label_rule": {"threshold": built_prob_threshold},
                 "probability_method": "constant_annual_hazard", "temporal_validation": "unavailable"}
    config = {"schema": SCHEMA, "provenance": provenance, "train": [PAIR_YEARS], "test": [],
              "inference": [base_year, base_year + 3], "observed_comparison": comparison, "seed": SEED,
              "feature_names": PAIRED_FEATURES, "selected_parameters": params, "sample_target_per_cohort": limit,
              "min_spacing_m": spacing, "official_esz_mask_applied": official, "execution": execution,
              "input_hashes": {str(path.resolve()): _sha256(path) for path in input_files},
              "versions": {"scikit_learn": sklearn.__version__, "numpy": np.__version__}}
    config["cache_key"] = key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    model_dir = output / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    note = PAIRED_NOTE
    if retrospective:
        note += " The 2021–2024 reconstruction was fitted with 2026 observations. It has no independent 2024 validation."
    report = {**config, "cohorts": [], "pooled": {}, "feature_periods": {
                  str(year): {name: entry for name, entry in feature_dates(year).items() if name in PAIRED_FEATURES}
                  for year in {first, base_year}},
              "training_cohorts": [{"anchor": first, "endpoint": last, "horizon": last - first,
                                    "observed": int(population_counts.sum()), "positives": int(population_counts[1]),
                                    "sampled": int(sample_counts.sum()), "sampled_positives": int(sample_counts[1])}],
              "driver_importance": dict(zip(PAIRED_FEATURES, map(float, model.feature_importances_), strict=True))}
    write_json(model_dir / "forecast_evaluation.json", report)
    write_json(model_dir / "forecast_model_metadata.json", config)
    with atomic_path(model_dir / "forecast_rf.joblib") as temporary:
        joblib.dump({"estimator": model, "metadata": config}, temporary, compress=3)

    def raster(values):
        grid = np.full((profile["height"], profile["width"]), NODATA, dtype="float32")
        grid[pixels] = values
        return grid

    _write_raster(output / f"forecast_3yr_{base_year}_{base_year + 3}.tif", profile,
                  (raster(probability), raster(percentile)),
                  ("scenario_conversion_probability", "forecast_risk_percentile"), provenance, key, base_year,
                  disclaimer=note)
    _write_raster(output / "forecast_3yr_uncertainty.tif", profile, (raster(spread),),
                  ("five_year_tree_probability_variance",), provenance, key, base_year, disclaimer=note)
    if comparison:
        _write_raster(output / "forecast_observed_change.tif", profile,
                      (raster(np.where(observed, labels, NODATA)),), ("observed_2021_to_2026_forest_to_built",),
                      provenance, key, base_year, observed_end=last, disclaimer=note)
    zones = _zones(profile, pixels, probability, percentile, spread, geometry, patrol_roads, provenance)
    if not zones.empty:
        zones["disclaimer"] = note
    with atomic_path(output / "forecast_patrol_zones.geojson") as temporary:
        zones.to_file(temporary, driver="GeoJSON", index=False)
    stats = {"execution": execution, "standing_forest_ha": len(probability) * .01,
             "high_risk_ha": float((percentile >= 90).sum() * .01),
             "high_priority_zones": int((zones["tier"] == "High Risk").sum()) if not zones.empty else 0,
             "average_tree_agreement": float(np.mean(1 - 2 * np.sqrt(spread)))}
    _save_export_boundary(inputs, output)
    manifest = {**config, "input_sources": source, "annual_health": health, "stats": stats, "disclaimer": note,
                "artifacts": {path.relative_to(output).as_posix(): _sha256(path)
                              for path in sorted(output.rglob("*")) if path.is_file()
                              and (path.parent == model_dir or path.name.startswith("forecast_")
                                   and path.suffix in {".tif", ".geojson"} or path == output / BOUNDARY_FILE)}}
    if publish_manifest:
        write_json(output / MANIFEST, manifest)
    return report, manifest


def run_forecast(inputs: Path, output: Path, *, sample_target=5000, spacing=30., road_history=None,
                 patrol_roads=None, n_jobs=-1, select_trees=None, select_fraction=1., fast=False,
                 skip_benchmarks=False, skip_block_sensitivity=False, eval_negative_fraction=1.,
                 persistence=False, built_prob_threshold=None, extra_features=False, neg_ratio=1, ensemble=False,
                 refit_final=False, halving=False, ablation_trees=None, skip_ablations=False,
                 temporal_study=False, cross_cohort_spacing=False, wide_search=False, tuned_hgb=False,
                 calibration_study=False, feature_study=False, toa_study=False, label_study=False, base_year=2026, _publish_manifest=True):
    """Read local forecast inputs and write a completion manifest last."""
    if base_year not in range(2021, 2027):
        raise ValueError("Choose a forecast base from 2021 through 2026. Training uses outcomes through April 2021.")
    if refit_final and base_year != 2026:
        raise ValueError("The refit through 2026 requires a 2026 forecast base.")
    _validate_options(sample_target, spacing, neg_ratio, built_prob_threshold, eval_negative_fraction,
                      select_trees, select_fraction, fast, n_jobs, ablation_trees)
    if fast:
        sample_target = min(sample_target, 600)
        select_trees = min(select_trees, 100) if select_trees else 75
    cores = joblib.cpu_count()
    # Small fits spend more time dispatching work than growing trees at higher worker counts.
    automatic = min(2 if sample_target <= 1000 else 4, max(1, cores - 1))
    workers = automatic if n_jobs == -1 else min(n_jobs, cores)
    cv_workers = min(6, max(1, cores - 1)) if n_jobs == -1 else workers
    skip_benchmarks = skip_benchmarks or fast
    skip_block_sensitivity = skip_block_sensitivity or fast
    execution = {"n_jobs": workers, "requested_n_jobs": n_jobs, "cv_workers": cv_workers, "halving": halving or wide_search, "wide_search": wide_search, "tuned_hgb": tuned_hgb, "calibration_study": calibration_study, "feature_study": feature_study, "toa_study": toa_study, "label_study": label_study, "temporal_cv": temporal_study, "cross_cohort_spacing": cross_cohort_spacing,
                 "training_label_rule": {"endpoint": "built_probability" if built_prob_threshold is not None else "argmax",
                                         "threshold": built_prob_threshold, "require_persistence": persistence},
                 "test_label_rule": "argmax_endpoint", "fast": fast, "select_trees": select_trees, "select_fraction": select_fraction,
                 "forecast_model": "refit_through_2026" if refit_final else MAIN,
                 "evaluation_model": MAIN, "ensemble": ensemble, "neg_ratio": neg_ratio, "extra_features": extra_features, "persistent_labels": persistence, "built_prob_threshold": built_prob_threshold,
                 "eval_negative_fraction": eval_negative_fraction, "benchmarks": "skipped" if skip_benchmarks else "completed",
                 "block_sensitivity": "skipped" if skip_block_sensitivity else "completed",
                 "ablations": "skipped" if skip_benchmarks or skip_ablations else "completed",
                 "ablation_trees": ablation_trees}
    LOGGER.info("Random Forest workers: %s", workers)
    if (output / MANIFEST).exists():
        raise ValueError(f"Forecast output already exists at {output}. Choose a new output folder.")
    output.mkdir(parents=True, exist_ok=True)
    model_dir = output / "model"
    model_dir.mkdir(exist_ok=True)
    assert_forecast_cohorts(TRAIN, TEST, 2021)
    with measure("validation"):
        source, profile, inside, geometry, official, health = validate_inputs(inputs)
        provenance = source["provenance"]
        roads = read_roads(road_history, require_refit=refit_final, base_year=base_year)
        if patrol_roads is None and roads:
            patrol_roads = roads[base_year][1]
        if patrol_roads is None and (inputs / "osm_roads.geojson").is_file():
            patrol_roads = inputs / "osm_roads.geojson"
        names = (*FEATURES, *(("d_road",) if roads else ()), *(EXTRA_FEATURES if extra_features else ()))
    def train_samples(**options):
        return _train_samples(inputs, profile, inside, geometry, roads, sample_target, spacing,
                              neg_ratio=neg_ratio, **options)

    training, counts, dates = train_samples(persistence=persistence, built_prob_threshold=built_prob_threshold,
                                           extra_features=extra_features, toa_diagnostics=toa_study)
    duplicate_report = {"before": duplicate_counts(training)}
    unfiltered_training = training
    if cross_cohort_spacing:
        training, counts = drop_cohort_duplicates(training, counts, neg_ratio)
    duplicate_report["after"] = duplicate_counts(training)
    three = training.subset(training.horizon == 3)
    area_rate = _three_year_area_rate(counts)
    preferred, variogram = residual_block_size(training)
    block_size, fold_counts = shared_block_size(training, three, preferred)
    LOGGER.info("Spatial CV block: %d m (preferred %d; usable MAIN/THREE folds %s)",
                block_size, preferred, fold_counts[block_size])
    variogram.update(preferred_block_m=preferred, joint_fold_counts=fold_counts)
    with threadpool_limits(limits=min(workers, 2)):
        selection_started = perf_counter()
        with measure("select_forest"):
            selection = {"n_jobs": workers, "select_trees": select_trees,
                         "select_fraction": select_fraction, "with_oof": True, "fold_jobs": cv_workers, "halving": halving or wide_search}
            if wide_search:
                selection["candidates"] = WIDE_CANDIDATES
            params, cv, main_oof = select_forest(training, block_size, **selection)
            three_params, three_cv, three_oof = select_forest(three, block_size, **selection)
            if fast:
                params = {**params, "n_estimators": min(params["n_estimators"], 100)}
                three_params = {**three_params, "n_estimators": min(three_params["n_estimators"], 100)}
                main_oof = three_oof = None
        selection_seconds = perf_counter() - selection_started
        if calibration_study and main_oof is None:
            with measure("calibration_oof"):
                keep, scores, _ = crossfit(forest(params, n_jobs=workers), training,
                                           buffered_folds(training, block_size), fold_jobs=cv_workers)
                main_oof = keep, scores
        with measure("calibrate"):
            calibrators = {MAIN: calibrate(training, block_size, params, area_rate, n_jobs=workers, oof=main_oof),
                           THREE: calibrate(three, block_size, three_params, area_rate, n_jobs=workers, oof=three_oof)}
        with measure("fit_primary"):
            models = {MAIN: (forest(params, n_jobs=workers).fit(training.x, training.y), None),
                      THREE: (forest(three_params, n_jobs=workers).fit(three.x, three.y), None)}
        experiments = {}
        if calibration_study:
            with measure("calibration_study"):
                experiments["calibration"] = calibration_cv(training, main_oof, block_size, area_rate)
        if feature_study:
            with measure("feature_study"):
                feature_data = training
                feature_names = names
                if not extra_features:
                    feature_data, feature_counts, _ = train_samples(
                        persistence=persistence, built_prob_threshold=built_prob_threshold, extra_features=True)
                    if cross_cohort_spacing:
                        feature_data, _ = drop_cohort_duplicates(feature_data, feature_counts, neg_ratio)
                    feature_names = (*names, *EXTRA_FEATURES)
                groups = {"built_neighborhood": EXTRA_FEATURES[:3], "loss_neighborhood": EXTRA_FEATURES[3:6],
                          "ndvi_trend": EXTRA_FEATURES[6:8], "anchor_toa": EXTRA_FEATURES[8:]}
                experiments["features"] = compare_features(
                    feature_data, feature_names, groups, params, block_size, cv_workers)
        if toa_study:
            with measure("toa_study"):
                experiments["toa"] = compare_toa(training, params, block_size, cv_workers)
        if label_study:
            with measure("label_study"):
                probability_available = True
                for year in sorted({end for _, end in TRAIN}):
                    with rasterio.open(annual_path(inputs, year)) as annual:
                        probability_available &= BUILT_PROB_BAND in annual.descriptions

                def variant_rows(**options):
                    data, counts, _ = train_samples(extra_features=extra_features, **options)
                    if cross_cohort_spacing:
                        return drop_cohort_duplicates(data, counts, neg_ratio)
                    return data, counts

                experiments["labels"] = compare_labels(
                    variant_rows, params, block_size, cv_workers, probability_available=probability_available)
        if wide_search:
            experiments["wide_search"] = {"seconds": selection_seconds}
        hgb_parameters = None
        if tuned_hgb:
            with measure("tuned_hgb"):
                experiments["tuned_hgb"] = tune_hgb(training, block_size)
                hgb_parameters = experiments["tuned_hgb"]["params"]
                execution["hgb_params"] = hgb_parameters
        with measure("fit_benchmarks"):
            if not skip_benchmarks:
                models.update(fit_benchmarks(training, names, params, n_jobs=workers, ablation_trees=ablation_trees,
                                             skip_ablations=skip_ablations, hgb_params=hgb_parameters))
        spatial_cv = {MAIN: cv, THREE: three_cv}
        if cross_cohort_spacing:
            with measure("cross_cohort_spacing"):
                started = perf_counter()
                folds = buffered_folds(unfiltered_training, block_size)
                if folds:
                    _, _, original = crossfit(forest(params, n_jobs=workers), unfiltered_training, folds)
                    _, _, deduplicated = crossfit(forest(params, n_jobs=workers), training, buffered_folds(training, block_size))
                    experiments["cross_cohort_spacing"] = {"before": objective_summary(original),
                                                            "after": objective_summary(deduplicated),
                                                            "seconds": perf_counter() - started}
        if temporal_study:
            with measure("temporal_cv"):
                experiments["temporal_cv"] = {MAIN: temporal_cv(training, block_size, cv_workers, fast),
                                               THREE: temporal_cv(three, block_size, cv_workers, fast)}
        if ensemble:
            with measure("ensemble"):
                rf, _ = models[MAIN]
                hgb = models["hist_gradient_boosting"][0] if "hist_gradient_boosting" in models else hgb_classifier(hgb_parameters).fit(training.x, training.y)
                blend = AveragedClassifier.from_fitted(rf, hgb)
                keep, p, fold_scores = crossfit(blend, training, buffered_folds(training, block_size))
                calibrators[ENSEMBLE] = calibrate(training, block_size, params, area_rate, oof=(keep, p))
                spatial_cv[ENSEMBLE] = [{**objective_summary(fold_scores),
                                         "pooled_oof": model_metrics(training.y[keep], p)}]
                models[ENSEMBLE] = (blend, None)
        with measure("block_sensitivity"):
            sensitivity = ([{"block_m": size, "status": "skipped"} for size in (1000, 2000, 5000)]
                           if skip_block_sensitivity else block_sensitivity(training, params, n_jobs=workers,
                                                                          selection_block=block_size, selection_oof=main_oof))
        cohorts, pooled, summary, details, uncertainty, test_draws = _evaluate(
            inputs, profile, inside, geometry, roads, models, calibrators, dates,
            negative_fraction=eval_negative_fraction, extra_features=extra_features, block_size=block_size)

    input_files = [inputs / "forecast_inputs.json", inputs / "aoi_boundaries.geojson",
                   *(annual_path(inputs, y) for y in YEARS)]
    if road_history:
        input_files.extend([road_history, *(file for _, file in roads.values())])
    if patrol_roads:
        input_files.append(patrol_roads)
    input_hashes = {str(file.resolve()): _sha256(file) for file in set(input_files)}
    training_digest = _sample_digest(training)
    versions = {"scikit_learn": sklearn.__version__, "numpy": np.__version__}
    config = {"schema": SCHEMA, "provenance": provenance, "train": TRAIN, "test": TEST, "inference": [base_year, base_year + 3],
              "seed": SEED, "sample_target_per_cohort": sample_target, "min_spacing_m": spacing, "feature_names": names,
              "selected_parameters": params, "three_year_only_parameters": three_params,
              "block_size_m": block_size, "buffer_gap_m": block_size / 2,
              "training_data_sha256": training_digest, "versions": versions,
              "input_hashes": input_hashes, "official_esz_mask_applied": official,
              "patrol_road_source": str(patrol_roads) if patrol_roads else None,
              "dated_osm_as_of": {str(y): day for y, (day, _) in roads.items()}}
    key_inputs = dict(config)
    if refit_final:
        key_inputs["forecast_refit_cohorts"] = REFIT
    cache_key = hashlib.sha256(json.dumps(key_inputs, sort_keys=True).encode()).hexdigest()
    config["cache_key"] = cache_key
    primary = models[MAIN][0]
    dates[str(base_year)] = feature_dates(base_year, roads[base_year][0] if roads else None, extra_features=extra_features)
    report = {**config, "execution": dict(execution), "calibration": {key: asdict(value) for key, value in calibrators.items()},
              "target": "Dynamic World standing trees at anchor to observed built class at endpoint",
              "metrics_scope": ("Full observed endpoint area per cohort." if eval_negative_fraction == 1 else
                                "Area metrics estimated using stratified inverse-probability weights.")
                               + " Pooled values count pixel-periods, including repeated places.",
              "training_cohorts": counts, "training_duplicates": duplicate_report, "feature_periods": dates, "variogram": variogram,
              "spatial_cv": spatial_cv, "cohorts": cohorts,
              "pooled": pooled, "test_uncertainty": uncertainty, "block_size_sensitivity": sensitivity, **details,
              "comparisons_unavailable": [] if roads else ["d_road_only", "without_d_road"],
              "driver_importance": {name: float(value) for name, value in zip(names, primary.feature_importances_, strict=True)}}
    if experiments:
        report["training_experiments"] = experiments
    write_json(model_dir / "forecast_evaluation.json", report)
    for filename, rows in (("forecast_evaluation", summary), ("forecast_training_cohorts", counts), *details.items()):
        _write_csv(model_dir / (filename + ".csv"), [{"provenance": provenance, **row} for row in rows])
    sensitivity_rows = []
    for row in sensitivity:
        values = _metrics_row("training_spatial_oof", MAIN, row.get("metrics", {"status": row["status"]}), False)
        intervals = row.get("cluster_bootstrap_ci95") or {}
        sensitivity_rows.append({"provenance": provenance, "block_m": row["block_m"], **values,
                                 **{f"{metric}_ci95": str(value) for metric, value in intervals.items()}})
    _write_csv(model_dir / "block_size_sensitivity.csv", sensitivity_rows)
    def difference(a, b):
        return a - b if a is not None and b is not None else None

    comparison = []
    for cohort, results in [(row["cohort"], row["models"]) for row in cohorts] + [("pooled_pixel_periods", pooled)]:
        multi, baseline = results[MAIN], results[THREE]
        comparison.append({"provenance": provenance, "cohort": cohort, "option_1_plus_3": multi,
                           "option_1": baseline, "pr_auc_delta": difference(multi.get("pr_auc"), baseline.get("pr_auc")),
                           "top_10_capture_delta": difference(multi.get("top_area", {}).get("10", {}).get("capture"),
                                                              baseline.get("top_area", {}).get("10", {}).get("capture"))})
    paired = paired_intervals(test_draws, MAIN, THREE)
    comparison[-1]["paired_spatial_bootstrap"] = paired
    write_json(model_dir / "horizon_comparison.json", comparison)
    paired_columns = {}
    for metric in ("pr_auc", "capture_top_10"):
        if metric in paired:
            paired_columns[f"{metric}_delta_ci95_low"], paired_columns[f"{metric}_delta_ci95_high"] = paired[metric]["ci95"]
            paired_columns[f"{metric}_delta_excludes_zero"] = paired[metric]["excludes_zero"]
    _write_csv(model_dir / "horizon_comparison.csv", [
        {"provenance": row["provenance"], **_metrics_row(row["cohort"], name, row[option], True),
         "pr_auc_delta_option_1_plus_3": row["pr_auc_delta"], "top_10_capture_delta_option_1_plus_3": row["top_10_capture_delta"],
         **(paired_columns if "paired_spatial_bootstrap" in row else {})}
        for row in comparison for name, option in ((MAIN, "option_1_plus_3"), (THREE, "option_1"))])

    # All reported TEST scores were written above, before a possible production refit.
    # The frozen refit uses later outcomes and therefore has no held-out TEST metrics.
    forecast_calibration = calibrators[MAIN]
    estimator_metadata = {**config, "execution": execution}
    with threadpool_limits(limits=min(workers, 2)):
        if refit_final:
            with measure("refit_final"):
                refit_data, refit_counts, _ = _train_samples(
                    inputs, profile, inside, geometry, roads, sample_target, spacing,
                    persistence=persistence, built_prob_threshold=built_prob_threshold,
                    extra_features=extra_features, neg_ratio=neg_ratio, cohorts=REFIT, outcome_cutoff=2026,
                )
                if cross_cohort_spacing:
                    refit_data, refit_counts = drop_cohort_duplicates(refit_data, refit_counts, neg_ratio)
                forecast_calibration = calibrate(refit_data, block_size, params, _three_year_area_rate(refit_counts),
                                                 n_jobs=workers)
                primary = forest(params, n_jobs=workers).fit(refit_data.x, refit_data.y)
                refit_metadata = {"cohorts": REFIT, "outcome_cutoff": 2026, "held_out_metrics": None,
                                  "training_data_sha256": _sample_digest(refit_data),
                                  "training_samples": len(refit_data.y)}
                execution["refit"] = refit_metadata
                estimator_metadata["refit"] = refit_metadata
        with measure("forecast_inference"):
            x, _, pixels, _, _ = anchor_predictors(inputs, base_year, profile, inside, geometry, roads.get(base_year),
                                                   extra_features=extra_features)
            if not len(x):
                raise ValueError(f"The {base_year} composite contains no eligible standing forest.")
            x[:, FEATURES.index("horizon_years")] = 3
            raw, spread = predict(primary, x, variance=True, moment_jobs=workers)
            probability = forecast_calibration.apply(raw)
            percentile = (rankdata(probability, method="average") - .5) / len(probability) * 100
    with atomic_path(model_dir / "forecast_rf.joblib") as temporary:
        joblib.dump({"estimator": primary, "calibration": asdict(forecast_calibration), "metadata": estimator_metadata},
                    temporary, compress=3)
    write_json(model_dir / "forecast_model_metadata.json", estimator_metadata)

    grid_shape = (profile["height"], profile["width"])
    def raster(values):
        grid = np.full(grid_shape, NODATA, dtype="float32")
        grid[pixels] = values
        return grid

    _write_raster(output / f"forecast_3yr_{base_year}_{base_year + 3}.tif", profile, (raster(probability), raster(percentile)),
                  ("calibrated_conversion_probability", "forecast_risk_percentile"), provenance, cache_key, base_year)
    _write_raster(output / "forecast_3yr_uncertainty.tif", profile, (raster(spread),),
                  ("tree_probability_variance",), provenance, cache_key, base_year)
    if base_year + 3 in YEARS:
        observed, labels, _ = labeled_outcomes(inputs, base_year + 3, pixels)
        _write_raster(output / "forecast_observed_change.tif", profile,
                      (raster(np.where(observed, labels, NODATA)),), ("observed_forest_to_built",),
                      provenance, cache_key, base_year)
    zones = _zones(profile, pixels, probability, percentile, spread, geometry, patrol_roads, provenance)
    with measure("zone_serialization"), atomic_path(output / "forecast_patrol_zones.geojson") as temporary:
        zones.to_file(temporary, driver="GeoJSON", index=False)
    stats = {"execution": execution, "standing_forest_ha": len(probability) * .01, "high_risk_ha": float((percentile >= 90).sum() * .01),
             "high_priority_zones": int((zones["tier"] == "High Risk").sum()) if not zones.empty else 0,
             "average_tree_agreement": float(np.mean(1 - 2 * np.sqrt(spread)))}
    _save_export_boundary(inputs, output)
    manifest = {**config, "input_sources": source, "annual_health": health, "stats": stats, "disclaimer": DISCLAIMER,
                "artifacts": {str(path.relative_to(output)): _sha256(path)
                              for path in sorted(output.rglob("*")) if path.is_file()
                              and (path.parent == model_dir or path.name.startswith("forecast_") and path.suffix in {".tif", ".geojson"}
                                   or path == output / BOUNDARY_FILE)}}
    if _publish_manifest:
        write_json(output / MANIFEST, manifest)
    return report, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("live", "precomputed", "synthetic", "local"), required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/bannerghatta_local"))
    parser.add_argument("--screen", action="store_true", help="Compare local seasons, defaulting to 2021 and 2026.")
    parser.add_argument("--screen-start-date", help="Start year or ISO date for annual local screening.")
    parser.add_argument("--screen-end-date", help="End year or ISO date for annual local screening.")
    parser.add_argument("--forecast-base-year", type=int, default=2026, choices=range(2021, 2027))
    parser.add_argument("--inputs", type=Path, help="Forecast input bundle, required in precomputed mode.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--spacing-m", type=float, default=30)
    parser.add_argument("--official-esz", type=Path, help="Official ESZ GeoJSON for a live download.")
    parser.add_argument("--road-history", type=Path, help="Opt in to dated OSM predictors via a snapshot manifest.")
    parser.add_argument("--patrol-roads", type=Path, help="Road layer for patrol distances only.")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Random Forest workers (-1 chooses a capped automatic value).")
    parser.add_argument("--select-trees", type=int, help="Cap trees per CV candidate (default: full candidate counts).")
    parser.add_argument("--select-fraction", type=float, default=1., help="Fraction of each training fold used in candidate selection.")
    parser.add_argument("--fast", action="store_true", help="Development preset with fewer samples and trees, and optional stages skipped.")
    parser.add_argument("--skip-benchmarks", action="store_true", help="Fit only the primary forecast models.")
    parser.add_argument("--skip-block-sensitivity", action="store_true", help="Skip the 1/2/5 km sensitivity fits.")
    parser.add_argument("--eval-negative-fraction", type=float, default=1.,
                        help="Fraction of held-out negatives scored per reflectance stratum; metrics are weighted.")
    parser.add_argument("--persistent-labels", action="store_true", help="Require positive training outcomes to persist into the next eligible year when available.")
    parser.add_argument("--built-prob-threshold", type=float, help="Use the annual built_probability band to define training labels.")
    parser.add_argument("--extra-features", action="store_true", help="Add spatial neighborhoods, recent NDVI trends and the anchor reflectance source.")
    parser.add_argument("--neg-ratio", type=int, default=1, help="Negatives per positive after spatial thinning (default 1).")
    parser.add_argument("--ensemble", action="store_true", help="Evaluate a calibrated RF+HGB probability average.")
    parser.add_argument("--refit-final", action="store_true", help="Refit the forecast estimator with outcomes through 2026 after writing the clean TEST reports.")
    parser.add_argument("--halving", action="store_true", help="Screen RF candidates at quarter rows/trees, then compare the best two.")
    parser.add_argument("--ablation-trees", type=int, help="Override the number of trees in each feature-removal forest.")
    parser.add_argument("--skip-ablations", action="store_true", help="Skip the feature-removal forests.")
    parser.add_argument("--temporal-cv", action="store_true", help="Report TRAIN-only forward-chaining validation with a one-year embargo.")
    parser.add_argument("--cross-cohort-spacing", action="store_true",
                        help="Keep each exact coordinate once across cohorts while preserving each retained class ratio.")
    parser.add_argument("--wide-search", action="store_true", help="Screen 12 RF configurations using successive halving.")
    parser.add_argument("--tuned-hgb", action="store_true", help="Tune HGB and stopping iteration on buffered TRAIN folds.")
    parser.add_argument("--calibration-study", action="store_true", help="Compare calibration methods on TRAIN OOF scores without changing forecast calibration.")
    parser.add_argument("--feature-study", action="store_true", help="Compare optional feature groups on TRAIN folds.")
    parser.add_argument("--toa-study", action="store_true", help="Compare early reflectance source treatments on TRAIN only.")
    parser.add_argument("--label-study", action="store_true", help="Compare persistence and built-probability TRAIN labels.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new or empty --output directory.")
    if args.mode == "precomputed" and args.inputs is None:
        parser.error("--mode precomputed requires --inputs.")
    if args.mode != "precomputed" and args.inputs:
        parser.error("--inputs is only valid in precomputed mode.")
    if args.mode != "live" and args.official_esz:
        parser.error("--official-esz is valid only in live mode. Precomputed runs use their bundle boundary.")
    try:
        _validate_options(args.samples, args.spacing_m, args.neg_ratio, args.built_prob_threshold,
                          args.eval_negative_fraction, args.select_trees, args.select_fraction, args.fast, args.n_jobs,
                          args.ablation_trees)
    except ValueError as exc:
        parser.error(str(exc))
    inputs = args.data_dir if args.mode == "local" else args.inputs or args.output / "inputs"
    if args.screen or args.screen_start_date or args.screen_end_date:
        if args.mode != "local":
            parser.error("Historical screening requires --mode local.")
        from local_screening import screen_period
        try:
            result = screen_period(inputs, args.output, args.screen_start_date or PAIR_YEARS[0],
                                   args.screen_end_date or PAIR_YEARS[1])
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(f"{result['start_year']} to {result['end_year']}: {result['conversion_ha']:.2f} ha forest to built. Results: {args.output}")
        return 0
    paired = False
    if args.mode == "local":
        try:
            local_years = local_forecast_years(inputs)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        if not local_years:
            parser.error("Download 2021 and 2026 for the two-snapshot scenario, or all 2016–2026 for temporal evaluation.")
        paired = local_years == PAIR_YEARS
        if paired and (args.road_history or args.refit_final or args.ensemble or args.temporal_cv or args.extra_features
                       or args.halving or args.wide_search or args.tuned_hgb or args.calibration_study
                       or args.feature_study or args.toa_study or args.label_study or args.persistent_labels
                       or args.cross_cohort_spacing or args.eval_negative_fraction != 1 or args.select_fraction != 1):
            parser.error("Research options require the full annual archive. The paired mode fits one Random Forest.")
    roads = args.road_history
    recorder = StageRecorder()
    slack_notify.started(args.output, SLACK_FORECAST, mode=args.mode,
                         period=(args.forecast_base_year, args.forecast_base_year + 3), scale=10)
    token = _active.set(recorder)
    try:
        with measure("other"):
            with measure("data_acquisition"):
                if args.mode == "live":
                    acquire_live_inputs(inputs, PipelineSettings(gee_project_id=os.environ.get("GEE_PROJECT_ID", ""),
                                                                 official_esz_path=args.official_esz),
                                        include_built_probability=args.built_prob_threshold is not None or args.label_study, include_band_toa=args.toa_study)
                elif args.mode == "synthetic":
                    generate_demo(inputs, include_built_probability=args.built_prob_threshold is not None or args.label_study, include_band_toa=args.toa_study)
                    roads = roads or inputs / "demo_road_history.json"
            if paired:
                report, manifest = run_paired_forecast(
                    inputs, args.output, base_year=args.forecast_base_year, sample_target=args.samples,
                    spacing=args.spacing_m, n_jobs=args.n_jobs, select_trees=args.select_trees, fast=args.fast,
                    neg_ratio=args.neg_ratio, patrol_roads=args.patrol_roads,
                    built_prob_threshold=args.built_prob_threshold, publish_manifest=False,
                )
            else:
                report, manifest = run_forecast(inputs, args.output, sample_target=args.samples, spacing=args.spacing_m,
                                                road_history=roads, patrol_roads=args.patrol_roads, n_jobs=args.n_jobs,
                                                select_trees=args.select_trees, select_fraction=args.select_fraction,
                                                fast=args.fast, skip_benchmarks=args.skip_benchmarks,
                                                skip_block_sensitivity=args.skip_block_sensitivity,
                                                eval_negative_fraction=args.eval_negative_fraction,
                                                persistence=args.persistent_labels, built_prob_threshold=args.built_prob_threshold,
                                                extra_features=args.extra_features, neg_ratio=args.neg_ratio, ensemble=args.ensemble, refit_final=args.refit_final, halving=args.halving,
                                                ablation_trees=args.ablation_trees, skip_ablations=args.skip_ablations,
                                                temporal_study=args.temporal_cv, cross_cohort_spacing=args.cross_cohort_spacing, wide_search=args.wide_search,
                                                tuned_hgb=args.tuned_hgb, calibration_study=args.calibration_study,
                                                feature_study=args.feature_study, toa_study=args.toa_study,
                                                label_study=args.label_study, base_year=args.forecast_base_year, _publish_manifest=False)
        recorder.write(args.output)
        with measure("publish"):
            write_json(args.output / MANIFEST, manifest)
    except (Exception, KeyboardInterrupt) as exc:
        slack_notify.failed(args.output, SLACK_FORECAST, recorder.failure_stage(exc),
                            event="cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                            period=(args.forecast_base_year, args.forecast_base_year + 3), synthetic=args.mode == "synthetic")
        if isinstance(exc, (EarthEngineSetupError, OSError, ValueError)):
            parser.error(str(exc))
        raise
    finally:
        _active.reset(token)
    print(f"[{manifest['provenance']}] {args.forecast_base_year}–{args.forecast_base_year + 3} forecast: {args.output.resolve()}")
    if paired:
        print(manifest["disclaimer"])
    for row in report["cohorts"]:
        print(f"[{manifest['provenance']}] {row['cohort']} {json.dumps(_metrics_row(row['cohort'], MAIN, row['models'][MAIN], True))}")
    print(f"Forecast manifest: {(args.output / MANIFEST).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
