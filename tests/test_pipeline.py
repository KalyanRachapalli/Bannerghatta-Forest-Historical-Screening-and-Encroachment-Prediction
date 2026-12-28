"""Offline tests for screening math and the complete synthetic pipeline."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from app import (
    _cause_display_rows,
    _change_summary_csv,
    _low_coverage_overlay,
    _parameter_hash,
    _quality_summary,
    _review_report_matches,
    _run_or_load,
    _usable_coverage_percent,
)
from config import RASTER_NODATA, PipelineSettings
from esz_boundary import validate_esz_geojson
from feature_policy import assert_features_precede_labels, assert_features_precede_t0
from gee_pipeline import (
    EarthEngineSetupError,
    assert_stack_healthy,
    initialise_earth_engine,
    reflectance_tile_is_healthy,
    scl_valid_mask_values,
    seasonal_offset_days,
    select_adaptive_window,
)
from ml_model import run_susceptibility_model
from run_metadata import tag_run_artifact, update_validation_status, write_run_metadata
from screening import (
    calculate_indices,
    clean_binary_mask,
    dynamic_min_patch_pixels,
    export_persistence_diagnostics,
    export_screening_vectors,
    normalized_difference,
    polygons_from_mask,
    run_screening,
    save_screening_artifacts,
)
from synthetic_data import generate_synthetic_bundle, load_precomputed_bundle
from temporal_model import TEMPORAL_FEATURES, temporal_feature_periods, temporal_split
from validation_report import summarize_validation
from validation_sampling import create_validation_sample


def test_normalized_difference_zero_division_and_validity() -> None:
    """Index math handles zero denominators and emits NaN for nodata."""
    values = normalized_difference(np.array([[3, 0, 1]], dtype="float32"), np.array([[1, 0, 1]], dtype="float32"))
    assert np.isclose(values[0, 0], 0.5)
    assert np.isnan(values[0, 1])
    assert np.isclose(values[0, 2], 0.0)


def test_cause_display_uses_saved_polygon_attributes() -> None:
    loss = gpd.GeoDataFrame({"area_ha": [2.5], "probable_cause": ["fire candidate"],
                             "cause_confidence": ["rule-based: low"], "cause_evidence": [["dNBR", "FIRMS unavailable"]]},
                            geometry=[None])
    built = gpd.GeoDataFrame({"area_ha": [1.0], "probable_cause": ["quarry candidate"],
                              "cause_confidence": ["rule-based: medium"], "cause_evidence": ["NDBI; patch area"]},
                             geometry=[None])
    rows = _cause_display_rows(loss, built)
    assert rows[0]["Probable cause"] == "fire candidate"
    assert rows[0]["Cause confidence"] == "rule-based: low"
    assert rows[0]["Evidence"] == "dNBR; FIRMS unavailable"
    assert rows[1]["Probable cause"] == "quarry candidate"
    masked = normalized_difference(np.array([[3.0]]), np.array([[1.0]]), np.array([[False]]))
    assert np.isnan(masked[0, 0])


def test_calculate_indices_math_and_nodata() -> None:
    """All four indices and differences are correct and nodata propagates as NaN."""
    stack = np.array([
        [[0.2, RASTER_NODATA]], [[0.6, 0.5]], [[0.4, 0.4]],
        [[0.1, RASTER_NODATA]], [[0.5, 0.5]], [[0.3, 0.4]],
    ], dtype="float32")
    ndvi_past, ndvi_now, ndbi_past, ndbi_now, dndvi, dndbi, valid = calculate_indices(stack)
    assert valid.tolist() == [[True, False]]
    assert np.isclose(ndvi_past[0, 0], 0.5)
    assert np.isclose(ndvi_now[0, 0], 2 / 3)
    assert np.isclose(ndbi_past[0, 0], -0.2)
    assert np.isclose(ndbi_now[0, 0], -0.25)
    assert np.isclose(dndvi[0, 0], 1 / 6)
    assert np.isclose(dndbi[0, 0], -0.05)
    assert np.isnan(ndvi_past[0, 1]) and np.isnan(dndvi[0, 1])


@pytest.mark.parametrize(("scale", "expected"), [(10, 25), (20, 7), (30, 3)])
def test_dynamic_min_patch_pixels_across_resolutions(scale: int, expected: int) -> None:
    """The 0.25 ha minimum is rounded up for each pixel size."""
    assert dynamic_min_patch_pixels(from_origin(0, 0, scale, scale)) == expected


def test_clean_binary_mask_removes_noise_and_small_components() -> None:
    """Opening and component filtering remove isolated pixels and undersized blobs."""
    mask = np.zeros((24, 24), dtype=bool)
    mask[5:12, 5:12] = True
    mask[16:20, 16:20] = True
    mask[0, 0] = True
    cleaned = clean_binary_mask(mask, min_patch_pixels=25)
    assert cleaned[8, 8]
    assert not cleaned[17, 17]
    assert not cleaned[0, 0]


def test_projected_polygon_area_and_missing_crs() -> None:
    """Projected hectares are exact for a known UTM square; absent CRS is rejected."""
    polygons = polygons_from_mask(np.ones((10, 10), dtype=bool), from_origin(700_000, 1_400_000, 10, 10), "EPSG:32643")
    assert len(polygons) == 1
    assert np.isclose(polygons.iloc[0].area_ha, 1.0)
    with pytest.raises(ValueError, match="no CRS"):
        polygons_from_mask(np.ones((1, 1), dtype=bool), from_origin(0, 10, 10, 10), None)


def test_scl_mask_classes() -> None:
    """Required invalid SCL codes are rejected and land classes are retained."""
    classes = np.arange(12)
    valid = scl_valid_mask_values(classes)
    assert not valid[np.array([0, 1, 3, 7, 8, 9, 10, 11])].any()
    assert valid[np.array([2, 4, 5, 6])].all()


def test_earth_engine_empty_project_error_is_offline() -> None:
    """An empty project ID fails before attempting to import or contact EE."""
    with pytest.raises(EarthEngineSetupError, match="GEE_PROJECT_ID"):
        initialise_earth_engine("")


def test_real_gee_fixture_is_loadable_and_has_healthy_reflectance() -> None:
    """A tiny real Earth Engine tile fixture exercises offline bundle validation."""
    fixture = Path(__file__).parent / "fixtures" / "real_live_bundle"
    bundle = load_precomputed_bundle(fixture)
    assert bundle.stack_path.is_file()
    health = assert_stack_healthy(bundle.stack_path, PipelineSettings(scale_meters=20))
    assert all(item["valid_fraction"] >= 0.5 for item in health.values())
    with rasterio.open(bundle.stack_path) as raster:
        assert raster.tags(ns="IMAGE_STRUCTURE").get("LAYOUT") == "COG"
        assert "Earth Engine" in raster.tags()["FIXTURE_SOURCE"]
    assert bundle.boundaries_path.exists() and bundle.roads_path.exists() and bundle.rainfall_path.exists()


def test_stale_constant_zero_tile_is_rejected(tmp_path) -> None:
    """Cached tiles with non-nodata but constant-zero reflectance must be refreshed."""
    path = tmp_path / "stale.tif"
    profile = {"driver": "GTiff", "height": 4, "width": 4, "count": 8,
               "dtype": "float32", "crs": "EPSG:32643", "transform": from_origin(0, 40, 10, 10),
               "nodata": RASTER_NODATA}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.zeros((8, 4, 4), dtype="float32"))
    assert not reflectance_tile_is_healthy(path, PipelineSettings(scale_meters=10))


def test_feature_period_policy_rejects_label_overlap() -> None:
    with pytest.raises(ValueError, match="overlaps labels"):
        assert_features_precede_labels([{"name": "leaky", "start": "2020-01-01", "end": "2020-04-30"}], "2020-01-01", "2020-04-30")
    assert_features_precede_labels([{"name": "baseline", "start": "2019-01-01", "end": "2019-04-30"}], "2020-01-01", "2020-04-30")
    assert_features_precede_t0([{"name": "baseline", "start": "2019-01-01", "end": "2019-04-30"}], "2020-01-01")
    with pytest.raises(ValueError, match="strictly before t0"):
        assert_features_precede_t0([{"name": "at_cutoff", "start": "2020-01-01", "end": "2020-01-01"}], "2020-01-01")


@pytest.mark.parametrize("years", [1, 2, 3])
def test_temporal_splits_keep_test_disjoint_and_allow_relaxed_pairing(years: int) -> None:
    train, validation, test = temporal_split(years)
    assert test == ((2023, 2026),)
    assert train
    assert max(end for _, end in train) <= validation[0][0]
    assert max(end for _, end in train) < test[0][0]
    assert validation[0][1] < test[0][0]
    assert all(end - start == years for start, end in train)


@pytest.mark.parametrize("years", [1, 2, 3])
def test_every_temporal_predictor_has_a_leakage_checked_period(years: int) -> None:
    train, validation, test = temporal_split(years)
    pairs = (*train, *validation, *test)
    assert len(TEMPORAL_FEATURES) == len(set(TEMPORAL_FEATURES))
    for pair in pairs:
        feature_periods = temporal_feature_periods(pair)
        assert {item["name"] for item in feature_periods} == set(TEMPORAL_FEATURES)
        assert_features_precede_labels(feature_periods, f"{pair[0] + 1}-01-01", f"{pair[1]}-04-30")
        assert_features_precede_t0(feature_periods, f"{pair[0]}-01-01")
        for item in feature_periods:
            if item.get("temporal_scope") == "dated":
                assert item["end"] < f"{pair[0]}-01-01"


def test_adaptive_observation_window_and_season_offset() -> None:
    """Select the narrowest window with at least three usable observations."""
    counts = [np.array([[3, 1, 0], [0, 2, 1]]),
              np.array([[4, 3, 2], [1, 3, 2]]),
              np.array([[5, 4, 3], [3, 4, 2]])]
    window, selected_count = select_adaptive_window(counts)
    assert window.tolist() == [[31, 61, 91], [91, 61, 91]]
    assert selected_count.tolist() == [[3, 3, 3], [3, 3, 2]]
    assert seasonal_offset_days(date(2024, 1, 1), date(2024, 2, 15)) == 45


def test_end_to_end_synthetic_pipeline(tmp_path) -> None:
    """Offline synthetic bundle runs through screening, training, prediction, and exports."""
    bundle = generate_synthetic_bundle(tmp_path / "input", PipelineSettings(scale_meters=30))
    assert all((bundle.annual_directory / f"annual_{year}.tif").is_file() for year in range(2016, 2027))
    with rasterio.open(bundle.stack_path) as core_stack:
        assert core_stack.count == 8
        assert list(core_stack.descriptions) == ["b4_past", "b8_past", "b11_past", "b4_present", "b8_present", "b11_present", "slope_deg", "pre2023_loss"]
    assert bundle.quality_path.exists()
    with rasterio.open(bundle.quality_path) as quality:
        assert list(quality.descriptions) == ["observations_first", "low_coverage_first", "window_days_first", "observations_second", "low_coverage_second", "window_days_second"]
    quality_summary = _quality_summary(bundle)
    quality_overlay = _low_coverage_overlay(bundle)
    assert quality_summary is not None and quality_summary["first_low_percent"] > 0
    assert quality_overlay is not None and np.any(quality_overlay[0][:, :, 3] > 0)
    screening = run_screening(bundle.stack_path, min_patch_pixels=1)
    persistence_paths = export_persistence_diagnostics(
        screening, bundle.annual_directory, tmp_path / "screening", 2023, 2026,
        minimum_observations=2, min_patch_pixels=1,
    )
    persistence = json.loads(persistence_paths["persistence_summary"].read_text(encoding="utf-8"))
    assert persistence["status"] == "available"
    assert persistence["strict_post_event_confirmation"] is False
    assert persistence["vegetation_loss"]["persistent_pixels"] <= persistence["vegetation_loss"]["original_pixels"]
    sweep = json.loads(persistence_paths["threshold_sensitivity"].read_text(encoding="utf-8"))
    assert len(sweep["sensitivity_sweep"]) == 3
    assert sweep["configured_thresholds_unchanged"] is True
    coverage = _usable_coverage_percent(bundle, screening)
    assert 0.0 < coverage <= 100.0
    summary_rows = _change_summary_csv(screening).decode("utf-8").splitlines()
    assert summary_rows[0] == "change_type,feature_id,area_ha,centroid_lon,centroid_lat"
    assert len(summary_rows) > 1
    assert screening.vegetation_loss_mask.any()
    assert screening.new_built_up_mask.any()
    loss_path, built_path = export_screening_vectors(screening, tmp_path / "screening")
    for path in (loss_path, built_path):
        assert path.exists()
        assert path.read_text(encoding="utf-8").startswith("{")
    assert "probable_cause" in gpd.read_file(loss_path).columns
    assert "cause_confidence" in gpd.read_file(built_path).columns
    assert screening.vegetation_loss.area_ha.sum() > 0
    assert screening.new_built_up.area_ha.sum() > 0
    assert not np.isclose(screening.vegetation_loss.area_ha.sum(), screening.new_built_up.area_ha.sum(), atol=0.01)

    result = run_susceptibility_model(bundle.stack_path, bundle.roads_path, screening, tmp_path / "model", total_samples=200)
    assert result.probability_path.exists()
    uncertainty = tmp_path / "model" / "susceptibility_uncertainty.tif"
    assert uncertainty.exists()
    with rasterio.open(uncertainty) as raster:
        uncertainty_values = raster.read(1)
        uncertainty_valid = uncertainty_values != raster.nodata
        assert uncertainty_valid.any()
        assert float(uncertainty_values[uncertainty_valid].min()) >= 0
    assert result.high_zones_path.exists()
    with rasterio.open(result.probability_path) as raster:
        values = raster.read(1)
        valid = values != raster.nodata
        assert valid.any()
        assert float(values[valid].min()) >= 0
        assert float(values[valid].max()) <= 100
        assert raster.tags().get("SCORE_TYPE") == "empirical_percentile_rank"
    high_zones = gpd.read_file(result.high_zones_path)
    assert high_zones.crs.to_epsg() == 4326
    assert "mean_rank" in high_zones.columns
    assert (tmp_path / "model" / "model_metrics.json").exists()
    assert (tmp_path / "model" / "feature_importance.json").exists()
    assert (tmp_path / "model" / "feature_importance.csv").exists()
    assert (tmp_path / "model" / "random_forest.joblib").exists()
    assert (tmp_path / "model" / "vegetation_loss_model.joblib").exists()
    assert (tmp_path / "model" / "vegetation_loss_susceptibility.tif").exists()
    assert (tmp_path / "model" / "built_up_model.joblib").exists()
    assert (tmp_path / "model" / "built_up_susceptibility.tif").exists()
    assert (tmp_path / "model" / "rank_uncertainty_bivariate.tif").exists()
    model_metadata = json.loads((tmp_path / "model" / "model_artifact_metadata.json").read_text(encoding="utf-8"))
    assert model_metadata["training_data_sha256"]
    assert model_metadata["feature_names"]
    assert (tmp_path / "model" / "temporal_evaluation.json").exists()
    metrics = json.loads((tmp_path / "model" / "model_metrics.json").read_text(encoding="utf-8"))
    assert set(metrics["separate_domain_models"]) == {"vegetation_loss", "built_up"}
    for domain in metrics["separate_domain_models"].values():
        assert domain["status"] == "available"
        assert Path(domain["model_path"]).is_file()
        assert Path(domain["prediction_path"]).is_file()
    assert "spatial_cv" in metrics and "low_confidence_validation" in metrics
    assert metrics["feature_periods"] and metrics["label_period"]
    for item in metrics["feature_periods"]:
        if item.get("temporal_scope") == "dated":
            assert item["end"] < "2023-01-01"
    comparison_names = set(metrics["model_comparisons"])
    assert {"distance_to_road_only", "logistic_all_features", "random_score_control"}.issubset(comparison_names)
    assert {"forest_edge_only", "rf_without_roads"}.issubset(comparison_names)
    assert {"rf_without_buffer_edge", "rf_without_spectral", "rf_without_terrain", "rf_without_historical_clearing"}.issubset(comparison_names)
    temporal = metrics["temporal_evaluation"]
    assert temporal["pair_definition"]["validation"] == [[2020, 2022]]
    assert temporal["pair_definition"]["test"] == [[2023, 2026]]
    assert temporal["feature_names"] == list(TEMPORAL_FEATURES)
    assert temporal["excluded_temporal_features"] and temporal["excluded_temporal_features"][0]["name"] == "distance_to_roads_m"
    for pair, feature_periods in temporal["feature_periods_by_pair"].items():
        _start, end = map(int, pair.split("->"))
        assert {item["name"] for item in feature_periods} == set(TEMPORAL_FEATURES)
        assert_features_precede_labels(feature_periods, f"{int(pair.split('->')[0]) + 1}-01-01", f"{end}-04-30")
        assert_features_precede_t0(feature_periods, f"{int(pair.split('->')[0])}-01-01")
    assert "No extra full-year gap is required" in temporal["leakage_note"]
    assert len(temporal["comparisons"]["sr_only"]["train_pairs_used"]) == 0
    assert len(temporal["comparisons"]["with_toa_fallback"]["train_pairs_used"]) <= 2
    assert temporal["comparisons"]["sr_only"]["status"] == "insufficient_classes"
    assert "elevation_m" in temporal["feature_names"]
    assert "distance_to_buffer_edge_m" in temporal["feature_names"]
    review_geojson, review_csv = create_validation_sample(
        screening, tmp_path / "validation", sample_size_per_stratum=10, seed=11,
        roads_path=bundle.roads_path, quality_path=bundle.quality_path,
        boundaries_path=bundle.boundaries_path,
    )
    assert review_geojson.exists() and review_csv.exists()
    design_path = tmp_path / "validation" / "validation_sample_design.json"
    design = json.loads(design_path.read_text(encoding="utf-8"))
    expected_strata = {
        "flagged_vegetation_loss", "flagged_built_up", "unflagged_near_flagged_or_roads",
        "unflagged_elsewhere", "low_coverage",
    }
    assert set(design["strata"]) == expected_strata
    assert np.isclose(sum(item["population_area_ha"] for item in design["strata"].values()), design["total_map_area_ha"])
    assert design["strata"]["low_coverage"]["map_class"] == "unclassified"
    sample_frame = gpd.read_file(review_geojson)
    assert set(sample_frame.stratum).issubset(expected_strata)
    assert {"reviewer", "label", "change_type", "confidence", "notes", "imagery_source", "imagery_date"}.issubset(sample_frame.columns)
    with pytest.raises(ValueError, match="labeled change"):
        summarize_validation(review_csv, design_path=design_path, bootstrap_replicates=100)

    config_path, manifest_path = write_run_metadata(
        tmp_path, {"synthetic": True, "past_date": "2023-02-01", "current_date": "2026-02-01",
                   "selected_current_date": "2026-02-01", "same_season": True, "dndvi": -0.15,
                   "dndbi": 0.10, "medium_threshold": 40, "high_threshold": 70},
        bundle, screening, PipelineSettings(scale_meters=30),
    )
    tag_run_artifact(review_geojson, tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert config["mode"] == "synthetic"
    assert config["adaptive_composite_candidate_windows"]["first_date"]
    assert config["actual_composite_windows_used"]["first_date"]
    assert config["boundary"]["official_esz_mask_applied"] is False
    assert "not independently validated" in config["validation_status"].lower()
    assert manifest["artifacts"]
    assert str(review_geojson.resolve()) in {item["path"] for item in manifest["artifacts"]}
    with rasterio.open(bundle.stack_path) as stack:
        assert stack.count == 8
        assert "DISCLAIMER" in stack.tags()
    tagged_boundaries = gpd.read_file(bundle.boundaries_path)
    assert "disclaimer" in tagged_boundaries.columns
    model_csv = tmp_path / "model" / "feature_importance.csv"
    assert model_csv.read_text(encoding="utf-8").startswith("# RUN_METADATA:")


def test_validation_sample_strata_are_exclusive_and_area_weighted(tmp_path) -> None:
    """Strata are exclusive, include low coverage, and weights sum to map area."""
    bundle = generate_synthetic_bundle(tmp_path / "input", PipelineSettings(scale_meters=30))
    screening = run_screening(bundle.stack_path, min_patch_pixels=1)
    _, csv_path = create_validation_sample(
        screening, tmp_path / "sample", sample_size_per_stratum=5, seed=7,
        roads_path=bundle.roads_path, quality_path=bundle.quality_path,
        boundaries_path=bundle.boundaries_path,
    )
    import pandas as pd
    frame = pd.read_csv(csv_path, keep_default_na=False)
    design = json.loads((tmp_path / "sample" / "validation_sample_design.json").read_text(encoding="utf-8"))
    assert set(frame.stratum).issubset(set(design["strata"]))
    assert len(frame) == sum(item["sampled_points"] for item in design["strata"].values())
    assert np.isclose(sum(item["population_area_ha"] for item in design["strata"].values()), design["total_map_area_ha"])
    assert set(frame.label) == {""}


def test_synthetic_completed_review_report_requires_matching_digest(tmp_path) -> None:
    """A saved report is current only for the exact completed reviewer input."""
    import hashlib

    import pandas as pd

    run_directory = tmp_path / "review_run"
    bundle = generate_synthetic_bundle(run_directory / "input", PipelineSettings(scale_meters=30))
    screening = run_screening(bundle.stack_path, min_patch_pixels=1)
    validation_directory = run_directory / "validation"
    _, labels_path = create_validation_sample(
        screening, validation_directory, sample_size_per_stratum=12, seed=17,
        roads_path=bundle.roads_path, quality_path=bundle.quality_path,
        boundaries_path=bundle.boundaries_path,
    )
    labels = pd.read_csv(labels_path, keep_default_na=False)
    labels["reviewer"] = "fixture-reviewer"
    labels["label"] = labels.predicted_label.map({"change": "change", "no_change": "no_change", "unclassified": "no_change"})
    labels["change_type"] = labels.predicted_change_type
    labels["confidence"] = "4"
    labels["imagery_source"] = "fixture reference"
    labels["imagery_date"] = "2025-01-15"
    labels.to_csv(labels_path, index=False)

    design_path = validation_directory / "validation_sample_design.json"
    report_path = validation_directory / "validation_report.json"
    digest_path = validation_directory / "reviewed_labels.sha256"
    assert not _review_report_matches(report_path, digest_path, None)
    report = summarize_validation(labels_path, report_path, design_path, bootstrap_replicates=100)
    assert report_path.is_file() and report["records"] == len(labels)
    digest = hashlib.sha256(labels_path.read_bytes() + b"\0" + design_path.read_bytes()).hexdigest()
    digest_path.write_text(digest, encoding="utf-8")
    assert _review_report_matches(report_path, digest_path, digest)
    assert not _review_report_matches(report_path, digest_path, "different-review-digest")

    config_path, manifest_path = write_run_metadata(
        run_directory,
        {"mode": "synthetic", "past_date": "2023-01-01", "current_date": "2026-01-01"},
        bundle, screening, PipelineSettings(scale_meters=30),
    )
    update_validation_status(run_directory, "Independent reviewer labels supplied; report available.", report_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "not independently validated" not in config["validation_status"].lower()
    assert manifest["validation_report"] == str(report_path.resolve())


def test_app_cache_hit_reads_saved_screening_artifacts_only(tmp_path, monkeypatch) -> None:
    """A complete core run cache is loaded without calling screen or pipeline stages."""
    from unittest.mock import Mock

    import app
    import core.screen

    parameters = {
        "past_date": "2023-01-01", "current_date": "2026-01-01",
        "selected_current_date": "2026-01-01", "same_season": False,
        "transition_years": 2, "buffer_meters": 5_000, "dndvi": -0.15,
        "dndbi": 0.10, "robust_mad": False, "medium_threshold": 40,
        "high_threshold": 70, "samples": 5_000, "scale_meters": 30,
        "synthetic": True, "include_osm_roads": True, "official_esz_path": "",
        "data_mode": "synthetic", "precomputed_directory": "",
    }
    cache_directory = tmp_path / "cache"
    monkeypatch.setattr(app, "CACHE_DIR", cache_directory)
    run_directory = cache_directory / "runs" / _parameter_hash(parameters)
    bundle = generate_synthetic_bundle(run_directory / "input", PipelineSettings(scale_meters=30))
    screening = run_screening(bundle.stack_path, parameters["dndvi"], parameters["dndbi"], min_patch_pixels=1)
    screening_directory = run_directory / "screening"
    save_screening_artifacts(screening, screening_directory)
    export_screening_vectors(screening, screening_directory)
    model_directory = run_directory / "model"
    model_directory.mkdir(parents=True, exist_ok=True)
    (model_directory / "model_metrics.json").write_text(json.dumps({"feature_names": ["fixture"]}), encoding="utf-8")
    (model_directory / "feature_importance.json").write_text("[]", encoding="utf-8")
    (model_directory / "high_susceptibility_zones.geojson").write_text(
        '{"type":"FeatureCollection","features":[]}', encoding="utf-8",
    )
    for name in (
        "change_susceptibility.tif", "random_forest.joblib", "model_artifact_metadata.json",
        "susceptibility_uncertainty.tif", "rank_uncertainty_bivariate.tif",
    ):
        (model_directory / name).write_bytes(b"artifact fixture")
    (run_directory / "run_config.json").write_text("{}", encoding="utf-8")
    (run_directory / "run_manifest.json").write_text("{}", encoding="utf-8")
    (run_directory / "run_metadata.json").write_text("{}", encoding="utf-8")

    run_pipeline_mock = Mock(side_effect=AssertionError("cache hit must not execute the pipeline"))
    screening_mock = Mock(side_effect=AssertionError("cache hit must not run screening"))
    monkeypatch.setattr(app, "run_pipeline", run_pipeline_mock)
    monkeypatch.setattr(core.screen, "run_screening", screening_mock)
    loaded_bundle, probability_path, metrics, importance, loaded_screening = _run_or_load(parameters, "fixture-project")

    assert loaded_bundle.stack_path == bundle.stack_path
    assert probability_path == model_directory / "change_susceptibility.tif"
    assert metrics["feature_names"] == ["fixture"]
    assert importance == []
    assert loaded_screening.valid_mask.shape == screening.valid_mask.shape
    run_pipeline_mock.assert_not_called()
    screening_mock.assert_not_called()
    # run_metadata.json duplicates run_config.json and is not consumed by the app.
    (run_directory / "run_metadata.json").rename(run_directory / "metadata_alias.saved.json")
    _run_or_load(parameters, "fixture-project")
    run_pipeline_mock.assert_not_called()
    # Legacy arrays are repaired locally; corrupt caches and live misses cannot ingest silently.
    arrays = screening_directory / "screening_arrays.npz"
    arrays.rename(screening_directory / "original_arrays.npz")
    _run_or_load(parameters, "fixture-project")
    assert arrays.is_file()
    _run_or_load(parameters, "fixture-project")
    run_pipeline_mock.assert_not_called()
    arrays.write_bytes(b"corrupt fixture")
    with pytest.raises((ValueError, OSError)):
        _run_or_load(parameters, "fixture-project")
    run_pipeline_mock.assert_not_called()
    live_parameters = {**parameters, "data_mode": "live", "synthetic": False}
    with pytest.raises(ValueError, match="Live cache miss"):
        _run_or_load(live_parameters, "fixture-project")
    run_pipeline_mock.assert_not_called()



def test_validate_official_esz_fixture_checks_crs_area_and_overlap(tmp_path) -> None:
    """A plausible overlapping polygon is accepted and returned on the UTM grid."""
    from shapely.geometry import box

    park = gpd.GeoDataFrame(geometry=[box(770_000, 1_417_000, 772_000, 1_419_000)], crs="EPSG:32643")
    esz = gpd.GeoDataFrame(geometry=[box(769_000, 1_416_000, 771_000, 1_418_000)], crs="EPSG:32643")
    path = tmp_path / "valid_esz.geojson"
    esz.to_crs("EPSG:4326").to_file(path, driver="GeoJSON")

    validated = validate_esz_geojson(path, park, area_range_km2=(3.9, 4.1))

    assert validated.crs.to_epsg() == 32643
    assert validated["name"].iloc[0] == "official_esz_boundary"
    assert np.isclose(validated.geometry.area.iloc[0] / 1_000_000, 4.0)


def test_validate_official_esz_rejects_invalid_or_nonoverlapping_geometry(tmp_path) -> None:
    from shapely.geometry import Polygon, box

    park = gpd.GeoDataFrame(geometry=[box(770_000, 1_417_000, 772_000, 1_419_000)], crs="EPSG:32643")
    nonoverlap = gpd.GeoDataFrame(geometry=[box(779_000, 1_417_000, 781_000, 1_419_000)], crs="EPSG:32643")
    path = tmp_path / "nonoverlap.geojson"
    nonoverlap.to_crs("EPSG:4326").to_file(path, driver="GeoJSON")
    with pytest.raises(ValueError, match="does not overlap"):
        validate_esz_geojson(path, park, area_range_km2=(3.9, 4.1))

    invalid = gpd.GeoDataFrame(
        geometry=[Polygon([(769_000, 1_416_000), (771_000, 1_418_000),
                           (769_000, 1_418_000), (771_000, 1_416_000),
                           (769_000, 1_416_000)])],
        crs="EPSG:32643",
    )
    invalid_path = tmp_path / "invalid_esz.geojson"
    invalid.to_crs("EPSG:4326").to_file(invalid_path, driver="GeoJSON")
    with pytest.raises(ValueError, match="invalid geometry"):
        validate_esz_geojson(invalid_path, park, area_range_km2=(0.1, 10))


def test_validate_official_esz_rejects_missing_crs(tmp_path, monkeypatch) -> None:
    from shapely.geometry import box

    import esz_boundary

    path = tmp_path / "missing_crs.geojson"
    path.write_text("{}", encoding="utf-8")
    no_crs = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs=None)
    monkeypatch.setattr(esz_boundary.gpd, "read_file", lambda _path: no_crs)
    park = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:32643")
    with pytest.raises(ValueError, match="must declare its coordinate"):
        validate_esz_geojson(path, park, area_range_km2=(0.0001, 1))


def test_run_metadata_records_applied_official_esz_hash(tmp_path) -> None:
    """Metadata records the full digest only when the saved mask is official."""
    import hashlib

    bundle = generate_synthetic_bundle(tmp_path / "input", PipelineSettings(scale_meters=30))
    screening = run_screening(bundle.stack_path, min_patch_pixels=1)
    boundaries = gpd.read_file(bundle.boundaries_path)
    boundaries.loc[boundaries.name == "analytical_buffer_5km", "name"] = "official_esz_boundary"
    boundaries.to_file(bundle.boundaries_path, driver="GeoJSON")
    esz_path = tmp_path / "supplied_esz.geojson"
    boundaries.loc[boundaries.name == "official_esz_boundary"].to_file(esz_path, driver="GeoJSON")
    digest = hashlib.sha256(esz_path.read_bytes()).hexdigest()

    config_path, _ = write_run_metadata(
        tmp_path, {"mode": "synthetic", "past_date": "2023-01-01", "current_date": "2026-01-01"},
        bundle, screening, PipelineSettings(scale_meters=30, official_esz_path=esz_path),
    )
    metadata = json.loads((tmp_path / "run_metadata.json").read_text(encoding="utf-8"))

    assert metadata["boundary"]["official_esz_mask_applied"] is True
    assert metadata["boundary"]["official_esz_sha256"] == digest
    assert json.loads(config_path.read_text(encoding="utf-8"))["boundary"] == metadata["boundary"]


def test_validation_report_known_area_adjusted_example(tmp_path) -> None:
    """Known stratified confusion inputs produce expected adjusted areas."""
    import pandas as pd

    strata = {
        "flagged_vegetation_loss": {"population_pixels": 100, "population_area_ha": 10.0, "sampled_points": 5, "map_class": "change"},
        "flagged_built_up": {"population_pixels": 0, "population_area_ha": 0.0, "sampled_points": 0, "map_class": "change"},
        "unflagged_near_flagged_or_roads": {"population_pixels": 300, "population_area_ha": 30.0, "sampled_points": 4, "map_class": "no_change"},
        "unflagged_elsewhere": {"population_pixels": 0, "population_area_ha": 0.0, "sampled_points": 0, "map_class": "no_change"},
        "low_coverage": {"population_pixels": 0, "population_area_ha": 0.0, "sampled_points": 0, "map_class": "unclassified"},
    }
    design_path = tmp_path / "validation_sample_design.json"
    design_path.write_text(json.dumps({"total_map_area_ha": 40.0, "total_map_pixels": 400, "pixel_area_m2": 1000.0,
                                       "low_coverage_policy": "Separate stratum", "strata": strata}), encoding="utf-8")
    rows = []
    for index, label in enumerate(["change", "no_change", "unsure", "change", "change"]):
        rows.append({"sample_id": f"veg-{index}", "stratum": "flagged_vegetation_loss", "label": label,
                     "reviewer": "R1", "predicted_label": "change", "stratum_population": 100, "stratum_area_ha": 10.0})
    for index, label in enumerate(["change", "no_change", "no_change", "no_change"]):
        rows.append({"sample_id": f"near-{index}", "stratum": "unflagged_near_flagged_or_roads", "label": label,
                     "reviewer": "R2", "predicted_label": "no_change", "stratum_population": 300, "stratum_area_ha": 30.0})
    labels_path = tmp_path / "reviewed.csv"
    pd.DataFrame(rows).to_csv(labels_path, index=False)
    report = summarize_validation(labels_path, design_path=design_path, bootstrap_replicates=200)
    excluded = report["unsure_scenarios"]["unsure_excluded"]
    assert np.isclose(excluded["stratified_confusion_area_ha"]["area_weight_sum_ha"], 40.0)
    assert np.isclose(excluded["estimated_reference_area_ha"]["change"]["estimate"], 15.0)
    assert np.isclose(excluded["estimated_reference_area_ha"]["no_change"]["estimate"], 25.0)
    assert np.isclose(excluded["overall_accuracy"]["estimate"], 0.75)
    assert np.isclose(excluded["class_metrics"]["change"]["precision_user_accuracy"]["estimate"], 0.75)
    assert np.isclose(excluded["class_metrics"]["change"]["recall_producer_accuracy"]["estimate"], 0.50)
    assert np.isclose(report["unsure_scenarios"]["unsure_as_change"]["estimated_reference_area_ha"]["change"]["estimate"], 15.5)
    assert np.isclose(report["unsure_scenarios"]["unsure_as_no_change"]["estimated_reference_area_ha"]["no_change"]["estimate"], 26.5)
    assert report["reviewer_count"] == 2
    assert excluded["estimated_reference_area_ha"]["change"]["ci95"] is not None


def test_validation_report_rejects_missing_design_strata(tmp_path) -> None:
    import pandas as pd

    design_path = tmp_path / "validation_sample_design.json"
    design_path.write_text(json.dumps({"strata": {"unflagged_elsewhere": {}}, "total_map_area_ha": 1}), encoding="utf-8")
    labels_path = tmp_path / "reviewed.csv"
    pd.DataFrame([{"sample_id": "1", "stratum": "unflagged_elsewhere", "label": "change", "reviewer": "A", "predicted_label": "no_change"}]).to_csv(labels_path, index=False)
    with pytest.raises(ValueError, match="inconsistent strata"):
        summarize_validation(labels_path, design_path=design_path, bootstrap_replicates=100)

