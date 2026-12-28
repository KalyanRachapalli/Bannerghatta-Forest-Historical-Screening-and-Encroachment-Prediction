"""Part 2 regression coverage for temporal isolation, raster masks, and UI artifacts."""
from pathlib import Path

import numpy as np
import pytest
import rasterio
from scipy.spatial.distance import pdist
from streamlit.testing.v1 import AppTest

import forecast_features
from feature_policy import assert_forecast_cohorts
from forecast_data import NODATA, TREE, annual_path, generate_demo, validate_inputs
from forecast_features import TEST, TRAIN, anchor_predictors, feature_dates, thin_sample
from forecast_model import model_metrics
from forecast_pipeline import MAIN, THREE, run_forecast
from forecast_ui import TAB_NAMES


def test_forecast_cohorts_and_observation_cutoffs():
    assert len(TRAIN) == 12
    assert {end - start for start, end in TRAIN} == {1, 2, 3}
    assert TEST == ((2021, 2024), (2022, 2025), (2023, 2026))
    assert_forecast_cohorts(TRAIN, TEST, 2021)
    with pytest.raises(ValueError, match="Training outcomes"):
        assert_forecast_cohorts((*TRAIN, TEST[0]), TEST, 2021)
    with pytest.raises(ValueError, match="strictly before"):
        feature_dates(2021, "2021-05-01")
    observed = feature_dates(2021, "2021-04-30")
    assert observed["ndvi"]["end"] == "2021-04-30"
    assert observed["ndvi_trend"]["end"] == "2020-04-30"
    assert observed["rain_anomaly"]["end"] == "2020-12-31"


def test_spaced_samples_balance_and_area_capture():
    xy = np.column_stack((np.arange(24) * 10., np.zeros(24)))
    y = np.arange(24) % 2
    indices = thin_sample(y, xy, max_samples=24, min_distance=30, seed=42)
    assert len(indices) > 0
    assert (pdist(xy[indices]) >= 30).all()
    assert y[indices].mean() == .5
    metrics = model_metrics([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], np.linspace(.9, 0, 10), curves=True)
    assert metrics["top_area"]["10"]["precision"] == 1
    assert metrics["top_area"]["10"]["capture"] == .5
    assert metrics["top_area"]["20"]["precision"] == .5
    assert sum(row["pixels"] for row in metrics["reliability"]) == 10


@pytest.fixture(scope="module")
def completed_demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("forest_forecast")
    inputs = root / "inputs"
    generate_demo(inputs)
    report, manifest = run_forecast(inputs, root / "results", sample_target=100,
                                    road_history=inputs / "demo_road_history.json")
    return inputs, root / "results", report, manifest


def test_anchor_file_reads_exclude_future(completed_demo, monkeypatch):
    inputs, _, _, _ = completed_demo
    _, profile, inside, geometry, _, _ = validate_inputs(inputs)
    years_read = []

    def observe(root, year):
        years_read.append(year)
        return annual_path(root, year)

    monkeypatch.setattr(forecast_features, "annual_path", observe)
    x, xy, pixels, _, _ = anchor_predictors(inputs, 2021, profile, inside, geometry)
    assert len(x) == len(xy) == len(pixels[0])
    assert sorted(years_read) == list(range(2016, 2022))


def test_forecast_raster_standing_forest_and_provenance(completed_demo):
    inputs, output, report, manifest = completed_demo
    assert manifest["provenance"] == "SYNTHETIC"
    assert len(report["training_cohorts"]) == 12
    assert set(report["spatial_cv"]) == {MAIN, THREE}
    assert [row["cohort"] for row in report["cohorts"]] == ["2021->2024", "2022->2025", "2023->2026"]
    assert all(row["models"][MAIN]["status"] == "ok" for row in report["cohorts"])
    with rasterio.open(annual_path(inputs, 2026)) as source:
        expected = source.read(10) == TREE
    with rasterio.open(output / "forecast_3yr_2026_2029.tif") as source:
        assert source.nodata == NODATA and source.count == 2
        assert source.tags()["DATA_PROVENANCE"] == "SYNTHETIC"
        probability, rank = source.read()
        assert np.array_equal(probability != NODATA, expected)
        assert np.array_equal(rank != NODATA, expected)
        assert ((0 <= probability[expected]) & (probability[expected] <= 1)).all()
        assert ((0 <= rank[expected]) & (rank[expected] <= 100)).all()
    with rasterio.open(output / "forecast_3yr_uncertainty.tif") as source:
        variance = source.read(1)
        assert np.array_equal(variance != NODATA, expected)
        assert ((0 <= variance[expected]) & (variance[expected] <= .25 + 1e-7)).all()


def test_forecast_tabs_open_without_running_historical_pipeline(completed_demo, monkeypatch):
    _, output, _, _ = completed_demo
    monkeypatch.setenv("BANNERGHATTA_FORECAST_DIR", str(output))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=60)
    assert not app.exception, [error.message for error in app.exception]
    assert not app.error, [error.value for error in app.error]
    assert tuple(tab.label for tab in app.tabs) == TAB_NAMES
    assert all(any("SYNTHETIC DATA" in warning.value for warning in tab.warning) for tab in app.tabs)
    assert {widget.label for widget in app.download_button} >= {"GeoJSON", "KML", "GPX", "1-Page PDF Patrol Brief"}
    next(widget for widget in app.radio if widget.label == "Map layer").set_value("Risk × uncertainty").run(timeout=30)
    assert not app.exception and not app.error

def test_training_reuses_anchor_features_without_changing_matrices(tmp_path, monkeypatch):
    from collections import Counter

    import forecast_pipeline
    from forecast_features import FEATURES, labeled_outcomes
    from forecast_model import SEED

    generate_demo(tmp_path)
    _, profile, inside, geometry, _, _ = validate_inputs(tmp_path)
    calls = []

    def track(*args):
        calls.append(args[1])
        return anchor_predictors(*args)

    monkeypatch.setattr(forecast_pipeline, "anchor_predictors", track)
    actual, _, _ = forecast_pipeline._train_samples(tmp_path, profile, inside, geometry, {}, 100, 30)
    expected = []
    for start, end in TRAIN:
        features, xy, pixels, _, _ = anchor_predictors(tmp_path, start, profile, inside, geometry)
        valid, labels, _ = labeled_outcomes(tmp_path, end, pixels)
        features[:, FEATURES.index("horizon_years")] = end - start
        chosen = thin_sample(labels[valid], xy[valid], 100, 30, SEED + start * 10 + end - start)
        expected.append(features[valid][chosen])
    assert Counter(calls) == Counter({start: 1 for start, _ in TRAIN})
    assert np.allclose(actual.x, np.concatenate(expected), rtol=0, atol=0)

def test_chunked_inference_matches_tree_probability_matrix():
    from forecast_model import forest, predict

    rng = np.random.default_rng(42)
    x = rng.normal(size=(37, 5)).astype("float32")
    y = (x[:, 0] > 0).astype(int)
    model = forest({"n_estimators": 13, "max_depth": 3}).fit(x, y)
    votes = np.stack([tree.predict_proba(x)[:, 1] for tree in model.estimators_])
    for batch in (1, 8, 37):
        for workers in (1, 2, 4):
            mean, variance = predict(model, x, batch=batch, variance=True, moment_jobs=workers)
            np.testing.assert_allclose(mean, votes.mean(axis=0), rtol=0, atol=1e-12)
            np.testing.assert_allclose(variance, votes.var(axis=0), rtol=0, atol=1e-12)

def test_export_cache_reuses_download_and_invalidates_on_changed_key_or_corruption(tmp_path, monkeypatch):
    from dataclasses import replace
    from unittest.mock import Mock

    from shapely.geometry import box

    import forecast_data
    from config import PipelineSettings
    from synthetic_data import artifact_bundle

    settings = PipelineSettings(cache_dir=tmp_path / "cache", scale_meters=10)
    geometry = box(77.5, 12.7, 77.6, 12.8)
    key = forecast_data._export_key(2016, geometry, geometry.bounds, settings)
    changed = forecast_data._export_key(2016, geometry, geometry.bounds, replace(settings, scale_meters=20))
    assert changed != key
    assert forecast_data._export_key(2017, geometry, geometry.bounds, settings) != key

    year = Mock(return_value=("image", {"sr_scenes": 4}))
    def download(_ee, _image, _bounds, _region, bundle, _settings, **_kwargs):
        bundle.stack_path.parent.mkdir(parents=True, exist_ok=True)
        bundle.stack_path.write_bytes(b"mock raster")

    monkeypatch.setattr(forecast_data, "_export_year", year)
    export = Mock(side_effect=download)
    monkeypatch.setattr(forecast_data, "_export_tiled_stack", export)
    first = artifact_bundle(tmp_path / "first")
    second = artifact_bundle(tmp_path / "second")
    result = forecast_data._export_cached_year(None, None, geometry.bounds, 2016, None, first, settings, key)
    assert result == {"sr_scenes": 4}
    assert forecast_data._export_cached_year(None, None, geometry.bounds, 2016, None, second, settings, key) == result
    assert year.call_count == export.call_count == 1
    assert second.stack_path.read_bytes() == b"mock raster"
    forecast_data._export_cached_year(None, None, geometry.bounds, 2016, None, second, settings, changed)
    assert export.call_count == 2
    (settings.cache_dir / "forecast_downloads" / f"2016-{key}" / "annual_2016.tif").write_bytes(b"corrupt")
    forecast_data._export_cached_year(None, None, geometry.bounds, 2016, None, second, settings, key)
    assert export.call_count == 3

def test_persistence_and_probability_labels_respect_follow_up_cutoff(tmp_path):
    from forecast_features import labeled_outcomes

    generate_demo(tmp_path, include_built_probability=True)
    pixels = np.array([10, 10, 10, 10]), np.array([10, 11, 12, 13])
    for year, cover in ((2020, [6, 6, 6, 1]), (2021, [6, 1, NODATA, 6])):
        with rasterio.open(annual_path(tmp_path, year), "r+") as raster:
            for band, new in ((9, [0, 0, 0, 0]), (10, cover), (12, [.8, .6, .9, .3])):
                values = raster.read(band)
                values[pixels] = new
                raster.write(values, band)
    diagnostic = {}
    valid, labels, _ = labeled_outcomes(tmp_path, 2020, pixels, persistence=True,
                                         outcome_cutoff=2021, diagnostics=diagnostic)
    assert valid.tolist() == [True, True, False, True]
    assert labels[valid].tolist() == [1, 0, 0]
    assert diagnostic["persistence_changed"] == diagnostic["persistence_excluded"] == 1

    diagnostic = {}
    valid, labels, _ = labeled_outcomes(tmp_path, 2020, pixels, persistence=True,
                                         outcome_cutoff=2020, built_prob_threshold=.75, diagnostics=diagnostic)
    assert valid.all() and labels.tolist() == [1, 0, 1, 0]
    assert diagnostic["persistence_follow_up"] == "endpoint_only"
    assert diagnostic["probability_changed"] == 1

def test_negative_ratio_and_oof_odds_adjustment():
    from scipy.special import logit

    from forecast_model import Samples, calibrate

    xy = np.column_stack((np.arange(48) * 30., np.zeros(48)))
    truth = (np.arange(48) % 4 == 0).astype(int)
    sample = thin_sample(truth, xy, 32, 30, 42, neg_ratio=3)
    y = truth[sample]
    assert len(y) == 32 and y.sum() == 8
    data = Samples(xy[sample], y, xy[sample], np.full(len(y), 3))
    calibration = calibrate(data, 500, {}, .04,
                            oof=(np.ones(len(y), dtype=bool), np.full(len(y), .25)))
    assert calibration.sampled_prevalence == .25
    assert calibration.offset == pytest.approx(logit(.04) - logit(.25))
    np.testing.assert_allclose(calibration.apply(np.array([.25])), [.04], atol=2e-4)

def test_early_toa_export_adds_optional_band_provenance_without_network():
    from unittest.mock import MagicMock

    from forecast_data import BAND_TOA, _export_year, annual_bands

    ee = MagicMock()
    collection = ee.ImageCollection.return_value.filterBounds.return_value.filterDate.return_value
    collection.size.return_value.getInfo.return_value = 1
    fallback_collection = collection.filter.return_value.linkCollection.return_value
    fallback_collection.size.return_value.getInfo.return_value = 2

    _, counts = _export_year(ee, object(), 2017, MagicMock(), include_band_toa=True)
    sr_masks = collection.map.return_value.median.return_value.mask.return_value.unmask.return_value
    band_flags = sr_masks.Not.return_value.And.return_value.updateMask.return_value
    band_flags.rename.assert_called_once_with(list(BAND_TOA))
    assert counts == {"sr_scenes": 1, "matched_toa_scenes": 2}
    assert annual_bands(include_band_toa=True)[-len(BAND_TOA):] == BAND_TOA

def test_halving_matches_exhaustive_on_prespecified_synthetic_seeds():
    from forecast_model import Samples, select_forest

    for seed in (42, 91):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(240, 3)).astype("float32")
        xy = rng.uniform(0, 2000, (len(x), 2))
        y = (x[:, 0] + .15 * x[:, 1] > 0).astype("uint8")
        data = Samples(x, y, xy, np.full(len(x), 3))
        exhaustive, full = select_forest(data, 500, select_trees=12, n_jobs=1)
        winner, shortlisted = select_forest(data, 500, select_trees=12, n_jobs=1, halving=True)
        assert len(shortlisted) == 2 and len(shortlisted[0]["halving_screen"]) == 4
        matched = next(row for row in full if row["params"] == winner)
        assert winner == exhaustive
        assert matched["objective"] == next(row["objective"] for row in shortlisted if row["params"] == winner)


def test_calibration_uses_sampled_prevalence_with_three_negatives_per_positive():
    from forecast_experiments import calibration_cv
    from forecast_model import Samples, calibrate

    y = np.tile([1, 0, 0, 0], 12)
    xy = np.column_stack((np.repeat(np.arange(12) * 600., 4), np.zeros(len(y))))
    data = Samples(np.zeros((len(y), 2)), y, xy, np.full(len(y), 3), np.full(len(y), 2017))
    raw = np.full(len(y), .25)
    keep = np.ones(len(y), dtype=bool)
    area_rate = .05
    calibration = calibrate(data, 500, {}, area_rate, oof=(keep, raw))
    assert calibration.sampled_prevalence == .25
    np.testing.assert_allclose(calibration.apply(raw), area_rate, atol=.001)
    study = calibration_cv(data, (keep, raw), 500, area_rate)
    assert study["status"] == "ok"
    for method in study["methods"].values():
        assert method["brier_mean"] == pytest.approx(area_rate * (1 - area_rate), abs=.001)


def test_dashboard_reads_skipped_stages_and_preserves_refit_disclaimer(completed_demo, tmp_path, monkeypatch):
    import json
    from shutil import copyfile

    _, source, report, manifest = completed_demo
    output = tmp_path / "existing_run"
    (output / "model").mkdir(parents=True)
    for name in ("forecast_3yr_2026_2029.tif", "forecast_3yr_uncertainty.tif", "forecast_patrol_zones.geojson"):
        copyfile(source / name, output / name)
    execution = {**report["execution"], "benchmarks": "skipped", "ablations": "skipped",
                 "block_sensitivity": "skipped", "forecast_model": "refit_through_2026"}
    (output / "forecast_manifest.json").write_text(json.dumps({**manifest, "stats": {
        **manifest["stats"], "execution": execution}}), encoding="utf-8")
    (output / "model/forecast_evaluation.json").write_text(json.dumps({**report, "execution": execution}),
                                                         encoding="utf-8")
    monkeypatch.setenv("BANNERGHATTA_FORECAST_DIR", str(output))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=60)
    assert not app.exception and not app.error
    assert any("Data source" == value.value for value in app.tabs[1].subheader)
    assert any("Held-out scores and driver importance use the separate model" in value.value
               for value in app.tabs[0].caption)
    assert {item.value for item in app.tabs[1].info} >= {
        "Benchmark models were skipped for this run.", "Feature ablations were skipped for this run.",
        "Block sensitivity was skipped for this run."}
