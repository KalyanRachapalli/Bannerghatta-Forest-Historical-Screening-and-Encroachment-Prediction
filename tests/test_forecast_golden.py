"""Golden synthetic regression captured before the improvement work."""

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio

from forecast_data import generate_demo
from forecast_pipeline import run_forecast

FIXTURES = Path(__file__).parent / "fixtures"


def check_numbers(actual, expected):
    if isinstance(expected, dict):
        for key, value in expected.items():
            check_numbers(actual[key], value)
    elif isinstance(expected, list):
        for left, right in zip(actual, expected, strict=True):
            check_numbers(left, right)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-7, abs=1e-9)
    else:
        assert actual == expected


def test_tiny_synthetic_matches_saved_forecast(tmp_path):
    inputs = tmp_path / "inputs"
    output = tmp_path / "run"
    generate_demo(inputs)
    report, _ = run_forecast(inputs, output, sample_target=100, n_jobs=1, select_trees=12,
                             skip_benchmarks=True, skip_block_sensitivity=True,
                             road_history=inputs / "demo_road_history.json")
    expected = json.loads((FIXTURES / "forecast_golden.json").read_text(encoding="utf-8"))
    for key in ("selected_parameters", "three_year_only_parameters"):
        assert report[key] == expected[key]
    check_numbers(report, expected)
    with rasterio.open(output / "forecast_3yr_2026_2029.tif") as raster, np.load(
        FIXTURES / "forecast_golden_raster.npz"
    ) as reference:
        forecast = raster.read()
        assert np.array_equal(forecast == raster.nodata, reference["forecast"] == raster.nodata)
        np.testing.assert_allclose(forecast, reference["forecast"], rtol=1e-6, atol=1e-6)

def test_cli_publishes_timing_before_manifest(tmp_path, monkeypatch):
    import sys

    import forecast_pipeline

    def run(_inputs, output, *, _publish_manifest, **_kwargs):
        assert not _publish_manifest
        output.mkdir()
        return {"cohorts": []}, {"provenance": "SYNTHETIC"}

    write = forecast_pipeline.write_json

    def check(path, payload):
        assert path.name == forecast_pipeline.MANIFEST
        assert (tmp_path / "run" / "stage_timings.json").is_file()
        write(path, payload)

    monkeypatch.setattr(sys, "argv", ["forecast_pipeline.py", "--mode", "precomputed",
                                     "--inputs", str(tmp_path), "--output", str(tmp_path / "run")])
    monkeypatch.setattr(forecast_pipeline, "run_forecast", run)
    monkeypatch.setattr(forecast_pipeline, "write_json", check)
    assert forecast_pipeline.main() == 0

@pytest.mark.parametrize("flag,value", [("--samples", "1"), ("--spacing-m", "nan"),
                                        ("--neg-ratio", "0"), ("--n-jobs", "0")])
def test_invalid_live_numeric_arguments_fail_without_acquisition(tmp_path, monkeypatch, capsys, flag, value):
    import sys

    import forecast_pipeline

    def unexpected(*_args, **_kwargs):
        pytest.fail("numeric validation must precede live acquisition")

    monkeypatch.setattr(sys, "argv", ["forecast_pipeline.py", "--mode", "live", "--output", str(tmp_path), flag, value])
    monkeypatch.setattr(forecast_pipeline, "acquire_live_inputs", unexpected)
    with pytest.raises(SystemExit) as result:
        forecast_pipeline.main()
    assert result.value.code == 2
    assert "error:" in capsys.readouterr().err

def test_parallel_fold_predictions_match_sequential():
    from forecast_model import Samples, crossfit, forest

    rng = np.random.default_rng(42)
    x = rng.normal(size=(48, 5)).astype("float32")
    y = np.arange(48) % 2
    data = Samples(x, y, x[:, :2], np.full(len(y), 3))
    folds = [(np.arange(24), np.arange(24, 48)), (np.arange(24, 48), np.arange(24))]
    model = forest({"n_estimators": 18}, n_jobs=1)
    left = crossfit(model, data, folds)
    right = crossfit(model, data, folds, fold_jobs=2)
    np.testing.assert_array_equal(left[0], right[0])
    np.testing.assert_allclose(left[1], right[1], rtol=0, atol=1e-14)
    assert left[2] == right[2]

def test_forward_folds_enforce_embargo_and_exclude_reserved_outcomes():
    from forecast_experiments import forward_folds
    from forecast_model import Samples

    anchor = np.repeat([2016, 2017, 2018, 2019, 2020], 2)
    x = np.zeros((10, 2))
    data = Samples(x, np.tile([0, 1], 5), x, np.ones(10, dtype="int64"), anchor)
    folds = forward_folds(data, gap=1)
    assert folds
    for cutoff, train, valid in folds:
        assert (anchor[train] + data.horizon[train]).max() <= cutoff
        assert anchor[valid].min() >= cutoff + 2
        assert (anchor[valid] + data.horizon[valid]).min() > anchor[train].max()
    data.horizon[-1] = 2
    with pytest.raises(ValueError, match="beyond the TRAIN cutoff"):
        forward_folds(data)
