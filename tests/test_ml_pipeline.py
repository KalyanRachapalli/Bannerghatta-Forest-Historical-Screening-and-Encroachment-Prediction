"""End-to-end offline test of the susceptibility pipeline on synthetic data."""
from __future__ import annotations

import json

import rasterio

from config import PipelineSettings
from ml_model import run_susceptibility_model
from screening import run_screening
from synthetic_data import generate_synthetic_bundle


def test_ml_pipeline_on_synthetic_bundle(tmp_path) -> None:
    """Synthetic contract data supports a complete local model run with no network access."""
    bundle = generate_synthetic_bundle(tmp_path / "input", PipelineSettings(scale_meters=200))
    screening = run_screening(bundle.stack_path, min_patch_pixels=1)
    output = tmp_path / "output"
    result = run_susceptibility_model(bundle.stack_path, bundle.roads_path, screening, output, total_samples=80)
    assert result.probability_path.exists()
    assert result.high_zones_path.exists()
    with rasterio.open(result.probability_path) as raster:
        assert raster.count == 1
        assert raster.nodata == -9999.0
    metrics = json.loads((output / "model_metrics.json").read_text(encoding="utf-8"))
    assert "low_confidence_validation" in metrics
    assert (output / "feature_importance.csv").exists()
    assert (output / "feature_importance.json").exists()
    assert (output / "random_forest.joblib").exists()
    assert (output / "model_artifact_metadata.json").exists()
