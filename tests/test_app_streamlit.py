"""Headless Streamlit smoke test with fully local synthetic artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import rasterio
from sklearn.ensemble import RandomForestClassifier
from streamlit.testing.v1 import AppTest

import config
import core
from config import PipelineSettings
from field_exports import enrich_patrol_zones
from ml_model import vectorize_high_zones
from run_metadata import write_run_metadata
from screening import run_screening
from synthetic_data import generate_synthetic_bundle


def test_streamlit_synthetic_tabs_render_without_exceptions(tmp_path, monkeypatch) -> None:
    """Exercise every rendered tab using deterministic offline artifacts."""
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")

    def fake_run_pipeline(settings, progress=None):
        root = Path(settings.output_directory)
        bundle = generate_synthetic_bundle(root / "input", PipelineSettings(scale_meters=30))
        screening = run_screening(bundle.stack_path, min_patch_pixels=1)
        output = root / "outputs"
        output.mkdir(parents=True, exist_ok=True)
        probability_path = output / "change_susceptibility.tif"
        with rasterio.open(bundle.stack_path) as source:
            profile = source.profile.copy()
            profile.update(count=1, dtype="float32", nodata=-9999.0)
            valid = np.all(source.read((1, 2, 3, 4, 5, 6)) != -9999.0, axis=0)
            ranks = np.full(valid.shape, -9999.0, dtype="float32")
            ranks[valid] = 25.0
            rows, cols = np.where(valid)
            if rows.size:
                centre_row, centre_col = int(rows[len(rows) // 2]), int(cols[len(cols) // 2])
                row_slice = slice(max(0, centre_row - 5), min(valid.shape[0], centre_row + 5))
                col_slice = slice(max(0, centre_col - 5), min(valid.shape[1], centre_col + 5))
                ranks[row_slice, col_slice][valid[row_slice, col_slice]] = 90.0
            with rasterio.open(probability_path, "w", **profile) as target:
                target.write(ranks, 1)
            uncertainty_path = output / "susceptibility_uncertainty.tif"
            with rasterio.open(uncertainty_path, "w", **profile) as target:
                uncertainty = np.where(valid, 12.0, -9999.0).astype("float32")
                target.write(uncertainty, 1)
            bivariate_path = output / "rank_uncertainty_bivariate.tif"
            bivariate_profile = profile.copy()
            bivariate_profile.update(dtype="uint8", nodata=255)
            with rasterio.open(bivariate_path, "w", **bivariate_profile) as target:
                target.write(np.where(valid, 1, 255).astype("uint8"), 1)
        high_zones = enrich_patrol_zones(
            vectorize_high_zones(probability_path), bundle.roads_path, bundle.boundaries_path,
        )
        high_zones.to_crs("EPSG:4326").to_file(output / "high_susceptibility_zones.geojson", driver="GeoJSON")
        metrics = {
            "feature_names": ["fixture_feature"], "spatial_cv": {}, "separate_domain_models": {},
            "model_comparisons": {}, "temporal_evaluation": None,
        }
        (output / "model_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        (output / "feature_importance.json").write_text("[]", encoding="utf-8")
        persisted_model = RandomForestClassifier(n_estimators=2, random_state=42).fit([[0.0], [1.0]], [0, 1])
        joblib.dump(persisted_model, output / "random_forest.joblib")
        (output / "model_artifact_metadata.json").write_text(
            json.dumps({"sklearn_version": "test-fixture", "feature_names": ["fixture_feature"]}),
            encoding="utf-8",
        )
        write_run_metadata(
            root,
            {"data_mode": "synthetic", "past_date": settings.past_date,
             "current_date": settings.current_date, "samples": settings.samples,
             "dndvi": settings.dndvi, "dndbi": settings.dndbi},
            bundle, screening, settings.pipeline,
        )
        model = SimpleNamespace(
            probability_path=probability_path, metrics=metrics, feature_importance=[],
        )
        return SimpleNamespace(bundle=bundle, model=model, screening=screening)

    monkeypatch.setattr(core, "run_pipeline", fake_run_pipeline)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.selectbox[1].set_value(30)
    app.button[0].click()
    app.run(timeout=90)

    assert not app.exception, [item.message for item in app.exception]
    assert [tab.label for tab in app.tabs] == [
        "Overview", "Change screening", "Risk insights", "Field action",
        "3-Year Future Forecast (2026–2029)", "Model Accuracy & 2021–2026 Proof",
        "Field Patrol Priorities & Exports",
    ]
    assert all(tab.children for tab in app.tabs)
    missing_banners = [
        tab.label for tab in app.tabs[:4]
        if not any("SYNTHETIC DATA" in warning.value for warning in tab.warning)
    ]
    assert not missing_banners, {tab.label: [item.value for item in tab.warning] for tab in app.tabs}
    assert any(button.label == "Download relative susceptibility rank × uncertainty layer" for button in app.download_button)
    assert any(button.label == "Download high-priority KML" for button in app.download_button)
    assert any(button.label == "Download GPX patrol points" for button in app.download_button)
    assert any(button.label == "Download one-page field brief (PDF)" for button in app.download_button)
    assert any(selectbox.label == "High-priority polygon" for selectbox in app.selectbox)
    assert any("Loaded saved Random Forest model" in caption.value for caption in app.caption)
