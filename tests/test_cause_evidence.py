"""Optional dNBR and NASA FIRMS cause evidence tests."""
from __future__ import annotations

import io
import json
from datetime import date

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

import cause_evidence
from cause_evidence import (
    apply_patch_cause_evidence,
    build_dnbr_sidecar,
    fetch_firms_detections,
)


def _annual(path, *, b8: float, b12: float | None) -> None:
    count = 6 if b12 is not None else 5
    values = np.zeros((count, 4, 4), dtype="float32")
    values[1] = b8
    if b12 is not None:
        values[5] = b12
    with rasterio.open(path, "w", driver="GTiff", height=4, width=4, count=count,
                       dtype="float32", crs="EPSG:32643", transform=from_origin(770000, 1419000, 250, 250),
                       nodata=-9999) as target:
        target.write(values)


def test_dnbr_sidecar_is_optional_and_leaves_core_contract_outside(tmp_path) -> None:
    annual = tmp_path / "annual"
    annual.mkdir()
    _annual(annual / "annual_2023.tif", b8=0.8, b12=0.2)
    _annual(annual / "annual_2026.tif", b8=0.5, b12=0.5)
    status = build_dnbr_sidecar(annual, tmp_path)
    assert status["status"] == "available"
    with rasterio.open(tmp_path / "cause_evidence.tif") as source:
        assert source.count == 3
        assert source.descriptions == ("b12_past", "b12_present", "dnbr_past_minus_present")
        assert np.isclose(source.read(3)[0, 0], 0.6)

    _annual(annual / "annual_2026.tif", b8=0.5, b12=None)
    missing = build_dnbr_sidecar(annual, tmp_path)
    assert missing["status"] == "unavailable"
    assert "B12" in missing["reason"]


def test_firms_client_missing_key_and_cached_mock_response(tmp_path, monkeypatch) -> None:
    missing = fetch_firms_detections((77.0, 12.0, 78.0, 13.0), [], tmp_path, map_key="")
    assert missing["status"] == "unavailable"
    assert "not supplied" in missing["reason"]

    calls = []
    response = b"latitude,longitude,bright_ti4,acq_date,satellite\n12.8,77.6,345,2023-02-01,N\n"

    def fake_open(url, timeout):
        calls.append((url, timeout))
        return io.BytesIO(response)

    monkeypatch.setattr(cause_evidence, "urlopen", fake_open)
    arguments = ((77.0, 12.0, 78.0, 13.0), [(date(2023, 2, 1), date(2023, 2, 1))], tmp_path,
                 {"map_key": "fixture-key", "sources": ("VIIRS_SNPP_SP",)})
    first = fetch_firms_detections(*arguments[:3], **arguments[3])
    second = fetch_firms_detections(*arguments[:3], **arguments[3])
    assert first["status"] == second["status"] == "available"
    assert len(first["detections"]) == 1
    assert len(calls) == 1


def test_patch_cause_classifier_joins_mocked_firms_and_dnbr(tmp_path, monkeypatch) -> None:
    bounds = gpd.GeoDataFrame({"name": ["analytical_buffer_5km"]},
                              geometry=[box(769000, 1416000, 771000, 1419000)], crs="EPSG:32643")
    boundaries_path = tmp_path / "boundaries.geojson"
    bounds.to_crs("EPSG:4326").to_file(boundaries_path, driver="GeoJSON")
    polygon = gpd.GeoDataFrame({"area_ha": [1.0], "persistent_fraction": [0.8]},
                               geometry=[box(770000, 1417000, 770500, 1417500)], crs="EPSG:32643")
    vector_paths = (tmp_path / "vegetation_loss.geojson", tmp_path / "new_built_up.geojson")
    polygon.to_crs("EPSG:4326").to_file(vector_paths[0], driver="GeoJSON")
    gpd.GeoDataFrame({"area_ha": [], "persistent_fraction": []}, geometry=[], crs="EPSG:32643").to_file(vector_paths[1], driver="GeoJSON")
    cause_path = tmp_path / "cause_evidence.tif"
    with rasterio.open(cause_path, "w", driver="GTiff", height=10, width=10, count=3, dtype="float32",
                       crs="EPSG:32643", transform=from_origin(769000, 1419000, 200, 200), nodata=-9999) as target:
        target.write(np.full((10, 10), 0.2, dtype="float32"), 3)
    (tmp_path / "cause_evidence_schema.json").write_text(json.dumps({"status": "available"}), encoding="utf-8")
    rainfall = tmp_path / "rainfall.json"
    rainfall.write_text('{"percent_difference": -5}', encoding="utf-8")
    point = polygon.to_crs("EPSG:4326").geometry.iloc[0].centroid
    monkeypatch.setattr(cause_evidence, "fetch_firms_detections", lambda *a, **k: {
        "status": "available", "detections": [{"longitude": point.x, "latitude": point.y}], "errors": [],
    })

    apply_patch_cause_evidence(vector_paths, boundaries_path, cause_path, rainfall,
                               [(date(2023, 2, 1), date(2023, 2, 1))], tmp_path / "cache")
    output = gpd.read_file(vector_paths[0])
    assert output["probable_cause"].iloc[0] == "Fire-related vegetation disturbance candidate"
    assert output["cause_confidence"].iloc[0] == "rule-based: medium"
    assert isinstance(output["cause_evidence"].iloc[0], (list, np.ndarray))
    assert any("FIRMS detections" in item for item in output["cause_evidence"].iloc[0])
