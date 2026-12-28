from datetime import date
from importlib import import_module
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box
from streamlit.testing.v1 import AppTest

from config import PipelineSettings
from core.pipeline import RunSettings, run_pipeline, screening_dates
from field_exports import patrol_brief_pdf, study_boundary, zones_to_kml
from forecast_backtest import _summary, backtest_plan, run_backtest
from forecast_exports import export_zones
from model_reporting import (
    WEAK_RANK_WARNING,
    spatial_comparison_rows,
    weak_spatial_rank,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("mode", ["live", "precomputed", "synthetic"])
@pytest.mark.parametrize("second", ["2022-01-01", "2021-12-31"])
def test_bad_dates_stop_before_ingest(tmp_path, monkeypatch, mode, second):
    def forbidden(*args, **kwargs):
        pytest.fail("Rejected dates must not reach ingestion")
    monkeypatch.setattr(import_module("core.pipeline"), "load_inputs", forbidden)
    out = tmp_path / "invalid"
    with pytest.raises(ValueError, match="later than the first"):
        run_pipeline(RunSettings(PipelineSettings(), out, mode=mode, past_date="2022-01-01",
                                 current_date=second))
    assert not out.exists()


def test_season_alignment_and_leap_day():
    with pytest.raises(ValueError, match="Match seasons"):
        screening_dates("2024-02-29", "2024-03-04", same_season=True)
    with pytest.raises(ValueError, match="later than the first"):
        screening_dates("2024-02-29", "2025-03-04", selected_second="2024-01-01", same_season=True)
    assert screening_dates("2024-02-29", "2025-03-04", same_season=True)[1] == date(2025, 2, 28)


def test_streamlit_rejects_equal_dates_at_startup():
    app = AppTest.from_file(str(ROOT / "app.py"))
    app.session_state["screening_date_1"] = date(2023, 2, 14)
    app.session_state["screening_date_2"] = date(2023, 2, 14)
    app.run()
    assert not app.exception
    assert any("second screening date later" in item.value for item in app.error)


@pytest.mark.parametrize("forecast", [False, True])
def test_kml_clips_all_rings_to_official_boundary(tmp_path, caplog, forecast):
    boundary_path = tmp_path / "aoi_boundaries.geojson"
    gpd.GeoDataFrame({"name": ["analytical_buffer_5km", "official_esz_boundary"]},
                     geometry=[box(0, 0, 4, 4), box(0, 0, 2, 2)], crs=4326).to_file(boundary_path)
    boundary = study_boundary(boundary_path)
    invalid = Polygon([(0, 0), (1, 1), (0, 1), (1, 0)])
    zones = gpd.GeoDataFrame(
        {"mean_rank": [98, 97, 96], "priority": [1, 2, 3], "tier": ["High Risk"] * 3,
         "mean_probability": [.08] * 3, "mean_uncertainty": [.01] * 3},
        geometry=[box(1, 1, 3, 3), box(3, 3, 4, 4), invalid], crs=4326)
    data = (export_zones(zones, "REAL", "KML", boundary=boundary) if forecast
            else zones_to_kml(zones, boundary=boundary))
    tree = ElementTree.fromstring(data)
    assert len(tree.findall(".//{*}Placemark")) == 1
    coordinates = tree.findall(".//{*}coordinates")
    assert coordinates
    for ring in coordinates:
        for coord in ring.text.split():
            lon, lat, _ = map(float, coord.split(","))
            assert boundary.covers(Point(lon, lat))
    assert "no valid polygon after clipping" in caplog.text
    assert "empty or invalid geometry" in caplog.text


def test_spatial_reporting_uses_cv_and_pdf_warning():
    pytest.importorskip("pypdf")
    from pypdf import PdfReader
    metrics = {"spatial_cv": {"roc_auc": {"mean": .59, "std": .04}},
               "holdout": {"roc_auc": .99},
               "model_comparisons": {"forest_edge_only": {"roc_auc": {"mean": .48, "std": .03}}}}
    rows = spatial_comparison_rows(metrics)
    assert [row["ROC-AUC mean"] for row in rows] == [.59, .48, None]
    assert rows[-1]["Status"] == "Unavailable"
    assert weak_spatial_rank(metrics)
    assert not weak_spatial_rank({"spatial_cv": {"roc_auc": {"mean": .60}}})
    zones = gpd.GeoDataFrame({"mean_rank": [90], "area_ha": [2.]}, geometry=[box(0, 0, 1, 1)], crs=4326)
    pdf = PdfReader(BytesIO(patrol_brief_pdf(zones, metrics=metrics)))
    assert WEAK_RANK_WARNING in pdf.pages[0].extract_text()


def test_backtest_cutoffs_labels_and_short_archive(tmp_path):
    plans = list(backtest_plan(range(2016, 2027)))
    assert plans[0][0] == 2019 and plans[-1][0] == 2023
    for cutoff, training, test in plans:
        assert all(start < end <= cutoff for start, end in training)
        assert test == (cutoff, cutoff + 3)
        assert test not in training
    (tmp_path / "forecast_annual").mkdir()
    for year in range(2021, 2027):
        (tmp_path / "forecast_annual" / f"annual_{year}.tif").touch()
    result = run_backtest(tmp_path)
    assert result["status"] == "insufficient_test_cohorts"
    assert result["periods"] == []


def test_no_change_baseline_top_precision_is_tie_aware():
    labels = np.asarray([1, 0, 0, 0])
    result = _summary(labels, np.zeros(len(labels)))
    assert result["roc_auc"] == .5
    assert result["precision_top_5pct"] == .25
