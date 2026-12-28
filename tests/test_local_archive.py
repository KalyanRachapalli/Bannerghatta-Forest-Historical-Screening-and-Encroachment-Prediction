"""Offline regression coverage for archive resume, historical screening and forecast periods."""
import json
import shutil
import sys

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from shapely.geometry import LineString, box

import download_bannerghatta_data as downloader
import forecast_pipeline
from forecast_data import (
    NODATA,
    PAIR_YEARS,
    annual_path,
    generate_demo,
    local_forecast_years,
    write_json,
)
from local_screening import cached_years, screen_period


def test_archive_download_resume(tmp_path, monkeypatch, capsys):
    seen = []
    park = box(775100, 1409100, 775130, 1409130)
    grid = downloader.grid_for(park.buffer(2000))
    raster = np.ones((grid["height"], grid["width"]), dtype="float32")
    raster_path = tmp_path / "park.geojson"
    gpd.GeoDataFrame(geometry=[park], crs=downloader.CRS).to_file(raster_path)
    root = tmp_path / "archive"

    class Image:
        def select(self, _):
            return self

        def toFloat(self):
            return self

        def unmask(self, *_):
            return self

    class Engine:
        def Geometry(self, value):
            return value

    def download_tile(_image, profile, bands, key, path):
        seen.append(path.parent.name)
        with downloader.atomic_path(path) as temp, rasterio.open(temp, "w", count=len(bands), **profile) as dst:
            for i, name in enumerate(bands, 1):
                data = raster[:profile["height"], :profile["width"]]
                dst.write(np.zeros_like(data) if name.startswith("toa_") else data, i)
            dst.descriptions = bands
            dst.update_tags(ARCHIVE_KEY=key)

    def osm(_poly, tags, _path, _endpoint):
        seen.append("osm")
        features = {"element": ["way"], "id": [1], next(iter(tags)): ["test"]}
        geometry = [LineString([(775100, 1409100), (775130, 1409130)])]
        return gpd.GeoDataFrame(features, geometry=geometry, crs=downloader.CRS).to_crs(4326)

    monkeypatch.setattr(downloader, "initialise_earth_engine", lambda project: Engine())
    monkeypatch.setattr(downloader, "get_tile", download_tile)
    monkeypatch.setattr(downloader, "osm_cell", osm)
    monkeypatch.setattr(downloader, "static_image", lambda *_: (
        Image(), tuple(b for bands in downloader.STATIC.values() for b in bands), {}))
    monkeypatch.setattr(downloader, "year_image", lambda *_: (
        Image(), (*downloader.MODEL, *downloader.DYNAMIC, *downloader.SENTINEL[:-1]),
        {"sr_scenes": 4, "matched_toa_scenes": 0}))
    downloader.acquire(root, PAIR_YEARS, 2000, "mock-project", raster_path)
    assert cached_years(root) == list(PAIR_YEARS)
    assert {"2021", "2026", "osm", "static"}.issubset(seen)
    manifest = json.loads((root / "download_manifest.json").read_text())
    assert manifest["available_years"] == list(PAIR_YEARS)
    assert json.loads((root / "forecast_inputs.json").read_text())["available_years"] == list(PAIR_YEARS)
    assert manifest["years"]["2021"]["sr_pixels"] > 0
    seen.clear()

    def offline(_project):
        raise AssertionError("A complete archive should require no GEE access")

    monkeypatch.setattr(downloader, "initialise_earth_engine", offline)
    downloader.acquire(root, PAIR_YEARS, 2000, "")
    assert not seen
    monkeypatch.setattr(sys, "argv", ["download_bannerghatta_data.py", "--dry-run"])
    downloader.main()
    preview = capsys.readouterr().out
    assert "sentinel2_2021.tif" in preview and "sentinel2_2026.tif" in preview
    assert "sentinel2_2016.tif" not in preview
    with rasterio.open(root / "dist_to_roads.tif") as dist, rasterio.open(root / "sentinel2_2021.tif") as s2:
        assert dist.transform == s2.transform
        assert dist.read(1, masked=True).min() == 0


def setup_screen_inputs(root, years):
    root.mkdir(exist_ok=True)
    grid = downloader.grid_for(box(775000, 1409000, 775020, 1409020))
    write_json(root / "download_manifest.json", {"schema": downloader.ARCHIVE, "provenance": "SYNTHETIC",
               "crs": downloader.CRS, "resolution_m": 10, "years": {str(year): {} for year in years}})
    for i, year in enumerate(years):
        with rasterio.open(root / f"sentinel2_{year}.tif", "w", count=2, **grid) as dst:
            dst.descriptions = ("NDVI", "NDBI")
            dst.write(np.array([[[.5-i/4, .4], [.6, NODATA]], [[.1+i/2, 0], [.2, NODATA]]], dtype="float32"))
        with rasterio.open(root / f"dynamic_world_{year}.tif", "w", count=1, **grid) as dst:
            dst.descriptions = ("label",)
            dst.write(np.array([[1 if i == 0 else 6, 1], [6, NODATA]], dtype="float32"), 1)


def test_historical_period(tmp_path):
    root, output = tmp_path / "inputs", tmp_path / "historical"
    setup_screen_inputs(root, PAIR_YEARS)
    result = screen_period(root, output, "2021-02-01", "2026-03-01")
    assert result["conversion_ha"] == .01
    assert result["conversion_km2"] == .0001
    assert result["paired_land_cover_ha"] == .03
    assert result["polygons"] == 1
    with rasterio.open(output / "historical_change.tif") as data:
        assert data.read(3)[0, 0] == -.25
        assert data.read(4)[0, 0] == pytest.approx(.5)
        assert data.read(5)[1, 1] == NODATA
    feature = gpd.read_file(output / "forest_to_built.geojson").iloc[0]
    assert feature["area_ha"] == .01
    with pytest.raises(ValueError, match="earliest first"):
        screen_period(root, output, "2026", "2021")


def test_shifted_forecast_cli_reads_local_data(tmp_path, monkeypatch):
    root, output = tmp_path / "inputs", tmp_path / "forecast"
    setup_screen_inputs(root, range(2016, 2027))
    generate_demo(root)

    def offline(*args, **kwargs):
        pytest.fail("Local mode attempted a live download")

    monkeypatch.setattr(forecast_pipeline, "acquire_live_inputs", offline)
    monkeypatch.setattr(sys, "argv", ["forecast_pipeline.py", "--mode", "local", "--data-dir", str(root),
                                     "--output", str(output), "--forecast-base-year", "2023", "--fast",
                                     "--samples", "100", "--select-trees", "12", "--n-jobs", "1"])
    assert forecast_pipeline.main() == 0
    manifest = json.loads((output / forecast_pipeline.MANIFEST).read_text())
    assert manifest["inference"] == [2023, 2026]
    assert [tuple(row) for row in manifest["test"]] == list(forecast_pipeline.TEST)
    assert manifest["seed"] == 42
    with rasterio.open(output / "forecast_3yr_2023_2026.tif") as src, rasterio.open(
            output / "forecast_observed_change.tif") as observed:
        assert src.tags()["BASELINE"] == "2023"
        assert src.tags()["ENDPOINT"] == "2026"
        assert observed.tags()["CACHE_KEY"] == src.tags()["CACHE_KEY"]
        labels = observed.read(1, masked=True)
        assert (labels.compressed() == 1).any()
        assert np.isin(labels.compressed(), [0, 1]).all()



def test_streamlit_local_screening(tmp_path, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = Path(__file__).resolve().parents[1] / "app.py"
    archive = tmp_path / "archive"
    setup_screen_inputs(archive, PAIR_YEARS)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BANNERGHATTA_DATA_DIR", str(archive))
    page = AppTest.from_file(str(app)).run(timeout=30)
    page.selectbox[0].set_value("Local annual archive").run(timeout=30)
    assert not page.exception and not page.error
    next(button for button in page.button if button.label == "Compare seasons").click().run(timeout=30)
    assert not page.exception and not page.error
    assert any(metric.value == "0.01 ha" for metric in page.metric)
    next(slider for slider in page.slider if slider.label == "Before / after divider (%)").set_value(90).run(timeout=30)
    assert not page.exception and not page.error


def test_earth_engine_tile_timeout_splits_on_exact_grid(tmp_path, monkeypatch):
    from rasterio.io import MemoryFile
    from rasterio.transform import Affine

    requests_seen = []

    class Image:
        def getDownloadURL(self, args):
            requests_seen.append(args)
            return "https://example.test/tile"

    class Response:
        def __enter__(self):
            args = requests_seen[-1]
            width, height = args["dimensions"]
            if width > 128:
                raise downloader.requests.Timeout("simulated large request timeout")
            transform = Affine(*args["crs_transform"])
            with MemoryFile() as mem:
                with mem.open(driver="GTiff", count=1, dtype="float32", crs=downloader.CRS,
                              width=width, height=height, transform=transform) as dst:
                    dst.write(np.full((height, width), transform.c, dtype="float32"), 1)
                self.content = mem.read()
            return self

        def __exit__(self, *_):
            return False

        def raise_for_status(self):
            pass

    monkeypatch.setattr(downloader.requests, "get", lambda *args, **kwargs: Response())
    grid = downloader.grid_for(box(775000, 1409000, 777560, 1411560))
    path = tmp_path / "tile.tif"
    downloader.get_tile(Image(), grid, ("test",), "generation", path)
    assert [r["dimensions"] for r in requests_seen] == [[256, 256], *([[128, 128]] * 4)]
    assert downloader.valid_raster(path, grid, ("test",), "generation")
    with rasterio.open(path) as src:
        assert src.read(1)[0, 0] == 775000
        assert src.read(1)[0, -1] == 776280



def test_read_local_osm_extract(tmp_path, monkeypatch):
    source = tmp_path / "snapshot.osm"
    source.write_text("""<osm version="0.6" generator="test">
      <node id="1" lat="12.8" lon="77.57" />
      <node id="2" lat="12.802" lon="77.57" />
      <node id="3" lat="12.802" lon="77.572" />
      <node id="4" lat="12.8" lon="77.572" />
      <way id="1"><nd ref="1" /><nd ref="2" /><tag k="highway" v="residential" /></way>
      <way id="2"><nd ref="1" /><nd ref="2" /><nd ref="3" /><nd ref="4" /><nd ref="1" />
        <tag k="building" v="yes" /></way>
    </osm>""", encoding="utf-8")
    roi = gpd.GeoSeries([box(77.56, 12.79, 77.58, 12.81)], crs=4326).to_crs(downloader.CRS).iloc[0]

    def offline(*args, **kwargs):
        pytest.fail("A local OSM extract should not query Overpass")

    monkeypatch.setattr(downloader, "osm_cell", offline)
    assert downloader.fetch_osm(tmp_path, "roads", roi, osm_xml=source).geometry.iloc[0].geom_type == "LineString"
    assert downloader.fetch_osm(tmp_path, "settlements", roi, osm_xml=source).geometry.iloc[0].geom_type == "Polygon"



@pytest.fixture
def paired_archive(tmp_path):
    authoritative, local = tmp_path / "synthetic_source", tmp_path / "pair"
    generate_demo(authoritative)
    setup_screen_inputs(local, PAIR_YEARS)
    annual_path(local, 2021).parent.mkdir()
    for year in PAIR_YEARS:
        shutil.copyfile(annual_path(authoritative, year), annual_path(local, year))
    shutil.copyfile(authoritative / "aoi_boundaries.geojson", local / "aoi_boundaries.geojson")
    return local


def test_paired_forecast_both_horizons_and_cli_defaults(paired_archive, tmp_path, monkeypatch):
    from forecast_data import validate_inputs
    from forecast_features import EXTRA_FEATURES, FEATURES, anchor_predictors

    def offline(*args, **kwargs):
        pytest.fail("A local forecast attempted Earth Engine access")

    monkeypatch.setattr(forecast_pipeline, "acquire_live_inputs", offline)
    assert local_forecast_years(paired_archive) == PAIR_YEARS
    assert sorted(path.stem for path in (paired_archive / "forecast_annual").glob("*.tif")) == [
        "annual_2021", "annual_2026"]
    _, profile, inside, geometry, _, _ = validate_inputs(paired_archive, years=PAIR_YEARS)
    x, _, pixels, _, _ = anchor_predictors(paired_archive, 2026, profile, inside, geometry, extra_features=True)
    with rasterio.open(annual_path(paired_archive, 2021)) as earlier:
        red, nir = earlier.read((1, 2))[:, pixels[0], pixels[1]]
    prior_ndvi = (nir - red) / (nir + red)
    expected_rate = (x[:, FEATURES.index("ndvi")] - prior_ndvi) / 5
    np.testing.assert_allclose(x[:, len(FEATURES) + EXTRA_FEATURES.index("ndvi_slope_last_3")], expected_rate)
    np.testing.assert_allclose(x[:, FEATURES.index("ndvi_trend")], expected_rate)

    cli = ["forecast_pipeline.py", "--mode", "local", "--data-dir", str(paired_archive)]
    screening = tmp_path / "default-screen"
    monkeypatch.setattr(sys, "argv", [*cli, "--screen", "--output", str(screening)])
    assert forecast_pipeline.main() == 0
    summary = json.loads((screening / "period_summary.json").read_text())
    assert [summary["start_year"], summary["end_year"]] == list(PAIR_YEARS)

    for base in PAIR_YEARS:
        output = tmp_path / f"predict-{base}"
        selection = ["--forecast-base-year", "2021"] if base == 2021 else []
        monkeypatch.setattr(sys, "argv", [*cli, "--output", str(output), *selection,
                                         "--fast", "--samples", "120", "--select-trees", "12", "--n-jobs", "1"])
        assert forecast_pipeline.main() == 0
        manifest = json.loads((output / forecast_pipeline.MANIFEST).read_text())
        assert manifest["inference"] == [base, base + 3]
        assert manifest["train"] == [[2021, 2026]] and manifest["test"] == [] and manifest["seed"] == 42
        assert manifest["execution"]["retrospective"] == (base == 2021)
        assert manifest["annual_health"].keys() == {"2021", "2026"}
        assert (output / "forecast_3yr_uncertainty.tif").is_file()
        assert (output / "forecast_patrol_zones.geojson").is_file()
        with rasterio.open(output / f"forecast_3yr_{base}_{base + 3}.tif") as src:
            probability = src.read(1, masked=True).compressed()
            assert len(probability) and np.all((probability >= 0) & (probability <= 1))
        observed = output / "forecast_observed_change.tif"
        if base == 2021:
            assert manifest["observed_comparison"] == [2021, 2026]
            with rasterio.open(observed) as src:
                assert src.tags()["OBSERVED_ENDPOINT"] == "2026"
        else:
            assert not observed.exists()
            assert manifest["observed_comparison"] is None


def test_streamlit_paired_forecast_selector(paired_archive, tmp_path, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = Path(__file__).resolve().parents[1] / "forecast_ui.py"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BANNERGHATTA_DATA_DIR", str(paired_archive))
    page = AppTest.from_file(str(app)).run(timeout=30)
    base = next(widget for widget in page.selectbox if widget.label == "Forecast base year")
    assert base.value == 2026 and base.options == ["2021", "2026"]
    base.set_value(2021).run(timeout=30)
    next(button for button in page.button if button.label == "Generate forecast").click().run(timeout=30)
    assert not page.exception and not page.error
    assert any(widget.label == "Overlay observed 2021–2026 change" for widget in page.checkbox)
