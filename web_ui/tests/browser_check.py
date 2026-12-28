"""Browser smoke and artifact checks, using the supplied local Chromium executable."""

import argparse
import json
import math
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import rasterio
from PIL import Image
from playwright.sync_api import expect, sync_playwright
from rasterio.warp import transform_bounds

ROOT = Path(__file__).resolve().parents[2]


def read(url):
    with urlopen(url, timeout=45) as response:
        return response.read(), dict(response.headers.items())


def get_json(url):
    return json.loads(read(url)[0])


def expect_error(url, status, headers=None):
    try:
        with urlopen(Request(url, headers=headers or {}), timeout=10):
            raise AssertionError(f"Unexpected success at {url}")
    except HTTPError as exc:
        assert exc.code == status, (url, exc.code, status)


def check_artifacts(url, runs):
    historical = next(run for run in runs if run["kind"] == "historical" and run["provenance"] == "REAL")
    forecast = next(run for run in runs if run["name"].endswith("/forecast-final-default"))
    history_url = f'{url}/api/runs/{historical["id"]}'
    forecast_url = f'{url}/api/runs/{forecast["id"]}'
    original = ROOT / historical["name"]
    details = get_json(history_url)
    config = json.loads((original / "run_config.json").read_text())
    assert details["period"] == list(config["actual_comparison_dates"].values())
    assert details["config"]["screening_summary"] == config["screening_summary"]
    assert len([key for key in details["layers"] if key.startswith("annual-")]) == 11
    saved_stats = get_json(history_url + "/overview")
    assert 0 <= saved_stats["usable_coverage"] <= 100
    assert saved_stats["high_zone_count"] == len(json.loads(
        (original / "model/high_susceptibility_zones.geojson").read_text())["features"])
    reports = get_json(history_url + "/reports?name=importance&name=metrics")["reports"]
    assert reports["importance"] == json.loads((original / "model/feature_importance.json").read_text())
    assert reports["metrics"]["spatial_cv"] == json.loads((original / "model/model_metrics.json").read_text())["spatial_cv"]
    loss_path = "screening/vegetation_loss.geojson"
    assert read(history_url + "/download?file=" + loss_path)[0] == (original / loss_path).read_bytes()
    png, headers = read(history_url + "/raster/rank")
    bounds = json.loads(headers["X-Map-Bounds"])
    bounds_ws = bounds[0][1], bounds[0][0], bounds[1][1], bounds[1][0]
    with rasterio.open(original / "model/change_susceptibility.tif") as source:
        expected = transform_bounds(source.crs, "EPSG:4326", *source.bounds)
        for actual, extent in zip(bounds_ws, expected, strict=True):
            assert math.isclose(actual, extent, abs_tol=.001), (bounds_ws, expected)
    assert Image.open(BytesIO(png)).getchannel("A").getextrema() == (0, 255)
    full = Image.open(BytesIO(read(forecast_url + "/raster/probability")[0])).getchannel("A")
    filtered = Image.open(BytesIO(read(forecast_url + "/raster/probability?threshold=.99")[0])).getchannel("A")
    assert full.histogram()[0] < filtered.histogram()[0]
    report = get_json(forecast_url + "/reports?name=evaluation")["reports"]["evaluation"]
    saved = json.loads((ROOT / forecast["name"] / "model/forecast_evaluation.json").read_text())
    assert report["pooled"]["multi_horizon_rf"] == saved["pooled"]["multi_horizon_rf"]
    for name, prefix in (("pdf", b"%PDF"), ("gpx", b"<?xml"), ("kml", b"<?xml"), ("geojson", b"{")):
        assert read(forecast_url + "/export/" + name)[0].startswith(prefix)
    assert b"centroid_lon" in read(history_url + "/export/csv")[0]
    assert get_json(history_url + "/evidence?priority=1")
    for suffix in ("/download?file=..%2F..%2Fapp.py", "/download?file=worker_settings.json", "/raster/no-such-layer"):
        expect_error(history_url + suffix, 404)
    expect_error(history_url + "/raster/rank?threshold=nan", 422)
    expect_error(url + "/", 403, {"Host": "untrusted.invalid"})
    return historical, forecast


def check_browser(url, chromium, historical, forecast):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(chromium), headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        tile_hosts = {"basemaps.cartocdn.com", "server.arcgisonline.com", "tile.opentopomap.org", "tile.openstreetmap.org"}
        external, problems = [], []

        def intercept(route):
            if route.request.url.startswith(url + "/") or route.request.url.startswith("blob:"):
                route.continue_()
            else:
                if urlsplit(route.request.url).hostname not in tile_hosts:
                    external.append(route.request.url)
                route.abort("blockedbyclient")

        context.route("**/*", intercept)
        page = context.new_page()
        page.on("pageerror", lambda error: problems.append(error.stack or str(error)))
        page.on("console", lambda message: problems.append(message.text)
                if message.type == "error" and "ERR_BLOCKED_BY_CLIENT" not in message.text else None)
        page.on("response", lambda response: problems.append(f"{response.status} {response.url}")
                if response.status >= 400 else None)
        page.goto(url, wait_until="networkidle")
        expect(page.locator("h1")).to_have_text("Forest change in Bannerghatta")
        expect(page.locator("#run")).to_have_value(historical["id"])
        expect(page.locator("img.leaflet-image-layer")).to_have_count(1)
        expect(page.get_by_text("Usable imagery", exact=True)).to_be_visible()
        images = ROOT / "web_ui/generated"
        images.mkdir(exist_ok=True)
        page.screenshot(path=images / "overview-desktop.png")
        page.locator(".leaflet-control-zoom-in").first.click()
        page.get_by_role("button", name="Presentation view").click()
        expect(page.locator("#sidebar")).to_be_hidden()
        page.get_by_role("button", name="Exit presentation").click()
        page.get_by_role("link", name="Change screening", exact=True).click()
        expect(page.get_by_label("First observation")).to_have_value(historical["period"][0])
        expect(page.get_by_label("Second observation")).to_have_value(historical["period"][1])
        with page.expect_response(lambda response: "/raster/dndvi" in response.url and response.ok):
            page.get_by_label("Raster layer").select_option("dndvi")
        page.get_by_text("Hansen comparison", exact=True).click()
        page.get_by_role("link", name="Satellite explorer", exact=True).click()
        expect(page.locator("img.leaflet-image-layer")).to_have_count(2)
        with page.expect_response(lambda response: "/raster/annual-2016" in response.url and response.ok):
            page.get_by_label("Observation or index").first.select_option("annual-2016")
        page.get_by_role("link", name="Patrol priorities", exact=True).click()
        page.get_by_role("button", name="Inspect priority 1", exact=True).click()
        expect(page.get_by_text("Mean NDVI in annual composites")).to_be_visible(timeout=30_000)
        page.get_by_role("link", name="Forecast risk map", exact=True).click()
        expect(page.get_by_text("No completed real-data forecast is available.", exact=False)).to_be_visible()
        page.get_by_label("Show saved demo runs").check()
        expect(page.locator("#run")).to_have_value(forecast["id"])
        expect(page.locator("#source-status")).to_contain_text("SYNTHETIC DATA")
        with page.expect_response(lambda response: "/raster/probability?" in response.url
                                  and "threshold=0.01" in response.url and response.ok):
            page.get_by_label("Raster layer").select_option("probability")
        expect(page.get_by_role("slider", name="Display probability", exact=False)).to_have_count(0)
        expect(page.get_by_text("Darker red means higher probability · showing 1% and above")).to_be_visible()
        page.get_by_role("link", name="Patrol priorities", exact=True).click()
        page.get_by_label("Saved risk tier").select_option("Medium Risk")
        with page.expect_download() as pending:
            page.get_by_role("link", name="GPX", exact=True).click()
        assert pending.value.suggested_filename.endswith("_medium.gpx")
        page.get_by_role("link", name="Model insights", exact=True).click()
        expect(page.get_by_text("Forecast predictor importance")).to_be_visible()
        page.get_by_role("link", name="Model validation", exact=True).click()
        page.get_by_label("Evaluation model").select_option("three_year_only_rf")
        expect(page.get_by_text("Held-out forecast tests")).to_be_visible()
        page.get_by_text("Calibration reliability", exact=True).click()
        page.get_by_role("link", name="Data & methodology", exact=True).click()
        expect(page.get_by_text("From satellite observations to field review")).to_be_visible()
        page.get_by_role("link", name="Pipeline & runs", exact=True).click()
        expect(page.get_by_text("Processing stages")).to_be_visible()
        page.get_by_role("link", name="Downloads", exact=True).click()
        expect(page.get_by_text("Model evaluation and supporting evidence", exact=True)).to_be_visible()
        page.reload(wait_until="networkidle")
        expect(page.locator("h1")).to_have_text("Downloads")
        page.goto(url + "/#overview", wait_until="networkidle")
        other = [option.get_attribute("value") for option in page.locator("#run option").all()
                 if option.get_attribute("value") != historical["id"]]
        page.locator("#run").select_option(other[0])
        expect(page.locator("#run")).to_have_value(other[0])
        for width, height in ((1280, 720), (390, 844)):
            page.set_viewport_size({"width": width, "height": height})
            page.wait_for_load_state("networkidle")
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.get_by_role("button", name="Menu", exact=True).click()
        expect(page.locator("#sidebar")).to_be_visible()
        page.get_by_role("link", name="Satellite explorer", exact=True).click()
        expect(page.locator("#sidebar")).to_be_hidden()
        expect(page.locator("img.leaflet-image-layer")).to_have_count(2)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.screenshot(path=images / "explorer-mobile.png")
        assert not external, external
        assert not problems, problems
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--chromium", required=True, type=Path)
    args = parser.parse_args()
    response = get_json(args.url + "/api/runs")
    historical, forecast = check_artifacts(args.url, response["runs"])
    print("Artifact checks passed", flush=True)
    check_browser(args.url, args.chromium, historical, forecast)
    print("Browser checks passed with external requests blocked", flush=True)
