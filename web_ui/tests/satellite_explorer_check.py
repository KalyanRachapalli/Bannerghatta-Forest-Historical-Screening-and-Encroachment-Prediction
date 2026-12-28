"""Check paired satellite maps against real saved runs served by the local viewer."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


def get_json(url):
    with urlopen(url, timeout=45) as response:
        return json.load(response)


def check(url, chromium, screenshots):
    runs = get_json(f"{url}/api/runs")["runs"]
    archived = {tuple(map(str, run["period"])): run for run in runs
                if run["archive_screening"] and run["provenance"] == "REAL"}
    start, end = ("2018", "2026") if ("2018", "2026") in archived else min(archived)
    other_end = next((second for first, second in sorted(archived) if first == start and second != end), None)
    run_api = f"{url}/api/runs/{archived[start, end]['id']}"
    pair = get_json(run_api + "/ndvi-comparison")
    assert pair["paired_pixels"] > 0
    assert abs(pair["end_mean"] - pair["start_mean"] - pair["mean_change"]) < 1e-6
    assert 0 <= pair["decrease_share"] + pair["increase_share"] <= 1
    with (urlopen(run_api + "/raster/ndvi_past", timeout=45) as first,
          urlopen(run_api + "/raster/ndvi_present", timeout=45) as second):
        assert first.headers["X-Map-Bounds"] == second.headers["X-Map-Bounds"]
        assert first.read() != second.read(), "This check needs a pair with visible yearly differences."

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(chromium))
        context = browser.new_context(viewport={"width": 1440, "height": 1100})
        context.route("https://**/*", lambda route: route.abort("blockedbyclient"))
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("response", lambda response: errors.append(f"{response.status} {response.url}")
                if response.url.startswith(url + "/") and response.status >= 400 else None)
        page.goto(f"{url}/?workflow=historical&start={start}&end={end}#spectral")
        left = page.get_by_role("combobox", name="Left map layer", exact=True)
        right = page.get_by_role("combobox", name="Right map layer", exact=True)
        left_map = page.get_by_role("region", name=f"{start} NDVI", exact=True)
        right_map = page.get_by_role("region", name=f"{end} NDVI", exact=True)
        expect(left).to_have_value("ndvi_past")
        expect(right).to_have_value("ndvi_present")
        expect(left.locator("option[value='ndvi_present']")).to_have_count(0)
        expect(right.locator("option[value='ndvi_past']")).to_have_count(0)
        expect(page.get_by_text("Mean NDVI change", exact=True)).to_be_visible()
        expect(left_map.get_by_alt_text(f"{start} NDVI", exact=True)).to_be_visible()
        expect(right_map.get_by_alt_text(f"{end} NDVI", exact=True)).to_be_visible()
        if screenshots:
            page.screenshot(path=str(screenshots / "satellite-comparison-desktop.png"), full_page=True)

        def map_image_width(map_view):
            return map_view.locator("img.bm-pixel-raster").evaluate("(img) => img.getBoundingClientRect().width")

        width = map_image_width(left_map)
        left_map.get_by_role("button", name="Zoom in").click()
        assert map_image_width(left_map) > width
        assert abs(map_image_width(left_map) - map_image_width(right_map)) <= 2

        page.get_by_role("button", name="Show NDVI change").click()
        change_map = page.get_by_role("region", name=f"NDVI change · {start} → {end}", exact=True)
        expect(change_map.get_by_alt_text(f"NDVI change · {start} → {end}", exact=True)).to_be_visible()
        expect(left).to_have_value("ndvi_past")
        expect(right).to_have_value("dndvi")
        expect(page.get_by_role("button", name="Show both years")).to_have_attribute("aria-pressed", "true")
        page.get_by_role("button", name="Show both years").click()
        expect(right_map.get_by_alt_text(f"{end} NDVI", exact=True)).to_be_visible()
        expect(right).to_have_value("ndvi_present")

        if other_end:
            page.get_by_label("End year", exact=True).select_option(other_end)
            expect(page.get_by_role("heading", name=f"{other_end} NDVI", exact=True)).to_be_visible()
            expect(page.get_by_text(f"{other_end} mean NDVI", exact=True)).to_be_visible()

        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        if screenshots:
            page.screenshot(path=str(screenshots / "satellite-comparison-mobile.png"), full_page=True)
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8766")
    parser.add_argument("--chromium", required=True, type=Path)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    check(args.url.rstrip("/"), args.chromium, args.screenshots)
    print("Satellite comparison passed with real saved layers, linked zoom, change mode, years and mobile layout.")


