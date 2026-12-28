"""Check visibility and selection of saved patrol areas on the local forecast viewer."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright
from shapely.geometry import Point, shape


def read_json(url):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def check(url, chromium, screenshot):
    runs = read_json(url + "/api/runs")["runs"]
    run = next(row for row in runs if row["kind"] == "forecast" and row["provenance"] == "REAL")
    base = f"{url}/api/runs/{run['id']}"
    tiers = ("High Risk", "Medium Risk")
    boundary = shape(read_json(base + "/vector/park?scope=park")["features"][0]["geometry"])
    areas = {}
    for tier in tiers:
        query = urlencode({"scope": "park", "tier": tier})
        areas[tier] = read_json(base + "/patrol?" + query)["features"]
        assert len(areas[tier]) == 50
        for feature in areas[tier]:
            properties = feature["properties"]
            assert boundary.covers(shape(feature["geometry"]))
            assert boundary.covers(Point(properties["longitude"], properties["latitude"]))
        export = read_json(base + "/export/geojson?" + query)["features"]
        assert export == areas[tier]
        with urlopen(base + "/export/gpx?" + query, timeout=30) as response:
            waypoints = ET.fromstring(response.read()).findall("{*}wpt")
        assert len(waypoints) == len(areas[tier])
        assert all(boundary.covers(Point(float(point.get("lon")), float(point.get("lat")))) for point in waypoints)
    start, end = run["period"]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(chromium))
        page = browser.new_page(viewport={"width": 1440, "height": 950})
        page.route("https://**/*", lambda route: route.abort("blockedbyclient"))
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(f"{url}/?workflow=forecast&start={start}&end={end}#patrol")
        map_view = page.get_by_role("region", name="Saved priority areas")
        pins = map_view.locator(".patrol-area-pin")
        tier_picker = page.get_by_role("combobox", name="Saved risk tier")
        legend = map_view.get_by_role("button", name="Saved forecast patrol areas")

        for tier in tiers:
            if tier != tiers[0]:
                tier_picker.select_option(tier)
            expected = [f"Priority {feature['properties']['priority']}" for feature in areas[tier]]
            expect(pins).to_have_count(len(expected))
            assert pins.evaluate_all("(pins) => pins.map(pin => pin.getAttribute('aria-label'))") == expected

            # At the overview zoom some markers can overlap. Select a marker with a clear click target.
            name = pins.evaluate_all("""pins => {
              const pin = pins.find(candidate => {
                const box = candidate.getBoundingClientRect();
                const target = document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2);
                return candidate.contains(target);
              });
              return pin?.getAttribute("aria-label");
            }""")
            assert name in expected, "No priority marker is selectable at the current zoom."
            if screenshot and tier == tiers[0]:
                map_view.screenshot(path=str(screenshot))
            map_view.get_by_role("button", name=name, exact=True).click()
            priority = name.split()[-1]
            expect(page.get_by_role("heading", name=f"Area {priority}", exact=True)).to_be_attached()
            expect(page.get_by_role("button", name=f"Inspect priority {priority}", exact=True)).to_have_attribute(
                "aria-pressed", "true")
            expect(map_view.locator(".leaflet-popup").get_by_text(name, exact=True)).to_be_visible()

            legend.click()
            expect(pins).to_have_count(0)
            legend.click()
            expect(pins).to_have_count(len(expected))
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8766")
    parser.add_argument("--chromium", required=True, type=Path)
    parser.add_argument("--screenshot", type=Path)
    args = parser.parse_args()
    check(args.url.rstrip("/"), args.chromium, args.screenshot)
    print("Both patrol tiers display selectable markers, show the selected area, and honor the legend toggle.")

