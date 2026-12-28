"""Exercise the year picker against the running viewer with saved artifacts."""

import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


def check(url, chromium):
    with urlopen(url + "/api/runs", timeout=15) as response:
        runs = json.load(response)["runs"]
    historical = [
        (tuple(str(date)[:4] for date in run["period"]), run["id"])
        for run in runs
        if run["archive_screening"] and run["provenance"] == "REAL"
    ]
    forecast = next(run for run in runs if run["kind"] == "forecast" and run["provenance"] == "REAL")
    ordered = sorted({pair for pair, _ in historical})
    first, last = ordered[0][0], ordered[-1][0]
    earliest_end = min(end for start, end in ordered if start == first)
    latest_end = max(end for start, end in ordered if start == last)
    assert first < earliest_end <= last < latest_end, "Use saved historical runs with two available start years."
    pair = (first, earliest_end)
    historical_id = next(run_id for years, run_id in historical if years == pair)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(chromium))
        context = browser.new_context(viewport={"width": 1280, "height": 900})
        context.route("https://**/*", lambda route: route.abort("blockedbyclient"))
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(error.stack))
        page.on("response", lambda response: errors.append(f"{response.status} {response.url}")
                if response.url.startswith(url + "/") and response.status >= 400 else None)
        page.goto(url + "/#overview")
        start = page.get_by_label("Start year", exact=True)
        end = page.get_by_label("End year", exact=True)
        panel = page.get_by_role("region", name="Analysis years")
        expect(panel.locator("select")).to_have_count(2)
        expect(page.get_by_label("Saved run", exact=True)).to_have_count(0)

        start.select_option(first)
        with page.expect_response(lambda response: response.url == f"{url}/api/runs/{historical_id}" and response.ok):
            end.select_option(earliest_end)
        assert all(int(option) > int(first) for option in end.locator("option").all_text_contents())
        start.select_option(last)
        expect(start).to_have_value(last)
        expect(end).to_have_value(min(end_year for start_year, end_year in ordered if start_year == last))
        expect(page.locator("#source-status")).to_contain_text("End year changed")

        page.goto(f"{url}/?workflow=historical&start={first}&end={earliest_end}#overview")
        page.reload()
        expect(start).to_have_value(first)
        expect(end).to_have_value(earliest_end)
        for section in ("historical", "spectral", "forecast", "patrol", "insights", "validation",
                        "method", "runs", "downloads", "overview"):
            page.locator(f"nav a[href='#{section}']").click()
            expect(page.locator(f"nav a[href='#{section}']")).to_have_attribute("aria-current", "page")
            if section == "validation":
                expect(panel).to_be_hidden()
                expect(page.get_by_text("Held-out ROC-AUC", exact=True)).to_be_visible()
                continue
            expect(panel.locator("select")).to_have_count(2)
            if section in {"historical", "spectral"}:
                expect(start).to_have_value(first)
                expect(end).to_have_value(earliest_end)
            else:
                a, b = map(str, forecast["period"])
                expect(start).to_have_value(a)
                expect(page.get_by_label("Forecast year", exact=True)).to_have_value(b)

        page.locator("nav a[href='#historical']").click()
        expect(start).to_have_value(first)
        expect(end).to_have_value(earliest_end)
        assert parse_qs(urlsplit(page.url).query)["end"] == [earliest_end]
        page.set_viewport_size({"width": 390, "height": 844})
        first_box, last_box = start.bounding_box(), end.bounding_box()
        assert first_box is not None and last_box is not None
        assert abs(first_box["y"] - last_box["y"]) < 1
        assert first_box["x"] + first_box["width"] < last_box["x"]
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8766")
    parser.add_argument("--chromium", required=True, type=Path)
    args = parser.parse_args()
    check(args.url.rstrip("/"), args.chromium)
    print("Year picker passed on all ten dashboard pages.")
