"""Check in-place forecast raster switching against a saved real run."""

import argparse
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright


def is_probability(url):
    parts = urlsplit(url)
    return parts.path.endswith("/raster/probability") and parse_qs(parts.query).get("threshold") == ["0.01"]


def check(url, chromium):
    rank = "Forecast risk rank"
    probability = "Three-year scenario probability"
    uncertainty = "Forecast rank × uncertainty"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(chromium))
        page = browser.new_page()
        page.route("https://**/*", lambda route: route.abort("blockedbyclient"))
        page.goto(url + "/?workflow=forecast&start=2026&end=2029#forecast")
        picker = page.get_by_role("combobox", name="Raster layer")
        status = page.locator(".map-status")
        expect(page.get_by_alt_text(rank, exact=True)).to_be_visible()

        # An input event alone should begin the switch. Holding the response exposes slow requests.
        held = []
        page.route("**/raster/probability?*", lambda route: held.append(route), times=1)
        with page.expect_request(lambda request: is_probability(request.url)):
            picker.evaluate("(select) => {select.value = 'probability'; "
                            "select.dispatchEvent(new Event('input', {bubbles: true}));}")
        expect(status).to_contain_text(f"Opening {probability}")
        expect(page.get_by_alt_text(rank, exact=True)).to_be_visible()

        # A further selection must cancel the earlier request and render the latest choice.
        with page.expect_event("requestfailed", predicate=lambda request: is_probability(request.url)):
            picker.select_option("forecast-bivariate")
        expect(page.get_by_alt_text(uncertainty, exact=True)).to_be_visible()
        expect(page.get_by_alt_text(rank, exact=True)).to_have_count(0)

        def invalid_raster(route):
            route.fulfill(status=200, headers={"Content-Type": "image/png", "X-Map-Bounds": "[[12,77],[13,78]]"},
                          body=b"invalid raster data")

        page.route("**/raster/probability?*", invalid_raster, times=1)
        picker.select_option("probability")
        expect(status).to_contain_text(f"Could not open {probability}")
        expect(page.get_by_alt_text(uncertainty, exact=True)).to_be_visible()
        expect(page.get_by_alt_text(probability, exact=True)).to_have_count(0)

        retry = page.get_by_role("button", name="Retry raster")
        with page.expect_response(lambda response: response.ok and is_probability(response.url)):
            retry.click()
        image = page.get_by_alt_text(probability, exact=True)
        expect(image).to_be_visible()
        assert image.evaluate("(image) => image.complete && image.naturalWidth > 0")
        expect(retry).to_be_hidden()
        expect(status).to_have_text("")
        expect(page.get_by_role("slider", name="Display probability", exact=False)).to_have_count(0)
        picker.select_option("")
        expect(page.locator("img.bm-pixel-raster")).to_have_count(0)
        picker.select_option("forecast-rank")
        expect(page.get_by_alt_text(rank, exact=True)).to_be_visible()
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8766")
    parser.add_argument("--chromium", required=True, type=Path)
    args = parser.parse_args()
    check(args.url.rstrip("/"), args.chromium)
    print("Forecast switching passed without reload, including slow responses, cancellation, retry and vectors only.")

