"""Regenerate and audit every Slack message and attachment without delivery."""
from __future__ import annotations

import base64
import json
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from pyproj import Transformer

from slack_integration.__main__ import main
from slack_integration.config import PURPOSES

FIXTURES = Path(__file__).parent / "fixtures" / "slack"
CASES = {
    "forecast_completion": ("forecast", "finished", None),
    "historical_completion": ("historical", "finished", None),
    "failure": ("forecast", "failed", "ingest"),
    "cancellation": ("forecast", "cancelled", "tile export"),
    "timeout": ("forecast", "stalled", "tile export"),
    "unexpected": ("forecast", "unexpected", None),
    "stopped": ("forecast", "stopped", "tile export"),
    "patrol_coarse": ("synthetic_patrol", "patrol", None),
    "patrol_rank_only": ("synthetic_patrol", "patrol", None),
    "no_dashboard": ("forecast", "finished", None),
}
PRIVATE = re.compile(
    r"(?<![A-Z0-9])[A-Z]:[\\/]|/(?:home|Users)(?:/|\\)|127\.0\.0\.1|localhost|Traceback|File \"|"
    r"xox[a-z]-|xapp-|hooks\.slack\.com|\{\s*\"[^\"]+\"\s*:", re.IGNORECASE,
)
NUMBERS = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def _json(path):
    return json.loads(path.read_bytes())


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _check_patrol(projection, mode, packet, text):
    props = [item["properties"] for item in _json(projection / "forecast_patrol_zones.geojson")["features"]]
    allowed = {str(zone["priority"]) for zone in props}
    allowed |= {f"{zone['area_ha']:.1f}" for zone in props}
    allowed |= {f"{zone['mean_probability']:.0%}".removesuffix("%") for zone in props}
    points = {(str(zone["latitude"]), str(zone["longitude"])) for zone in props}
    assert not any(value in text for point in points for value in point)
    if mode == "rank_only":
        assert not packet["attachments"] and "Road band" not in text and "Area (ha)" not in text
        return allowed
    forward = Transformer.from_crs(4326, 32643, always_xy=True)
    inverse = Transformer.from_crs(32643, 4326, always_xy=True)
    if mode == "coarse":
        groups = defaultdict(list)
        for zone in props:
            x, y = forward.transform(zone["longitude"], zone["latitude"])
            groups[(int(x // 1000), int(y // 1000))].append(zone)
        points = set()
        for (x, y), zones in groups.items():
            lon, lat = inverse.transform(x * 1000 + 500, y * 1000 + 500)
            points.add((f"{lat:.6f}", f"{lon:.6f}"))
            allowed.update({str(len(zones)), f"{sum(zone['area_ha'] for zone in zones):.1f}"})
    gpx, kml = (ET.fromstring(item["content"]) for item in packet["attachments"])
    gpx_points = {(point.get("lat"), point.get("lon")) for point in gpx.findall("{*}wpt")}
    kml_points = {(coords[1], coords[0]) for point in kml.findall(".//{*}coordinates")
                  if (coords := point.text.split(","))}
    assert gpx_points == kml_points == points
    assert not any(tag in text for tag in ("zone_id", "<description", "ExtendedData"))
    assert all(str(zone["nearest_road_distance_m"]) not in text for zone in props)
    allowed.update(value for point in points for value in point)
    return allowed | {"1", "100", "500"}


def _allowed_numbers(projection, event, source_name):
    if source_name == "historical":
        source = _json(projection / "period_summary.json")
        return {str(source["start_year"]), str(source["end_year"]), f"{source['conversion_ha']:,.2f}",
                f"{source['polygons']:,}", f"{source['paired_land_cover_ha']:,.1f}"}
    source = _json(projection / "forecast_manifest.json")
    values = {str(year) for year in source["inference"]}
    if event == "finished":
        stats = source["stats"]
        timing = _json(projection / "stage_timings.json")
        values.update({f"{stats['standing_forest_ha']:,.1f}", f"{stats['high_risk_ha']:,.1f}",
                       f"{stats['high_priority_zones']:,}", f"{sum(row['seconds'] for row in timing):,.1f}"})
    return values


def test_audit_every_dry_run_snapshot(monkeypatch, capsys):
    assert {file.stem for file in FIXTURES.glob("*.json")} == set(CASES)
    monkeypatch.setenv("SLACK_ENABLED", "0")
    monkeypatch.setenv("SLACK_TIMEZONE", "UTC")
    monkeypatch.setenv("SLACK_TOP_N", "10")
    monkeypatch.setenv("SLACK_QUIET_HOURS", "")
    for purpose in PURPOSES:
        for key in ("CHANNEL", "WEBHOOK_URL"):
            monkeypatch.setenv(f"SLACK_{purpose.upper()}_{key}", "")
    for name, (source_name, event, stage) in CASES.items():
        mode = name.removeprefix("patrol_") if event == "patrol" else "coarse"
        monkeypatch.setenv("SLACK_COORDINATE_PRIVACY", mode)
        url = "http://127.0.0.1:8766" if name == "no_dashboard" else "https://forest.example/dashboard"
        monkeypatch.setenv("SLACK_DASHBOARD_BASE_URL", url)
        projection = FIXTURES / "source" / source_name
        args = ["notify", str(projection), "--dry-run", "--event", event]
        assert main(args + (["--stage", stage] if stage else [])) == 0
        packet = json.loads(capsys.readouterr().out)
        if mode == "coarse" and event == "patrol":
            pdf = packet["attachments"].pop()
            assert pdf["filename"] == "patrol-brief-1km.pdf"
            assert pdf["encoding"] == "base64" and base64.b64decode(pdf["content"]).startswith(b"%PDF-")
        assert packet == _json(FIXTURES / f"{name}.json"), name
        all_text = "\n".join(_strings(packet))
        assert PRIVATE.search(all_text) is None, name
        body = "\n".join(text for text in _strings(packet["message"]) if not text.startswith("https://"))
        allowed = _allowed_numbers(projection, event, source_name)
        if event == "patrol":
            allowed |= _check_patrol(projection, mode, packet, all_text)
        assert set(NUMBERS.findall(body)) <= allowed, name
        if source_name != "historical":
            assert "Forecast scenario estimate. Verify on the ground." in body
            assert "Model validation is unavailable." in body
        if name == "no_dashboard":
            assert all(block["type"] != "actions" for block in packet["message"]["blocks"])
