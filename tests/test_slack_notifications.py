"""Slack Phase 2 contracts. The client is mocked throughout."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, time
from pathlib import Path
from unittest.mock import Mock

import pytest
from pyproj import Transformer

import forecast_pipeline
from core import live_worker
from forecast_data import write_json
from slack_integration import __main__ as cli
from slack_integration import notify
from slack_integration.client import DeliveryError, SlackClient
from slack_integration.config import Destination, Settings
from slack_integration.delivery import dry_run, work_once
from slack_integration.messages import (
    ARCHIVE,
    FIELD_CHECK,
    FORECAST,
    HISTORICAL_PATROL,
    LIVE,
    PATROL,
    render,
)
from slack_integration.outbox import Outbox

EXACT = (12.8123681, 77.6156478)
PRIVATE_PATH = "D:/private/source.tif"


def _json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _config(tmp_path, **kwargs):
    destinations = {purpose: Destination("C000000001") for purpose in ("alerts", "patrol", "errors")}
    return Settings(active=True, destinations=destinations, outbox=tmp_path / "outbox.sqlite3",
                    dashboard_url="https://forest.example/dashboard", **kwargs)


@pytest.fixture
def forecast(tmp_path):
    root = tmp_path / "forecast"
    root.mkdir()
    _json(root / FORECAST, {
        "inference": [2026, 2029], "provenance": "REAL",
        "stats": {"standing_forest_ha": 100.5, "high_risk_ha": 10.25, "high_priority_zones": 2},
        "annual_health": {"2026": {"reflectance": {"red": {"valid_fraction": 0.65}}}},
        "input_hashes": {PRIVATE_PATH: "private-hash"},
    })
    props = {"tier": "High Risk", "mean_probability": 0.31415, "nearest_road_distance_m": 8.57,
             "area_ha": 1.143, "latitude": EXACT[0], "longitude": EXACT[1], "description": PRIVATE_PATH, "zone_id": "tile_4821_1415"}
    feature = {"type": "Feature", "geometry": {"type": "Point", "coordinates": EXACT[::-1]}}
    _json(root / PATROL, {"features": [
        {**feature, "properties": {**props, "priority": 2}},
        {**feature, "properties": {**props, "priority": 1}},
        {**feature, "properties": {**props, "priority": 3, "tier": "Medium Risk"}},
    ]})
    return root


def _job(root, event="finished", artifact=FORECAST, **extra):
    return notify.job_for(event, {**notify.descriptor(root, artifact), **extra})


def test_forecast_payload_matches_recorded_fixture(forecast, tmp_path):
    packet = render(_job(forecast, seconds=12.5), _config(tmp_path))
    snapshot = json.loads((Path(__file__).parent / "fixtures/slack_forecast_payload.json").read_text(encoding="utf-8"))
    assert packet.message == snapshot
    assert PRIVATE_PATH not in json.dumps(packet.message)


def test_forecast_with_saved_holdout_metrics_has_no_missing_metrics_warning(forecast):
    (forecast / "model").mkdir()
    _json(forecast / "model/forecast_evaluation.json", {
        "provenance": "REAL",
        "cohorts": [{"models": {"multi_horizon_rf": {"pr_auc": 0.31}}}],
    })
    packet = render(_job(forecast), Settings())
    assert "Independent holdout metrics are unavailable." not in json.dumps(packet.message)


def test_coarse_digest_only_shares_grid_centres(forecast, tmp_path):
    packet = render(_job(forecast, "patrol"), _config(tmp_path, top_n=1))
    text = dry_run(packet, "patrol")
    assert PRIVATE_PATH not in text
    assert all(str(value) not in text for value in EXACT)
    gpx_kml = [item for item in packet.attachments if isinstance(item["content"], str)]
    files = [tmp_path / item["filename"] for item in gpx_kml]
    for path, item in zip(files, gpx_kml, strict=True):
        path.write_text(item["content"], encoding="utf-8")
    gpx, kml = (ET.parse(path).getroot() for path in files)
    (point,) = gpx.findall("{*}wpt")
    lon, lat = float(point.attrib["lon"]), float(point.attrib["lat"])
    (coordinates,) = kml.findall(".//{*}coordinates")
    assert coordinates.text == f'{point.attrib["lon"]},{point.attrib["lat"]},0'
    assert f'{point.attrib["lat"]}, {point.attrib["lon"]}' in text
    transform = Transformer.from_crs(4326, 32643, always_xy=True)
    raw_x, raw_y = transform.transform(EXACT[1], EXACT[0])
    x, y = transform.transform(lon, lat)
    assert abs(x - (int(raw_x // 1000) * 1000 + 500)) < 1
    assert abs(y - (int(raw_y // 1000) * 1000 + 500)) < 1
    assert "Patrol grid centre" in text
    assert "31%" in text and "Under 100 m" in text
    for private in ("8.57", "1.143", "31.415", "tile_4821_1415"):
        assert private not in text
    pdf = packet.attachments[2]
    assert pdf["filename"] == "patrol-brief-1km.pdf" and pdf["content"].startswith(b"%PDF-")


def test_coarse_top_n_merges_all_zones_in_a_cell(forecast, tmp_path):
    zones = json.loads((forecast / PATROL).read_bytes())
    best, second = [feature["properties"] for feature in zones["features"][:2][::-1]]
    later = {**best, "priority": 3, "area_ha": 2.14}
    forward = Transformer.from_crs(4326, 32643, always_xy=True)
    inverse = Transformer.from_crs(32643, 4326, always_xy=True)
    x, y = forward.transform(EXACT[1], EXACT[0])
    lon, lat = inverse.transform(x + 1000, y)
    next_cell = {**best, "priority": 4, "longitude": lon, "latitude": lat}
    _json(forecast / PATROL, {"features": [{"properties": props} for props in (next_cell, second, later, best)]})
    packet = render(_job(forecast, "patrol"), _config(tmp_path, top_n=2))
    table = next(block["text"]["text"] for block in packet.message["blocks"]
                 if block.get("text", {}).get("type") == "mrkdwn")
    rows = table.splitlines()[2:-1]
    assert len(rows) == 2
    assert rows[0].split()[:3] == ["1", "4.4", "31%"]
    assert rows[0].endswith("3 zones in this cell")
    assert rows[1].split()[0] == "4"
    for item, tag in zip(packet.attachments[:2], ("wpt", "Placemark"), strict=True):
        assert len(ET.fromstring(item["content"]).findall(f".//{{*}}{tag}")) == 2


def test_patrol_rank_only_excludes_coordinates_and_metrics(forecast):
    packet = render(_job(forecast, "patrol"), Settings(privacy="rank_only", dashboard_url="http://127.0.0.1:8766"))
    assert packet.attachments == []
    text = json.dumps(packet.message)
    assert "Priority" in text
    assert all(value not in text for value in ("Area (ha)", "31%", "Road band", "grid centre", "127.0.0.1", str(EXACT[0])))


def test_exact_coordinates_are_disabled_even_with_legacy_opt_in(forecast, monkeypatch):
    from slack_integration.config import load_settings

    monkeypatch.setenv("SLACK_COORDINATE_PRIVACY", "exact")
    monkeypatch.setenv("SLACK_ALLOW_EXACT", "1")
    with pytest.raises(ValueError, match="Exact locations are disabled"):
        load_settings(preview=True)
    job = _job(forecast, "patrol")
    with pytest.raises(ValueError, match="coarse or rank_only"):
        render(job, Settings(privacy="exact"))


@pytest.mark.parametrize("event", ["failed", "cancelled", "stalled"])
def test_failure_cards_use_allowlisted_stage_and_local_reference(forecast, tmp_path, event):
    job = _job(forecast, event, stage=PRIVATE_PATH, period=[2026, 2029], traceback=PRIVATE_PATH)
    text = json.dumps(render(job, _config(tmp_path)).message)
    assert "Stage  Analysis" in text
    assert "Local log reference" in text and job.run_id in text
    assert PRIVATE_PATH not in text
    assert ("timed out" if event == "stalled" else event) in text
    assert "Verify on the ground" in text


def test_archive_stats_are_read_from_period_summary(tmp_path):
    _json(tmp_path / ARCHIVE, {"start_year": 2021, "end_year": 2026, "conversion_ha": 1.25,
                              "polygons": 7, "provenance": "REAL"})
    packet = render(_job(tmp_path, artifact=ARCHIVE), Settings())
    text = json.dumps(packet.message)
    assert "Historical screening completed" in text
    assert "Candidate patches  7" in text
    assert "Tree-to-built candidates  1.25 ha" in text
    assert "Duration unavailable" in text
    assert "http" not in text


def test_historical_card_uses_geographic_holdout_and_safe_patrol_exports(tmp_path, monkeypatch):
    from slack_integration import messages

    _json(tmp_path / LIVE, {})
    _json(tmp_path / "run_config.json", {
        "actual_comparison_dates": {"first": "2018-02-01", "second": "2021-02-01"},
        "boundary": {"analysis_buffer_m": 5000, "wording": PRIVATE_PATH},
        "screening_summary": {"vegetation_loss_area_ha": 2.4, "new_built_up_polygons": 4},
    })
    (tmp_path / "model").mkdir()
    _json(tmp_path / "model/model_metrics.json", {"samples": 488, "holdout": {"roc_auc": 0.634},
          "spatial_cv": {"roc_auc": {"mean": 0.99}}, "private_metadata": PRIVATE_PATH})
    _json(tmp_path / HISTORICAL_PATROL, {"features": [{
        "properties": {"mean_rank": 91.7, "area_ha": 2, "description": PRIVATE_PATH},
        "geometry": {"type": "Point", "coordinates": EXACT[::-1]},
    }]})
    text = json.dumps(render(_job(tmp_path, artifact=LIVE), Settings()).message)
    for value in ("Potential vegetation loss", "Potential built-up change patches", "Model samples  488",
                  "Spatial holdout ROC-AUC (screening labels)  0.634", "low-confidence leads",
                  "5 km analysis buffer (proxy)", FIELD_CHECK):
        assert value in text
    assert "0.99" not in text and PRIVATE_PATH not in text
    spy = Mock(wraps=messages._patrol_brief)
    monkeypatch.setattr(messages, "_patrol_brief", spy)
    packet = render(_job(tmp_path, "patrol", LIVE), Settings())
    text = dry_run(packet, "patrol")
    assert "Relative susceptibility rank" in text and "P91.7" in text
    for value in (*map(str, EXACT), PRIVATE_PATH):
        assert value not in text and value not in repr(spy.call_args)
    assert [item["filename"] for item in packet.attachments] == [
        "patrol-1km.gpx", "patrol-1km.kml", "patrol-brief-1km.pdf",
    ]


def test_dry_run_uses_no_client_or_queue(forecast, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli, "load_settings", lambda **_: _config(tmp_path))
    client = Mock(side_effect=AssertionError("dry run may never create a client"))
    monkeypatch.setattr(cli, "SlackClient", client)
    assert cli.main(["notify", str(forecast), "--dry-run", "--patrol-only"]) == 0
    assert json.loads(capsys.readouterr().out)["purpose"] == "patrol"
    assert not (tmp_path / "outbox.sqlite3").exists()
    client.assert_not_called()


def test_forecast_publication_delivery_and_upload_retry(forecast, tmp_path, monkeypatch):
    settings = _config(tmp_path)
    monkeypatch.setattr(notify, "load_settings", lambda: settings)
    monkeypatch.setattr(notify, "time", lambda: 100)
    path = forecast / FORECAST
    manifest = json.loads(path.read_bytes())
    path.unlink()
    with pytest.raises(ValueError, match="Out of range"):
        write_json(path, {"invalid": float("nan")})
    assert not settings.outbox.exists()
    write_json(path, manifest)
    write_json(path, manifest)
    queue = Outbox(settings.outbox)
    client = Mock()
    client.post.side_effect = ["10.000001", "11.000001"]
    client.upload.return_value = {"patrol-1km.gpx": "https://files.slack.com/files-pri/test/download/patrol-1km.gpx"}
    client.update.side_effect = [DeliveryError("rate limited", retry_after=3), None]

    def render_packet(job):
        return render(job, settings)

    assert work_once(settings, queue, render_packet, client, clock=lambda: 100)
    assert work_once(settings, queue, render_packet, client, clock=lambda: 101)
    assert not work_once(settings, queue, render_packet, client, clock=lambda: 103)
    assert work_once(settings, queue, render_packet, client, clock=lambda: 104)
    assert not work_once(settings, queue, render_packet, client, clock=lambda: 105)
    assert client.post.call_count == 2
    assert client.post.call_args.args[-1] == "10.000001"
    client.upload.assert_called_once()
    card = client.update.call_args.args[1]
    assert card["blocks"][-1]["elements"][0]["text"]["text"] == "Download GPX"


def test_forecast_cli_queues_stage_failure_and_cancellation(tmp_path, monkeypatch):
    settings = _config(tmp_path)
    monkeypatch.setattr(notify, "load_settings", lambda: settings)
    monkeypatch.setattr(notify, "time", lambda: 100)
    for event, error in [("failed", ValueError(PRIVATE_PATH)), ("cancelled", KeyboardInterrupt())]:
        output = tmp_path / event
        monkeypatch.setattr("sys.argv", ["forecast_pipeline.py", "--mode", "synthetic", "--output", str(output)])
        monkeypatch.setattr(forecast_pipeline, "generate_demo", Mock(side_effect=error))
        with pytest.raises((SystemExit, KeyboardInterrupt)):
            forecast_pipeline.main()
        queue = Outbox(settings.outbox)
        start = queue.claim(100)
        assert start is not None and start.event == "started"
        assert "Synthetic demonstration" in render(start, settings).message["text"]
        queue.finish(start, "sent")
        job = queue.claim(100)
        assert job is not None and job.event == event
        assert "Data acquisition" in json.dumps(render(job, settings).message)
        assert PRIVATE_PATH not in json.dumps(job.payload)
        queue.finish(job, "sent")


def test_worker_watchdog_enqueues_stall_with_last_stage(tmp_path, monkeypatch):
    settings = _config(tmp_path)
    monkeypatch.setattr(notify, "load_settings", lambda: settings)
    monkeypatch.setattr("slack_integration.live_runs.load_settings", lambda: settings)
    monkeypatch.setattr("slack_integration.live_runs.time", lambda: 100)
    monkeypatch.setattr("slack_integration.live_runs._identity", lambda _pid: 10.0)
    monkeypatch.setattr(live_worker.faulthandler, "dump_traceback_later", Mock())
    monkeypatch.setattr(live_worker.faulthandler, "dump_traceback", Mock())
    output = tmp_path / "live"
    output.mkdir()
    _json(output / "run_timings.json", {"current_stage": "tile export", "path": PRIVATE_PATH})

    def fire_now(_delay, callback):
        watchdog = Mock()
        watchdog.start.side_effect = callback
        return watchdog

    monkeypatch.setattr(live_worker, "Timer", fire_now)
    monkeypatch.setattr(live_worker.os, "_exit", Mock(side_effect=SystemExit(124)))
    with pytest.raises(SystemExit) as exc:
        live_worker.main(output)
    assert exc.value.code == 124
    job = Outbox(settings.outbox).claim(100)
    assert job is not None and job.event == "stalled"
    payload = json.dumps(render(job, settings).message)
    assert "Satellite tile export" in payload
    assert PRIVATE_PATH not in payload


def test_quiet_hours_defer_delivery(forecast, tmp_path):
    settings = _config(tmp_path, quiet_hours=(time(22), time(7)))
    during = datetime(2026, 12, 6, 22, 30, tzinfo=UTC).timestamp()
    morning = datetime(2026, 12, 7, 7, tzinfo=UTC).timestamp()
    queue = Outbox(settings.outbox)
    job = _job(forecast)
    assert queue.enqueue(job.run_id, job.event, job.purpose, job.payload, now=during, due=morning)
    client = Mock()
    client.post.return_value = "10.000001"

    def render_packet(job):
        return render(job, settings)

    assert not work_once(settings, queue, render_packet, client, clock=lambda: during)
    client.post.assert_not_called()
    assert work_once(settings, queue, render_packet, client, clock=lambda: morning)


def test_upload_uses_only_private_slack_download_urls(monkeypatch):
    client = SlackClient(Settings())
    api = Mock(return_value={"files": [
        {"name": "patrol-1km.kml", "permalink_public": "https://slack-files.com/example"},
        {"name": "patrol-1km.gpx", "url_private_download": "https://files.slack.com/files-pri/test/download/file.gpx"},
        {"name": "patrol-1km.kml", "permalink": "https://slack.com.evil.invalid/files/test"},
    ]})
    monkeypatch.setattr(client, "_api", api)
    result = client.upload(Destination("C000000001"),
                           [{"filename": "patrol-1km.kml"}, {"filename": "patrol-1km.gpx"}], "10.000001")
    assert list(result) == ["patrol-1km.gpx"]
    assert api.call_args.args == ("files_upload_v2",)
    assert api.call_args.kwargs["request_file_info"] is False
