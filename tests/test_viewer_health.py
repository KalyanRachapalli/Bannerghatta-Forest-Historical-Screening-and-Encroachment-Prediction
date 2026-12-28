"""Exercise the local HTTP contract without launching a viewer process or analysis."""
from __future__ import annotations

import json
from datetime import datetime
from http.server import ThreadingHTTPServer
from threading import Thread
from unittest.mock import Mock
from urllib.request import urlopen

from web_ui.catalog import Run
from web_ui.serve_ui import Handler, viewer_identity


def test_viewer_reports_health_and_redacts_evaluation(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    run = Run(root, "forecast", "Fixture", "REAL", (2026, 2029))
    manifest = {"schema": "fixture", "cache_key": "same", "provenance": "REAL"}
    (root / "model").mkdir()
    paths = ("D:/private/first", r"D:\private\second", "/home/private/third", "/Users/name/fourth", r"\\pc\data\fifth")
    report = {**manifest, "input_hashes": dict.fromkeys(paths, "private"), "cohorts": [{"positives": 15}]}
    (root / "forecast_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "model/forecast_evaluation.json").write_text(json.dumps(report), encoding="utf-8")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.catalog = Mock()
        server.catalog.discover.return_value = ([run], [])
        server.identity = viewer_identity()
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"

        def get(path):
            with urlopen(base + path, timeout=5) as response:
                return response.read().decode("utf-8")

        try:
            monkeypatch.setenv("SLACK_ENABLED", "0")
            health = json.loads(get("/api/health"))
            assert set(health) == {"commit", "started_at", "slack"}
            assert all(c in "abcdef0123456789" for c in health["commit"])
            assert datetime.fromisoformat(health["started_at"]).utcoffset().total_seconds() == 0
            assert health["slack"] == "disabled"
            server.catalog.discover.assert_not_called()

            monkeypatch.setenv("SLACK_ENABLED", "1")
            monkeypatch.setenv("SLACK_ALERTS_CHANNEL", "invalid")
            assert json.loads(get("/api/health"))["slack"] == "error"
            monkeypatch.setenv("SLACK_ALERTS_CHANNEL", "C000000001")
            monkeypatch.setenv("SLACK_BOT_TOKEN", "xox" + "b-" + "fake-fixture")
            assert json.loads(get("/api/health"))["slack"] == "enabled"

            response = get(f"/api/runs/{run.id}/reports?name=evaluation")
            actual = json.loads(response)["reports"]["evaluation"]
            assert actual["input_hashes"] == {}
            assert actual["cohorts"] == report["cohorts"]
            assert "D:/" not in response and "D:\\" not in response
        finally:
            server.shutdown()
            thread.join(timeout=5)
