"""Exercises incomplete runs and the restricted HTTP contract without altering caches."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB))

from catalog import Catalog
from serve_ui import Handler, ThreadingHTTPServer


class TestIncompleteRuns(unittest.TestCase):
    def setUp(self):
        generated = WEB / "generated"
        generated.mkdir(exist_ok=True)
        workspace = tempfile.TemporaryDirectory(dir=generated)
        self.addCleanup(workspace.cleanup)
        root = Path(workspace.name)
        incomplete = root / "valid-marker"
        incomplete.mkdir()
        model = incomplete / "model"
        model.mkdir()
        (model / "model_metrics.json").write_text("{}", encoding="utf-8")
        (model / "feature_importance.json").write_text("{broken", encoding="utf-8")
        (incomplete / "run_config.json").write_text(json.dumps({
            "actual_comparison_dates": {"first": "2024-01-01", "second": "2026-02-01"},
            "pipeline_schema_version": "2.6", "mode": "live", "gee_project_id": "private",
            "input_bundle_directory": "C:/private/input", "credential": "private",
        }), encoding="utf-8")
        broken = root / "broken-marker"
        broken.mkdir()
        (broken / "run_config.json").write_text("[]", encoding="utf-8")
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.catalog = Catalog((root,))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}/api/runs"

    def get(self, url):
        with urlopen(url, timeout=6) as response:
            return json.load(response)

    def test_empty_and_malformed_artifacts(self):
        catalog = self.get(self.url)
        self.assertEqual(len(catalog["runs"]), 1)
        self.assertEqual(catalog["skipped"], 1)
        run_url = f'{self.url}/{catalog["runs"][0]["id"]}'
        self.assertEqual(self.get(run_url)["layers"], {})
        reports = self.get(run_url + "/reports?name=importance&name=metrics")
        self.assertEqual(reports["reports"], {"metrics": {}})
        self.assertEqual(reports["errors"], ["model/feature_importance.json"])
        with self.assertRaises(HTTPError) as exc:
            self.get(run_url + "/raster/rank")
        self.assertEqual(exc.exception.code, 404)
        exc.exception.close()

    def test_runtime_metadata_removes_private_values(self):
        catalog = self.get(self.url)
        run_url = f'{self.url}/{catalog["runs"][0]["id"]}'
        for url, key in ((run_url, "config"), (run_url + "/download?file=run_config.json", None)):
            reply = self.get(url)
            metadata = reply[key] if key else reply
            for field in ("gee_project_id", "input_bundle_directory", "credential"):
                self.assertNotIn(field, metadata)


if __name__ == "__main__":
    unittest.main()
