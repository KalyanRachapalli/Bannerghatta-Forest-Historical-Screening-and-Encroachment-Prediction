"""Offline integration check for season matching and Slack run events."""
from datetime import date
from unittest.mock import Mock

import pytest

from config import PipelineSettings
from core import pipeline
from slack_integration.config import Destination, Settings


def test_queue_failure_preserves_analysis_result(tmp_path, monkeypatch):
    settings = Settings(active=True, destinations={"alerts": Destination("C000000001")},
                        outbox=tmp_path / "outbox.sqlite3")
    monkeypatch.setattr(pipeline.slack_notify, "load_settings", lambda: settings)
    queue = Mock(side_effect=OSError("outbox unavailable"))
    monkeypatch.setattr(pipeline.slack_notify, "Outbox", queue)
    analysis = Mock()
    monkeypatch.setattr(pipeline, "_execute_pipeline", analysis)
    run = pipeline.RunSettings(PipelineSettings(), tmp_path)

    assert pipeline.run_pipeline(run) is analysis.return_value
    analysis.assert_called_once_with(run)
    assert queue.call_count == 2  # Start and completion both attempted local delivery.


def test_slack_reports_the_dates_used_for_ingestion(tmp_path, monkeypatch):
    notifications = Mock()
    ingest = Mock(side_effect=OSError("offline input unavailable"))
    monkeypatch.setattr(pipeline, "slack_notify", notifications)
    monkeypatch.setattr(pipeline, "load_inputs", ingest)
    settings = pipeline.RunSettings(
        PipelineSettings(), tmp_path, mode="live", same_season=True,
        past_date="2024-02-29", current_date="2025-04-15",
    )

    with pytest.raises(OSError, match="offline input unavailable"):
        pipeline.run_pipeline(settings)

    assert ingest.call_args.args[3:5] == (date(2024, 2, 29), date(2025, 2, 28))
    period = ("2024-02-29", "2025-02-28")
    notifications.started.assert_called_once_with(
        tmp_path.resolve(), pipeline.SLACK_LIVE, mode="live", period=period,
        scale=settings.pipeline.scale_meters,
    )
    notifications.failed.assert_called_once()
    assert notifications.failed.call_args.kwargs["period"] == period
    notifications.completed.assert_not_called()
