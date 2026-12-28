"""Single orchestration entrypoint shared by Streamlit and CLI runs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from config import PipelineSettings
from performance import StageRecorder
from slack_integration import notify as slack_notify
from slack_integration.messages import LIVE as SLACK_LIVE

from .ingest import load_inputs
from .model import run_model_stage
from .screen import run_screen_stage
from .validate import record_run


@dataclass(frozen=True)
class RunSettings:
    """User-selected inputs for one complete pipeline execution."""
    pipeline: PipelineSettings
    output_directory: Path
    mode: str = "synthetic"
    past_date: str = "2023-01-01"
    current_date: str = "2026-01-01"
    selected_current_date: str | None = None
    same_season: bool = False
    dndvi: float = -0.15
    dndbi: float = 0.10
    robust_mad: bool = False
    medium_threshold: float = 40.0
    high_threshold: float = 70.0
    samples: int = 5_000
    transition_years: int = 2
    include_osm_roads: bool = True
    precomputed_directory: Path | None = None
    reuse_live_input: bool = False


@dataclass
class RunArtifacts:
    """Concrete input, screening, model, and provenance outputs from a run."""
    bundle: Any
    screening: Any
    model: Any
    vectors: tuple[Path, Path]
    hansen_comparison: dict[str, Any]
    output_directory: Path
    run_config_path: Path
    run_manifest_path: Path


def screening_dates(first: str, second: str, *, selected_second: str | None = None,
                    same_season: bool = False) -> tuple[date, date]:
    """Validate selected dates and return the dates used for screening."""
    past, current = date.fromisoformat(first), date.fromisoformat(second)
    selected = date.fromisoformat(selected_second) if selected_second is not None else current
    if selected <= past or current <= past:
        raise ValueError("Choose a second screening date later than the first.")
    if same_season:
        try:
            current = current.replace(month=past.month, day=past.day)
        except ValueError:
            current = current.replace(month=2, day=28)
        if current <= past:
            raise ValueError("Match seasons must produce a second screening date later than the first. "
                             "Turn off Match seasons to compare dates in the same year.")
    return past, current


def _execute_pipeline(settings: RunSettings) -> RunArtifacts:
    """Execute ingestion → screening → model → metadata and return artifacts."""
    past, current = screening_dates(settings.past_date, settings.current_date,
                                    selected_second=settings.selected_current_date,
                                    same_season=settings.same_season)
    output = Path(settings.output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    bundle = load_inputs(settings.mode, output, settings.pipeline, past, current,
                         same_season=settings.same_season,
                         precomputed_directory=settings.precomputed_directory,
                         reuse_live_input=settings.reuse_live_input)
    model_output = output / "model"
    screening, vectors, hansen = run_screen_stage(
        bundle, output / "screening", settings.dndvi, settings.dndbi,
        settings.robust_mad, past, current, mode=settings.mode,
    )
    model = run_model_stage(bundle, screening, model_output, settings.samples,
                            settings.transition_years, settings.include_osm_roads,
                            settings.past_date, settings.high_threshold)
    params = {
        "mode": settings.mode, "synthetic": settings.mode == "synthetic",
        "past_date": past.isoformat(), "current_date": current.isoformat(),
        "selected_current_date": settings.selected_current_date or settings.current_date,
        "same_season": settings.same_season, "dndvi": settings.dndvi, "dndbi": settings.dndbi,
        "robust_mad": settings.robust_mad,
        "effective_dndvi_threshold": screening.effective_dndvi_threshold,
        "effective_dndbi_threshold": screening.effective_dndbi_threshold,
        "medium_threshold": settings.medium_threshold, "high_threshold": settings.high_threshold,
        "scale_meters": settings.pipeline.scale_meters, "samples": settings.samples,
        "transition_years": settings.transition_years, "include_osm_roads": settings.include_osm_roads,
    }
    config_path, manifest_path = record_run(output, params, bundle, screening, settings.pipeline)
    return RunArtifacts(bundle, screening, model, vectors, hansen, output, config_path, manifest_path)


def run_pipeline(settings: RunSettings, progress=None) -> RunArtifacts:
    """Execute with stage timing even when a stage raises an exception."""
    past, current = screening_dates(settings.past_date, settings.current_date,
                                    selected_second=settings.selected_current_date, same_season=settings.same_season)
    period = (past.isoformat(), current.isoformat())
    recorder = StageRecorder(progress)
    output = Path(settings.output_directory).expanduser().resolve()
    slack_notify.started(output, SLACK_LIVE, mode=settings.mode,
                         period=period, scale=settings.pipeline.scale_meters)
    try:
        with recorder.record(output), recorder.stage("pipeline overhead"):
            result = _execute_pipeline(settings)
    except (Exception, KeyboardInterrupt) as exc:
        slack_notify.failed(output, SLACK_LIVE, recorder.failure_stage(exc),
                            event="cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                            period=period, synthetic=settings.mode == "synthetic")
        raise
    slack_notify.completed(output, SLACK_LIVE)
    return result
