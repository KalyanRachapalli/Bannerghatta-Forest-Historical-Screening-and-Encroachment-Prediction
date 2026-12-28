"""Streamlit dashboard for satellite-based forest change screening and susceptibility mapping."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.warp import transform as transform_coords

from atomic_io import atomic_path
from config import (
    CACHE_DIR,
    DATASET_VERSION_KEY,
    DEFAULT_DNDBI_THRESHOLD,
    DEFAULT_DNDVI_THRESHOLD,
    DEFAULT_HIGH_RISK_PERCENT,
    DEFAULT_MEDIUM_RISK_PERCENT,
    DEFAULT_TOTAL_SAMPLES,
    PIPELINE_SCHEMA_VERSION,
    PipelineSettings,
)
from core import RunSettings, run_pipeline
from core.pipeline import screening_dates
from field_exports import (
    patrol_brief_pdf,
    study_boundary,
    zones_to_gpx,
    zones_to_kml,
)
from forecast_ui import TAB_NAMES as FORECAST_TABS
from forecast_ui import render_forecast_tabs, render_local_workspace
from gee_pipeline import EarthEngineSetupError, seasonal_offset_days
from map_ui import WEB_CRS, leaflet_bounds, map_raster, render_maps
from model_reporting import WEAK_RANK_WARNING, spatial_comparison_rows, weak_spatial_rank
from run_metadata import (
    add_csv_provenance,
    csv_provenance_comment,
    tag_run_artifact,
    update_validation_status,
)
from screening import load_screening_artifacts, run_screening, save_screening_artifacts
from slack_integration.live_runs import LiveRun
from synthetic_data import (
    ArtifactBundle,
    artifact_bundle,
)
from validation_report import summarize_validation
from validation_sampling import create_validation_sample

LOGGER = logging.getLogger(__name__)
APP_TITLE = "Satellite-Based Forest Encroachment Screening & Relative Susceptibility Rank Mapping for Bannerghatta National Park"
SYNTHETIC_BANNER = "SYNTHETIC DATA — this offline demonstration is illustrative and is not an observation or finding about Bannerghatta."
DISCLAIMER = (
    "This is a satellite-based screening and susceptibility aid. Detected changes include vegetation loss from fire, "
    "drought, seasonal leaf-drop, and quarrying, and are not confirmed encroachment. Results must be verified "
    "through ground truthing or official survey before any enforcement action. The 5 km boundary is an analytical "
    "ESZ proxy and not the legally notified MoEFCC ESZ."
)


def _annual_review_chip(path: Path, longitude: float, latitude: float) -> np.ndarray | None:
    """Read a 64-pixel false-colour annual composite chip around one review point."""
    if not path.is_file():
        return None
    with rasterio.open(path) as source:
        xs, ys = transform_coords("EPSG:4326", source.crs, [longitude], [latitude])
        row, col = source.index(xs[0], ys[0])
        row0, col0 = max(0, row - 32), max(0, col - 32)
        row1, col1 = min(source.height, row + 32), min(source.width, col + 32)
        if row0 >= row1 or col0 >= col1:
            return None
        from rasterio.windows import Window
        chip = source.read((2, 1, 3), window=Window(col0, row0, col1 - col0, row1 - row0)).transpose(1, 2, 0)
        nodata = source.nodata if source.nodata is not None else -9999.0
    valid = np.all(np.isfinite(chip) & (chip != nodata), axis=2)
    if not valid.any():
        return None
    display = np.zeros(chip.shape, dtype="float32")
    for band in range(3):
        values = chip[:, :, band][valid]
        low, high = np.percentile(values, (2, 98))
        if high > low:
            display[:, :, band] = np.clip((chip[:, :, band] - low) / (high - low), 0, 1)
    return (display * 255).astype("uint8")


def _polygon_ndvi_series(geometry: Any, annual_directory: Path) -> pd.DataFrame:
    """Compute per-year mean NDVI inside one polygon from aligned annual rasters."""
    records = []
    from rasterio.features import geometry_mask as make_geometry_mask
    for path in sorted(Path(annual_directory).glob("annual_*.tif")):
        try:
            year = int(path.stem.split("_")[-1])
        except ValueError:
            continue
        with rasterio.open(path) as source:
            projected = gpd.GeoSeries([geometry], crs="EPSG:4326").to_crs(source.crs).iloc[0]
            inside = make_geometry_mask([projected], out_shape=(source.height, source.width),
                                        transform=source.transform, invert=True)
            red, nir = source.read(1), source.read(2)
            nodata = source.nodata if source.nodata is not None else -9999.0
        valid = inside & np.isfinite(red) & np.isfinite(nir) & (red != nodata) & (nir != nodata) & (np.abs(red + nir) > 1e-6)
        if valid.any():
            ndvi = (nir[valid] - red[valid]) / (nir[valid] + red[valid])
            records.append({"year": year, "mean_ndvi": float(np.mean(ndvi)), "valid_pixels": int(valid.sum())})
    return pd.DataFrame(records)


def _parameter_hash(parameters: dict[str, Any]) -> str:
    """Produce a stable key for all upstream inputs that require a new model run."""
    # Invalidate prior bundles when the artifact/model pipeline changes while
    # preserving stable cache reuse for runs on the same implementation.
    cache_parameters = {key: value for key, value in parameters.items() if key != "medium_threshold"}
    official_path = parameters.get("official_esz_path")
    if official_path and Path(official_path).is_file():
        cache_parameters["official_esz_sha256"] = hashlib.sha256(Path(official_path).read_bytes()).hexdigest()
    text = f"pipeline-{PIPELINE_SCHEMA_VERSION}:{DATASET_VERSION_KEY}:" + json.dumps(cache_parameters, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _analysis_boundary_rows(boundaries: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Select the official ESZ mask when supplied, otherwise the 5 km proxy."""
    if "name" not in boundaries:
        return boundaries.iloc[0:0]
    official = boundaries.loc[boundaries["name"] == "official_esz_boundary"]
    if not official.empty:
        return official
    return boundaries.loc[boundaries["name"] == "analytical_buffer_5km"]


def _pipeline_paths(run_directory: Path) -> tuple[Path, Path, Path]:
    """Return result paths written by the shared core pipeline."""
    model_directory = run_directory / "model"
    return model_directory, model_directory / "change_susceptibility.tif", model_directory / "model_metrics.json"


def _required_run_artifacts(run_directory: Path) -> tuple[Path, ...]:
    """List artifacts required before the app can render a completed core run."""
    bundle = artifact_bundle(Path(run_directory) / "input")
    screening_directory = Path(run_directory) / "screening"
    model_directory, probability_path, metrics_path = _pipeline_paths(Path(run_directory))
    return (
        bundle.stack_path, bundle.boundaries_path, bundle.roads_path, bundle.rainfall_path,
        screening_directory / "screening_arrays.npz",
        screening_directory / "vegetation_loss.geojson",
        screening_directory / "new_built_up.geojson",
        model_directory / "high_susceptibility_zones.geojson",
        model_directory / "feature_importance.json",
        model_directory / "random_forest.joblib",
        model_directory / "model_artifact_metadata.json",
        model_directory / "susceptibility_uncertainty.tif",
        model_directory / "rank_uncertainty_bivariate.tif",
        metrics_path, probability_path,
        Path(run_directory) / "run_config.json", Path(run_directory) / "run_manifest.json",
    )


class LiveDownloadRequired(ValueError):
    """The selected live analysis requires permission to download imagery."""


def _run_settings(parameters: dict[str, Any], project: str, directory: Path) -> RunSettings:
    official_esz = parameters.get("official_esz_path")
    precomputed = parameters.get("precomputed_directory")
    return RunSettings(
        pipeline=PipelineSettings(gee_project_id=project, scale_meters=int(parameters["scale_meters"]),
                                  official_esz_path=Path(official_esz) if official_esz else None),
        output_directory=directory, mode=parameters.get("data_mode", "synthetic"),
        past_date=parameters["past_date"], current_date=parameters["current_date"],
        selected_current_date=parameters.get("selected_current_date"),
        same_season=bool(parameters.get("same_season", False)),
        dndvi=float(parameters["dndvi"]), dndbi=float(parameters["dndbi"]),
        robust_mad=bool(parameters.get("robust_mad", False)),
        medium_threshold=float(parameters["medium_threshold"]),
        high_threshold=float(parameters["high_threshold"]), samples=int(parameters["samples"]),
        transition_years=int(parameters.get("transition_years", 2)),
        include_osm_roads=bool(parameters.get("include_osm_roads", True)),
        precomputed_directory=Path(precomputed) if precomputed else None,
    )


@st.cache_resource
def _live_jobs():
    return Lock(), {}


def _start_live_job(settings: RunSettings):
    lock, jobs = _live_jobs()
    directory = settings.output_directory.resolve()
    with lock:
        previous = jobs.get(directory)
        if previous:
            exit_code = previous[0].poll()
            if exit_code is None or (exit_code == 0 and all(
                path.is_file() for path in _required_run_artifacts(directory)
            )):
                return previous
        directory.mkdir(parents=True, exist_ok=True)
        for stale in ("run_timings.json", "worker_failure.json"):
            (directory / stale).unlink(missing_ok=True)
        payload = asdict(settings)
        project = payload["pipeline"].pop("gee_project_id")
        with atomic_path(directory / "worker_settings.json") as temporary:
            temporary.write_text(json.dumps(payload, default=str), encoding="utf-8")
        live_run = LiveRun.open(directory, period=(settings.past_date, settings.current_date),
                                mode=settings.mode, scale=settings.pipeline.scale_meters)
        command = [sys.executable, "-m", "core.live_worker", str(directory)]
        if live_run:
            command.append(live_run.attempt)
        try:
            with (directory / "worker.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen(
                    command, cwd=Path(__file__).resolve().parent,
                    env={**os.environ, "GEE_PROJECT_ID": project, "PYTHONUNBUFFERED": "1"},
                    stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except OSError:
            if live_run:
                live_run.finish("failed", "worker_setup")
            raise
        if live_run:
            live_run.attach(process.pid)
        jobs[directory] = (process, monotonic(), live_run)
        return jobs[directory]


@st.fragment(run_every=2)
def _show_live_job(directory: Path, process, started: float, live_run=None) -> None:
    elapsed = monotonic() - started
    code = process.poll()
    if code is not None:
        if live_run:
            live_run.finish("unexpected")
        st.session_state["finished_live_job"] = (directory, code, elapsed)
        st.session_state.pop("pending_live_job", None)
        st.rerun()
        return
    try:
        timing = json.loads((directory / "run_timings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        timing = {}
    stage = timing.get("current_stage") or "Starting live analysis"
    st.status(f"{stage} · {elapsed:.0f}s elapsed", state="running")
    operations = timing.get("active_operations") or []
    if operations:
        st.caption("Downloading " + ", ".join(operations))
    if st.button("Cancel live analysis"):
        _cancel_live_job(process, live_run, stage)
        st.caption("Stopping live analysis…")


def _cancel_live_job(process, live_run, stage) -> None:
    if process.poll() is None:
        if live_run:
            live_run.finish("cancelled", stage)
        process.terminate()


def _run_or_load(parameters: dict[str, Any], gee_project_id: str, *, allow_live: bool = False, progress=None) -> tuple[ArtifactBundle, Path, dict[str, Any], list[dict[str, Any]], Any]:
    """Build inputs and model outputs once for an upstream-parameter hash."""
    screening_dates(parameters["past_date"], parameters["current_date"],
                    selected_second=parameters.get("selected_current_date"),
                    same_season=bool(parameters.get("same_season", False)))
    run_directory = Path(parameters["saved_run_directory"]) if parameters.get("saved_run_directory") else CACHE_DIR / "runs" / _parameter_hash(parameters)
    bundle = artifact_bundle(run_directory / "input")
    output_directory, probability_path, metrics_path = _pipeline_paths(run_directory)
    screening_directory = run_directory / "screening"
    required = _required_run_artifacts(run_directory)
    missing = [path for path in required if not path.is_file()]
    LOGGER.info("Run cache hash=%s path=%s found=%s missing=%s", _parameter_hash(parameters),
                run_directory, [str(p) for p in required if p.is_file()], [str(p) for p in missing])
    arrays_path = screening_directory / "screening_arrays.npz"
    if missing == [arrays_path]:
        LOGGER.warning("Legacy cache: regenerating screening arrays locally once; model and inputs are reused.")
        st.info("Updating this older cache once: regenerating screening arrays locally from its saved raster.")
        screening = run_screening(bundle.stack_path, float(parameters["dndvi"]), float(parameters["dndbi"]),
                                  robust_mad=bool(parameters.get("robust_mad", False)))
        save_screening_artifacts(screening, screening_directory)
        missing = []
    if missing:
        data_mode = parameters.get("data_mode", "synthetic")
        if parameters.get("saved_run_directory"):
            raise ValueError("Saved run is incomplete: " + ", ".join(str(p) for p in missing))
        if data_mode == "live" and not allow_live:
            raise LiveDownloadRequired("Live cache miss: enable 'Allow new Earth Engine downloads' and select Run analysis, or load the saved live run.")
        st.info("Cache miss: building a new run. Missing: " + ", ".join(p.name for p in missing))
        run_directory.mkdir(parents=True, exist_ok=True)
        result = run_pipeline(_run_settings(parameters, gee_project_id, run_directory),
                              **({"progress": progress} if progress else {}))
        return result.bundle, result.model.probability_path, result.model.metrics, result.model.feature_importance, result.screening
    # A corrupt cache must report the error rather than silently launching ingestion.
    screening = load_screening_artifacts(bundle.stack_path, screening_directory)
    importance_path = output_directory / "feature_importance.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    importance = json.loads(importance_path.read_text(encoding="utf-8")) if importance_path.exists() else []
    return bundle, probability_path, metrics, importance, screening


def _load_high_zone_artifact(path: Path) -> gpd.GeoDataFrame:
    """Read the high-zone vector saved by the core model stage."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Core pipeline artifact is missing: {path}")
    return gpd.read_file(path)


def _classified_overlay(probability_path: Path, medium_threshold: float, high_threshold: float, max_dimension: int = 1_400) -> tuple[np.ndarray, list[list[float]]]:
    """Create a transparent Web Mercator RGBA overlay, downsampling only for display."""
    with rasterio.open(probability_path) as source:
        factor = max(source.width / max_dimension, source.height / max_dimension, 1.0)
        width, height = max(1, round(source.width / factor)), max(1, round(source.height / factor))
        transform, width, height = calculate_default_transform(source.crs, WEB_CRS, source.width, source.height, *source.bounds, dst_width=width, dst_height=height)
        values = np.full((height, width), -9999.0, dtype="float32")
        reproject(
            rasterio.band(source, 1), values, src_transform=source.transform, src_crs=source.crs,
            src_nodata=source.nodata, dst_transform=transform, dst_crs=WEB_CRS, dst_nodata=-9999.0,
            resampling=Resampling.nearest,
        )
    rgba = np.zeros((height, width, 4), dtype="uint8")
    valid = values != -9999.0
    rgba[valid & (values < medium_threshold)] = (59, 122, 87, 255)
    rgba[valid & (values >= medium_threshold) & (values < high_threshold)] = (217, 130, 43, 255)
    rgba[valid & (values >= high_threshold)] = (184, 58, 45, 255)
    return rgba, leaflet_bounds(rasterio.transform.array_bounds(height, width, transform))


def _quality_summary(bundle: ArtifactBundle) -> dict[str, float] | None:
    """Summarize adaptive-window coverage within the analysis boundary."""
    if not bundle.quality_path.exists():
        return None
    boundaries = gpd.read_file(bundle.boundaries_path)
    with rasterio.open(bundle.quality_path) as source:
        if source.count < 6:
            return None
        rows = _analysis_boundary_rows(boundaries)
        if rows.empty:
            return None
        geometry = rows.to_crs(source.crs).geometry.union_all()
        inside = geometry_mask([geometry], out_shape=(source.height, source.width), transform=source.transform, invert=True)
        if not inside.any():
            return None
        first_low_values, first_window = source.read(2), source.read(3)
        second_low_values, second_window = source.read(5), source.read(6)
        first_low = (first_low_values > 0.5) | (first_low_values == source.nodata)
        second_low = (second_low_values > 0.5) | (second_low_values == source.nodata)
        return {
            "first_low_percent": float(first_low[inside].mean() * 100.0),
            "second_low_percent": float(second_low[inside].mean() * 100.0),
            "first_31_percent": float((first_window[inside] == 31).mean() * 100.0),
            "first_61_percent": float((first_window[inside] == 61).mean() * 100.0),
            "first_91_percent": float((first_window[inside] == 91).mean() * 100.0),
            "second_31_percent": float((second_window[inside] == 31).mean() * 100.0),
            "second_61_percent": float((second_window[inside] == 61).mean() * 100.0),
            "second_91_percent": float((second_window[inside] == 91).mean() * 100.0),
        }


def _low_coverage_overlay(bundle: ArtifactBundle, max_dimension: int = 1_400) -> tuple[np.ndarray, list[list[float]]] | None:
    """Prepare the per-pixel low-coverage sidecar as a transparent map layer."""
    if not bundle.quality_path.exists():
        return None
    boundaries = gpd.read_file(bundle.boundaries_path)
    with rasterio.open(bundle.quality_path) as source:
        if source.count < 6:
            return None
        first, second = source.read(2), source.read(5)
        rows = _analysis_boundary_rows(boundaries)
        if rows.empty:
            return None
        geometry = rows.to_crs(source.crs).geometry.union_all()
        inside = geometry_mask([geometry], out_shape=(source.height, source.width), transform=source.transform, invert=True)
        missing = ((first == source.nodata) | (second == source.nodata)) if source.nodata is not None else np.zeros(first.shape, dtype=bool)
        low = (((first > 0.5) | (second > 0.5) | missing) & inside).astype("uint8")
        factor = max(source.width / max_dimension, source.height / max_dimension, 1.0)
        width, height = max(1, round(source.width / factor)), max(1, round(source.height / factor))
        transform, width, height = calculate_default_transform(source.crs, WEB_CRS, source.width, source.height, *source.bounds, dst_width=width, dst_height=height)
        values = np.zeros((height, width), dtype="uint8")
        reproject(low, values, src_transform=source.transform, src_crs=source.crs,
                  dst_transform=transform, dst_crs=WEB_CRS, dst_nodata=0, resampling=Resampling.nearest)
    rgba = np.zeros((height, width, 4), dtype="uint8")
    rgba[values > 0] = (114, 86, 143, 255)
    return rgba, leaflet_bounds(rasterio.transform.array_bounds(height, width, transform))


def _render_map(bundle: ArtifactBundle, screening: Any, probability_path: Path, medium_threshold: float, high_threshold: float, show_boundaries: bool = True, historical_only: bool = False, risk_only: bool = False, show_low_coverage: bool = False, high_zones: gpd.GeoDataFrame | None = None) -> None:
    """Render the same Leaflet controls in individual and synchronized views."""
    boundaries = gpd.read_file(bundle.boundaries_path).to_crs("EPSG:4326")
    west, south, east, north = boundaries.total_bounds
    bounds = [[float(south), float(west)], [float(north), float(east)]]
    panes: list[dict[str, Any]] = []
    if not risk_only:
        vectors = []
        for key, frame, label in (
            ("loss", screening.vegetation_loss, "Candidate vegetation change"),
            ("built", screening.new_built_up, "Candidate built-up or quarrying"),
        ):
            if frame is not None and not frame.empty:
                geo = frame.to_crs("EPSG:4326").to_json(na="null", drop_id=True)
                vectors.append({"key": key, "label": label, "geo": json.loads(geo)})
        rasters = []
        quality = _low_coverage_overlay(bundle) if show_low_coverage else None
        if quality is not None:
            rasters.append(map_raster(*quality, "quality", "Low image coverage"))
        panes.append({"label": "Historical change screening", "vectors": vectors, "rasters": rasters})
    if not historical_only:
        overlay, preview_bounds = _classified_overlay(probability_path, medium_threshold, high_threshold)
        rank = map_raster(overlay, preview_bounds, "rank", "Relative susceptibility rank",
                          medium=medium_threshold, high=high_threshold)
        vectors = []
        if high_zones is not None and not high_zones.empty:
            zones = high_zones.to_crs("EPSG:4326").to_json(na="null", drop_id=True)
            vectors.append({"key": "historic-zones", "label": "High-priority areas",
                            "geo": json.loads(zones), "visible": False})
        panes.append({"label": "Relative susceptibility", "rasters": [rank], "vectors": vectors})
    render_maps(panes, bounds, boundaries=json.loads(boundaries.to_json(na="null", drop_id=True)),
                show_boundaries=show_boundaries, height=530)


def _metric_mean_std(metrics: dict[str, Any], key: str) -> str:
    """Format a spatial-CV metric that may be absent for sparse spatial blocks."""
    value = metrics.get("spatial_cv", {}).get(key, {})
    if value.get("mean") is None:
        return "Unavailable"
    return f"{value['mean']:.2f} ± {value['std']:.2f}"


def _usable_coverage_percent(bundle: ArtifactBundle, screening: Any) -> float:
    """Return the fraction of the analytical buffer with all six reflectance bands valid."""
    boundaries = gpd.read_file(bundle.boundaries_path)
    if boundaries.crs is None:
        raise ValueError("aoi_boundaries.geojson has no CRS; usable coverage cannot be calculated.")
    analytical_rows = _analysis_boundary_rows(boundaries)
    if analytical_rows.empty:
        raise ValueError("aoi_boundaries.geojson is missing the official ESZ or analytical-buffer geometry.")
    with rasterio.open(bundle.stack_path) as source:
        geometry = analytical_rows.to_crs(source.crs).geometry.union_all()
        inside_aoi = geometry_mask(
            [geometry], out_shape=(source.height, source.width), transform=source.transform, invert=True,
        )
    total_pixels = int(inside_aoi.sum())
    if total_pixels == 0:
        return 0.0
    return float((screening.valid_mask & inside_aoi).sum() / total_pixels * 100.0)


def _change_summary_csv(screening: Any, run_config: dict[str, Any] | None = None) -> bytes:
    """Create a lightweight per-polygon CSV for field review and GIS workflows."""
    records: list[dict[str, Any]] = []
    for change_type, frame in (
        ("vegetation_loss_candidate", screening.vegetation_loss),
        ("new_built_up_candidate", screening.new_built_up),
    ):
        if frame.empty:
            continue
        wgs84 = frame.to_crs("EPSG:4326")
        for feature_id, row in enumerate(wgs84.itertuples(), start=1):
            centroid = row.geometry.centroid
            records.append({
                "change_type": change_type,
                "feature_id": feature_id,
                "area_ha": float(row.area_ha),
                "centroid_lon": float(centroid.x),
                "centroid_lat": float(centroid.y),
            })
    columns = ["change_type", "feature_id", "area_ha", "centroid_lon", "centroid_lat"]
    data = pd.DataFrame(records, columns=columns).to_csv(index=False)
    if run_config is not None:
        data = csv_provenance_comment(run_config) + "\n" + data
    return data.encode("utf-8")


def _cause_display_rows(loss_frame: gpd.GeoDataFrame, built_frame: gpd.GeoDataFrame) -> list[dict[str, Any]]:
    """Build cause display strictly from saved polygon evidence attributes."""
    rows = []
    for label, frame in (("Vegetation disturbance", loss_frame), ("Built-up / quarry candidate", built_frame)):
        for _, feature in frame.iterrows():
            evidence = feature.get("cause_evidence", "No evidence recorded")
            if isinstance(evidence, (list, tuple, np.ndarray)):
                evidence = "; ".join(str(item) for item in evidence)
            rows.append({"Change candidate": label, "Area (ha)": float(feature.get("area_ha", 0.0)),
                         "Probable cause": str(feature.get("probable_cause", "Unclassified")),
                         "Cause confidence": str(feature.get("cause_confidence", "Unavailable")),
                         "Evidence": str(evidence)})
    return rows


def _review_report_matches(report_path: Path, digest_path: Path, expected_digest: str | None) -> bool:
    """Return true only when a saved report has a matching review digest."""
    if not report_path.is_file() or not digest_path.is_file():
        return False
    try:
        stored_digest = digest_path.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    return bool(stored_digest) and (expected_digest is None or expected_digest == stored_digest)


def main() -> None:
    """Run the interactive Streamlit application."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    st.set_page_config(page_title="Bannerghatta Forest Monitor", page_icon="🌿", layout="wide")
    st.markdown("""
    <style>
      :root { --forest:#1E4D3B; --moss:#3B7A57; --amber:#D9822B; --terra:#B83A2D; --ink:#1F2924; --linen:#F7F5F0; }
      .stApp { background:var(--linen); color:var(--ink); }
      [data-testid="stSidebar"] { background:#EEEAE0; border-right:1px solid #D8D1C4; }
      [data-testid="stMetric"] { background:#fff; border:1px solid #DED8CC; border-left:4px solid var(--forest); padding:14px 16px; border-radius:12px; }
      h1,h2,h3 { color:var(--forest); }
      div.stButton > button[kind="primary"] { background:var(--forest); border-color:var(--forest); }
      div[data-testid="stAlert"] { border-radius:12px; }
    </style>
    """, unsafe_allow_html=True)
    st.title("🌿 Bannerghatta Forest Monitor")
    st.caption("Satellite change screening and relative susceptibility rank for patrol-priority mapping")
    local_panel = st.container()
    with st.sidebar:
        st.header("Analysis controls")
        st.caption("Choose a demo or connect your Earth Engine project.")
        gee_project_id = st.text_input("GEE_PROJECT_ID", value=PipelineSettings().gee_project_id, type="password")
        data_mode = st.selectbox(
            "Input data", ["Offline synthetic demo", "Live Earth Engine", "Precomputed local bundle", "Local annual archive"],
            help="Synthetic mode is fully offline. A precomputed bundle uses local files and needs no Earth Engine login.",
        )
        if data_mode == "Local annual archive":
            with local_panel:
                render_local_workspace()
            return
        synthetic = data_mode == "Offline synthetic demo"
        precomputed_directory = ""
        if data_mode == "Precomputed local bundle":
            precomputed_directory = st.text_input("Bundle folder", help="Folder containing aoi_stack.tif, aoi_boundaries.geojson, osm_roads.geojson, and rainfall_context.json.")
        configured_esz = PipelineSettings().official_esz_path
        official_esz_path = str(configured_esz) if configured_esz is not None else ""
        if data_mode == "Live Earth Engine":
            official_esz_upload = st.file_uploader("Official ESZ boundary GeoJSON (optional)", type=["geojson", "json"],
                                                     help="When supplied, this polygon replaces the 5 km proxy as the live analysis mask. Use the legally notified boundary file.")
            if official_esz_upload is not None:
                upload_digest = hashlib.sha256(official_esz_upload.getvalue()).hexdigest()[:16]
                official_dir = CACHE_DIR / "official_boundaries"
                official_dir.mkdir(parents=True, exist_ok=True)
                official_path = official_dir / f"official_esz_{upload_digest}.geojson"
                with atomic_path(official_path) as temporary:
                    temporary.write_bytes(official_esz_upload.getvalue())
                official_esz_path = str(official_path)
            if official_esz_upload is None and official_esz_path:
                st.caption(f"Using configured ESZ GeoJSON: {Path(official_esz_path).name}")
        today = date.today()
        st.markdown("**Historical screening dates**")
        earliest_date = today - timedelta(days=365 * 10)
        past_date = st.date_input("First date", value=today - timedelta(days=365 * 3), min_value=earliest_date, max_value=today, key="screening_date_1")
        comparison_date = st.date_input("Second date", value=today, min_value=earliest_date, max_value=today, key="screening_date_2")
        same_season = st.toggle("Match seasons", value=False, help="Use the first date's month and day for the second year's comparison to reduce seasonal leaf-change effects.")
        st.caption("Each date expands from 31 to 61 to 91 days until a pixel has at least 3 clear observations. Pixels still below that level are masked and marked low coverage.")
        st.caption("The 5 km analysis buffer is a proxy, not the legal ESZ boundary.")
        show_boundaries = st.toggle("Show park and buffer outlines", value=True, help="Display only. The analysis is clipped to its study area regardless.")
        with st.expander("Change thresholds"):
            dndvi = st.slider("Vegetation change threshold", -0.50, -0.02, float(DEFAULT_DNDVI_THRESHOLD), 0.01, help="Lower values flag stronger drops in vegetation index.")
            dndbi = st.slider("Built-up change threshold", 0.02, 0.40, float(DEFAULT_DNDBI_THRESHOLD), 0.01, help="Higher values require a stronger built-up index increase.")
            robust_mad = st.toggle("Use robust MAD thresholds", value=False,
                                   help="Derives per-run cutoffs from stable pixels; results remain screening candidates and the sensitivity sweep is shown below.")
        medium_threshold = st.slider("Medium priority starts (relative susceptibility rank)", 1, 69, int(DEFAULT_MEDIUM_RISK_PERCENT))
        high_threshold = st.slider("High priority starts (relative susceptibility rank)", medium_threshold + 1, 100, int(DEFAULT_HIGH_RISK_PERCENT))
        scale = st.selectbox("Pixel size", [10, 20, 30], index=1 if data_mode == "Live Earth Engine" else 0,
                             format_func=lambda value: f"{value} m")
        transition_years = st.selectbox("Training and validation transition", [1, 2, 3], index=1, format_func=lambda value: f"{value}-year change", help="The held-out test remains the 2023→2026 three-year comparison so it stays comparable to the current baseline.")
        samples = st.number_input("Training samples", min_value=5_000, max_value=20_000, value=DEFAULT_TOTAL_SAMPLES, step=1_000,
                                  help="Spatially thinned, class-balanced labeled pixels. Larger samples increase runtime and do not guarantee better accuracy.")
        include_osm_roads = st.toggle("Use current OSM road distance", value=True, help="Road data has no reliable historical date. Turn this off to train without the current road layer.")
        if data_mode == "Precomputed local bundle" and not precomputed_directory.strip():
            st.info("Enter the folder path for a precomputed bundle before running.")
        allow_live = st.checkbox("Allow new Earth Engine downloads", value=False,
                                 help="Required before a live cache miss can download imagery and retrain.")
        run_requested = st.button("Run analysis", type="primary", use_container_width=True)
        load_saved = st.button("Load saved live run", disabled=not (CACHE_DIR / "live-final-20m" / "run_config.json").is_file())
        live_job_lock, live_jobs = _live_jobs()
        with live_job_lock:
            live_running = any(process.poll() is None for process, _ in live_jobs.values())
        if st.button("Clear cache", disabled=live_running):
            cache_runs = CACHE_DIR / "runs"
            if cache_runs.exists():
                shutil.rmtree(cache_runs)
            st.session_state.pop("high_zones_cache", None)
            st.session_state.pop("active_run", None)
            st.success("Local cache cleared.")
    # Display cutoffs only reclassify the cached percentile-rank raster.
    effective_comparison_date = comparison_date
    if not load_saved and (run_requested or not st.session_state.get("saved_parameters")):
        try:
            _, effective_comparison_date = screening_dates(past_date.isoformat(), comparison_date.isoformat(),
                                                           same_season=same_season)
        except ValueError as exc:
            st.error(str(exc))
            return
    parameters = {"past_date": past_date.isoformat(), "current_date": effective_comparison_date.isoformat(), "selected_current_date": comparison_date.isoformat(), "same_season": same_season, "transition_years": transition_years, "buffer_meters": 5_000, "dndvi": dndvi, "dndbi": dndbi, "robust_mad": robust_mad, "medium_threshold": medium_threshold, "high_threshold": high_threshold, "samples": int(samples), "scale_meters": scale, "synthetic": synthetic, "include_osm_roads": include_osm_roads, "official_esz_path": official_esz_path, "data_mode": "synthetic" if synthetic else ("precomputed" if data_mode == "Precomputed local bundle" else "live"), "precomputed_directory": precomputed_directory}
    if not run_requested and not load_saved and st.session_state.get("saved_parameters"):
        parameters = st.session_state["saved_parameters"]
    if load_saved:
        saved_directory = CACHE_DIR / "live-final-20m"
        saved_config = json.loads((saved_directory / "run_config.json").read_text(encoding="utf-8"))
        dates = saved_config["actual_comparison_dates"]
        saved_model = saved_config["model"]
        thresholds = saved_config["thresholds"]
        parameters.update(
            past_date=dates["first"], current_date=dates["second"],
            selected_current_date=saved_config["selected_dates"]["second"],
            same_season=saved_config["same_season_mode"],
            scale_meters=saved_config["grid"]["scale_m"],
            samples=saved_model["training_sample_target"],
            include_osm_roads=saved_model["current_osm_road_distance_included"],
            transition_years=saved_model["temporal_transition_years"],
            dndvi=thresholds["dndvi"], dndbi=thresholds["dndbi"],
            medium_threshold=thresholds["medium_risk_percent"], high_threshold=thresholds["high_risk_percent"],
        )
        parameters["data_mode"] = "live"
        parameters["synthetic"] = False
        parameters["saved_run_directory"] = str(saved_directory)
        st.session_state["saved_parameters"] = parameters.copy()
        run_requested = True
    elif run_requested:
        st.session_state.pop("saved_parameters", None)
    if parameters.get("saved_run_directory"):
        synthetic = False
        scale = int(parameters["scale_meters"])
        st.info(f"Viewing saved live results: {parameters['past_date']} to {parameters['current_date']}; sidebar settings apply when Run analysis is selected.")
    state_key = "active_run"
    state_hash = _parameter_hash(parameters)
    directory = (CACHE_DIR / "runs" / state_hash).resolve()
    finished_job = st.session_state.pop("finished_live_job", None)
    if finished_job:
        finished_directory, code, elapsed = finished_job
        if code == 0 and all(path.is_file() for path in _required_run_artifacts(finished_directory)):
            st.session_state["last_live_duration"] = (finished_directory, elapsed)
            run_requested = run_requested or finished_directory == directory
        else:
            try:
                failure = json.loads((finished_directory / "worker_failure.json").read_text(encoding="utf-8"))
                message = failure["message"]
            except (OSError, ValueError, KeyError):
                message = f"Live analysis stopped (worker exit {code}). See worker.log for details."
            st.error(f"{message} Elapsed time: {elapsed:.0f}s.")
    pending_job = st.session_state.get("pending_live_job")
    if pending_job:
        _show_live_job(*pending_job)
        render_forecast_tabs()
        return
    if run_requested and parameters["data_mode"] == "live" and not parameters.get("saved_run_directory"):
        missing = [path for path in _required_run_artifacts(directory) if not path.is_file()]
        legacy_arrays_only = len(missing) == 1 and missing[0].name == "screening_arrays.npz"
        if missing and not legacy_arrays_only and allow_live:
            try:
                process, started, live_run = _start_live_job(_run_settings(parameters, gee_project_id, directory))
            except OSError as exc:
                st.error(f"Could not start the live analysis: {exc}")
                render_forecast_tabs()
                return
            st.session_state["pending_live_job"] = (directory, process, started, live_run)
            _show_live_job(directory, process, started, live_run)
            render_forecast_tabs()
            return
    active_run = st.session_state.get(state_key)
    if active_run is not None and active_run[0] == state_hash and not run_requested:
        active_run_directory = Path(active_run[2]).parent.parent
        if not all(path.is_file() for path in _required_run_artifacts(active_run_directory)):
            st.warning("Saved run artifacts are missing. Select Run analysis to repair or rebuild explicitly.")
            render_forecast_tabs()
            return
    if run_requested:
        try:
            with st.status("Loading or building analysis...", expanded=True) as status:
                bundle, probability_path, metrics, importance, screening = _run_or_load(
                    parameters, gee_project_id, allow_live=allow_live,
                    progress=lambda stage: status.update(label=f"Running: {stage}"),
                )
                last_duration = st.session_state.get("last_live_duration")
                label = f"Analysis ready · {last_duration[1]:.0f}s" if last_duration and last_duration[0] == directory else "Analysis ready"
                status.update(label=label, state="complete")
            st.session_state[state_key] = (state_hash, bundle, probability_path, metrics, importance, screening)
        except LiveDownloadRequired:
            status.update(label="Waiting for download permission", state="complete")
            st.info("No saved analysis matches these settings. Select **Allow new Earth Engine downloads**, then **Run analysis**.")
            render_forecast_tabs()
            return
        except EarthEngineSetupError as exc:
            st.error(str(exc))
            render_forecast_tabs()
            return
        except (ValueError, RuntimeError, MemoryError, OSError) as exc:
            LOGGER.exception("Pipeline failed")
            st.error(f"Pipeline could not complete: {exc}")
            render_forecast_tabs()
            return
    if state_key not in st.session_state or st.session_state[state_key][0] != state_hash:
        st.info("Choose your settings and select **Run analysis**. The offline demo runs without network access or credentials.")
        st.warning(DISCLAIMER)
        render_forecast_tabs()
        return
    _, bundle, probability_path, metrics, importance, screening = st.session_state[state_key]
    output_directory = probability_path.parent
    run_directory = output_directory.parent
    screening_directory = run_directory / "screening"
    model_path = output_directory / "random_forest.joblib"
    model_metadata_path = output_directory / "model_artifact_metadata.json"
    artifact_metadata: dict[str, Any] = {}
    if model_path.is_file() and model_metadata_path.is_file():
        persisted_model = joblib.load(model_path)
        artifact_metadata = json.loads(model_metadata_path.read_text(encoding="utf-8"))
        expected_features = list(metrics.get("feature_names", []))
        stored_features = list(getattr(persisted_model, "feature_names_in_", []))
        if (stored_features and stored_features != expected_features) or int(getattr(persisted_model, "n_features_in_", -1)) != len(expected_features):
            st.error("Saved model feature schema does not match this run's metrics. Clear the cache and run again.")
            render_forecast_tabs()
            return
        st.session_state["loaded_rf_model"] = persisted_model
        st.session_state["loaded_rf_model_path"] = str(model_path)
    else:
        st.warning("Saved Random Forest model artifact is missing; displayed rasters are cached outputs.")
    run_config_path = run_directory / "run_config.json"
    try:
        run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        run_config = None
    actual_synthetic = bool(run_config and (
        run_config.get("mode") == "synthetic" or run_config.get("input_bundle_mode") == "synthetic"
    ))
    if model_path.is_file():
        st.caption(f"Loaded saved Random Forest model: {model_path.name} · {artifact_metadata.get('sklearn_version', 'version unavailable')}")
    provenance_mode = run_config.get("mode", "unknown") if run_config else "unknown"
    validation_text = run_config.get("validation_status", "Change map not independently validated.") if run_config else "Run provenance unavailable."
    boundary_note = (run_config or {}).get("boundary", {}).get(
        "wording", "5 km analysis buffer is a proxy, not the legal ESZ boundary.",
    )
    st.caption(
        f"Data provenance: {provenance_mode} · {parameters['past_date']} to {parameters['current_date']} · "
        f"{boundary_note} · {validation_text}"
    )
    try:
        high_zones = _load_high_zone_artifact(output_directory / "high_susceptibility_zones.geojson")
    except (ValueError, OSError) as exc:
        st.error(f"High-zone classification could not be refreshed: {exc}")
        render_forecast_tabs()
        return
    loss_ha = float(screening.vegetation_loss["area_ha"].sum()) if not screening.vegetation_loss.empty else 0.0
    built_ha = float(screening.new_built_up["area_ha"].sum()) if not screening.new_built_up.empty else 0.0
    float(high_zones["area_ha"].sum()) if not high_zones.empty else 0.0
    try:
        coverage = _usable_coverage_percent(bundle, screening)
    except (ValueError, OSError, KeyError) as exc:
        LOGGER.warning("Could not calculate imagery coverage: %s", exc)
        coverage = None
    high_count = len(high_zones)
    tabs = st.tabs(["Overview", "Change screening", "Risk insights", "Field action", *FORECAST_TABS])
    with tabs[0]:
        if actual_synthetic:
            st.warning(SYNTHETIC_BANNER)
        st.subheader("Field snapshot")
        st.write("This tool screens same-season satellite data for candidate vegetation change, then provides a relative susceptibility rank for review. Every alert needs field or official-map review.")
        cards = st.columns(4)
        cards[0].metric("Candidate vegetation change", f"{loss_ha:.1f} ha")
        cards[1].metric("Candidate built-up change", f"{built_ha:.1f} ha")
        cards[2].metric("Usable imagery", f"{coverage:.1f}%" if coverage is not None else "Unavailable", help="Share of study pixels with all reflectance bands valid in both periods; the rest are unknown.")
        cards[3].metric("High-priority polygons", f"{high_count:,}")
        st.markdown("**Map key:** 🟥 candidate vegetation loss · 🟨 candidate built-up/quarrying · 🟩 lower · 🟧 medium · 🟥 higher relative susceptibility rank")
        st.info("The relative susceptibility rank is an empirical percentile of the current model score. It is not a calibrated future probability or confirmation of encroachment.")
        st.caption(f"Repeated spatial CV ROC-AUC (mean ± SD): {_metric_mean_std(metrics, 'roc_auc')}")
        if weak_spatial_rank(metrics):
            st.warning(WEAK_RANK_WARNING)
        st.subheader("Change and priority map")
        _render_map(bundle, screening, probability_path, float(medium_threshold), float(high_threshold), show_boundaries, high_zones=high_zones)
    with tabs[1]:
        if actual_synthetic:
            st.warning(SYNTHETIC_BANNER)
        st.subheader("Historical change screening")
        seasonal_offset = seasonal_offset_days(past_date, effective_comparison_date)
        if synthetic:
            st.info("Offline demo data are illustrative and do not come from the selected dates. Date, season, and monsoon checks apply to live imagery only.")
        elif same_season:
            st.caption(f"Same-season mode aligned the second composite to {effective_comparison_date.isoformat()}.")
        elif seasonal_offset > 45:
            st.warning(f"Seasonal-offset warning: the selected dates differ by about {seasonal_offset} days in the annual cycle. Leaf shedding and seasonal moisture may contribute to apparent change.")
        if not synthetic and (past_date.month in (6, 7, 8, 9) or effective_comparison_date.month in (6, 7, 8, 9)):
            st.warning("Monsoon-period warning: these dates fall in June–September, when cloud and rainfall conditions can reduce usable observations or change vegetation appearance.")
        quality_summary = _quality_summary(bundle)
        if quality_summary is not None:
            quality_cols = st.columns(2)
            quality_cols[0].metric("Low-coverage pixels · first date", f"{quality_summary['first_low_percent']:.1f}%")
            quality_cols[1].metric("Low-coverage pixels · second date", f"{quality_summary['second_low_percent']:.1f}%")
            if max(quality_summary["first_low_percent"], quality_summary["second_low_percent"]) >= 20:
                st.warning("More than one fifth of the study area has fewer than three clear observations in at least one period. Those pixels are masked from change calculations and should be treated as unknown.")
            st.caption(
                "Adaptive window use (31 / 61 / 91 days): first date "
                f"{quality_summary['first_31_percent']:.0f}% / {quality_summary['first_61_percent']:.0f}% / {quality_summary['first_91_percent']:.0f}%; "
                "second date "
                f"{quality_summary['second_31_percent']:.0f}% / {quality_summary['second_61_percent']:.0f}% / {quality_summary['second_91_percent']:.0f}%."
            )
        show_low_coverage = st.checkbox("Show low-coverage mask on the map", value=False, help="Purple pixels had fewer than three clear satellite observations and are unknown, not unchanged.")
        with st.expander("Independent reviewer validation", expanded=True):
            st.write("Review sampled locations against suitable reference imagery or field evidence. This assessment is separate from the model’s spatial cross-validation.")
            st.caption("For each point, enter reviewer, label (change / no_change / unsure), change_type, confidence, notes, imagery_source, and imagery_date. Keep sample_id, stratum, predicted_label, and population fields unchanged.")
            sample_controls = st.columns(2)
            points_per_stratum = sample_controls[0].number_input("Review points per stratum", min_value=1, max_value=2_000, value=50, step=10, help="The map-area weights in the design sidecar correct for unequal stratum sizes.")
            review_seed = sample_controls[1].number_input("Sample random seed", min_value=0, max_value=2_147_483_647, value=42, step=1, help="Keep the seed with the design sidecar to reproduce the same sample.")
            validation_dir = output_directory / "validation"
            sample_geojson = validation_dir / "validation_sample.geojson"
            sample_csv = validation_dir / "validation_sample.csv"
            design_json = validation_dir / "validation_sample_design.json"
            report_path = validation_dir / "validation_report.json"
            digest_path = validation_dir / "reviewed_labels.sha256"
            if st.button("Create reviewer sample", help="Draws a reproducible random sample from each non-empty stratum."):
                try:
                    sample_geojson, sample_csv = create_validation_sample(
                        screening, validation_dir, sample_size_per_stratum=int(points_per_stratum), seed=int(review_seed),
                        roads_path=bundle.roads_path, quality_path=bundle.quality_path,
                        boundaries_path=bundle.boundaries_path,
                    )
                    if run_config is not None:
                        tag_run_artifact(sample_csv, run_directory)
                        tag_run_artifact(sample_geojson, run_directory)
                    st.success("Reviewer sample created. Download the CSV or GeoJSON and the matching design sidecar.")
                except (ValueError, RuntimeError, OSError) as exc:
                    st.error(f"Reviewer sample could not be created: {exc}")
            if sample_csv.exists() and design_json.exists():
                if run_config is not None:
                    add_csv_provenance(sample_csv, run_config)
                downloads = st.columns(3)
                downloads[0].download_button("Download review CSV", sample_csv.read_bytes(), "validation_sample.csv", "text/csv")
                downloads[1].download_button("Download sample GeoJSON", sample_geojson.read_bytes(), "validation_sample.geojson", "application/geo+json")
                downloads[2].download_button("Download design sidecar", design_json.read_bytes(), "validation_sample_design.json", "application/json")
            guide_path = Path(__file__).resolve().parent / "VALIDATION_REVIEW_GUIDE.md"
            if guide_path.exists():
                st.download_button("Reviewer how-to", guide_path.read_bytes(), guide_path.name, "text/markdown")
                st.caption("The guide also explains how to choose reference imagery and keep labels independent from the change map.")

            if sample_csv.exists() and sample_geojson.exists():
                review_points = pd.read_csv(sample_csv, keep_default_na=False)
                if not review_points.empty:
                    st.markdown("#### Review a point in this app")
                    st.caption("The chips are false-colour Jan–Apr annual composites (NIR/red/SWIR), not a substitute for higher-resolution reference imagery or field evidence.")
                    point_id = st.selectbox("Sample location", review_points.sample_id.astype(str).tolist(), key=f"review_point_{state_hash}")
                    point = review_points.loc[review_points.sample_id.astype(str) == point_id].iloc[0]
                    chip_cols = st.columns(2)
                    for column, year, title in ((chip_cols[0], past_date.year, f"Before · Jan–Apr {past_date.year}"),
                                                (chip_cols[1], effective_comparison_date.year, f"After · Jan–Apr {effective_comparison_date.year}")):
                        chip = _annual_review_chip(bundle.annual_directory / f"annual_{year}.tif",
                                                   float(point.longitude), float(point.latitude))
                        column.markdown(f"**{title}**")
                        if chip is None:
                            column.info("No annual chip is available at this sample location.")
                        else:
                            column.image(chip, caption="False colour: NIR, red, SWIR", use_container_width=True)
                    st.caption(f"{point_id} · {point.stratum} · model class: {point.predicted_label} · {float(point.longitude):.5f}, {float(point.latitude):.5f}")
                    with st.form(f"save_review_{state_hash}_{point_id}"):
                        reviewer = st.text_input("Reviewer name or code")
                        label = st.selectbox("Reference label", ["change", "no_change", "unsure"])
                        change_type = st.selectbox("Change type", ["vegetation_loss", "built_up", "other", "none", "unsure"])
                        confidence = st.select_slider("Confidence in interpretation", options=[1, 2, 3, 4, 5], value=3)
                        notes = st.text_area("Review notes")
                        imagery_source = st.text_input("Reference imagery or field source")
                        imagery_date = st.date_input("Reference date", value=past_date)
                        saved = st.form_submit_button("Save this review")
                    if saved:
                        if not reviewer.strip():
                            st.error("Enter a reviewer name or code before saving.")
                        else:
                            labels_path = validation_dir / "reviewed_labels.csv"
                            if labels_path.is_file():
                                reviewed = pd.read_csv(labels_path, keep_default_na=False)
                                reviewed = reviewed.loc[reviewed.sample_id.astype(str) != point_id]
                            else:
                                reviewed = pd.DataFrame(columns=review_points.columns)
                            record = point.to_dict()
                            record.update({"reviewer": reviewer.strip(), "label": label, "change_type": change_type,
                                           "confidence": confidence, "notes": notes, "imagery_source": imagery_source,
                                           "imagery_date": imagery_date.isoformat()})
                            reviewed = pd.concat([reviewed, pd.DataFrame([record])], ignore_index=True)
                            with atomic_path(labels_path) as temporary:
                                reviewed.to_csv(temporary, index=False)
                            st.success(f"Saved {len(reviewed)} of {len(review_points)} sample reviews.")
                            try:
                                interactive_report = summarize_validation(labels_path, report_path, design_json)
                                review_digest = hashlib.sha256(labels_path.read_bytes() + b"\0" + design_json.read_bytes()).hexdigest()
                                with atomic_path(digest_path) as temporary:
                                    temporary.write_text(review_digest, encoding="utf-8")
                                update_validation_status(run_directory, "Independent reviewer labels supplied through the in-app point review; area-adjusted report available. Subject to sampling and reference-data limitations.", report_path)
                                st.session_state[f"interactive_review_{state_hash}"] = interactive_report
                                st.success("Area-adjusted report refreshed from the saved reviewer labels.")
                            except ValueError as exc:
                                st.info(f"The report will be available when the required non-empty strata have enough reviewed labels: {exc}")

            labels_upload = st.file_uploader("Completed reviewer labels (CSV or GeoJSON)", type=["csv", "geojson"], key=f"review_labels_{_parameter_hash(parameters)}")
            design_upload = st.file_uploader("Matching sample design JSON", type=["json"], key=f"review_design_{_parameter_hash(parameters)}")
            uploaded_label_bytes = labels_upload.getvalue() if labels_upload is not None else None
            uploaded_design_bytes = design_upload.getvalue() if design_upload is not None else (design_json.read_bytes() if design_json.exists() else b"")
            if uploaded_label_bytes is not None:
                digest = hashlib.sha256()
                digest.update(uploaded_label_bytes)
                digest.update(b"\0")
                digest.update(uploaded_design_bytes)
                uploaded_digest = digest.hexdigest()
            else:
                uploaded_digest = None
            report_is_current = _review_report_matches(report_path, digest_path, uploaded_digest)
            stored_digest = digest_path.read_text(encoding="utf-8").strip() if digest_path.is_file() else ""
            if not report_is_current:
                st.warning("Change map not independently validated.")
                if report_path.exists() and uploaded_digest and uploaded_digest != stored_digest:
                    st.caption("The uploaded file differs from the labels used for the saved report. Build a new report to replace it.")
            if labels_upload is not None and st.button("Build area-adjusted validation report"):
                try:
                    validation_dir.mkdir(parents=True, exist_ok=True)
                    suffix = ".geojson" if labels_upload.name.lower().endswith(".geojson") else ".csv"
                    labels_path = validation_dir / f"reviewed_labels{suffix}"
                    with atomic_path(labels_path) as temporary:
                        temporary.write_bytes(uploaded_label_bytes)
                    if design_upload is not None:
                        uploaded_design_path = validation_dir / "uploaded_validation_sample_design.json"
                        with atomic_path(uploaded_design_path) as temporary:
                            temporary.write_bytes(design_upload.getvalue())
                    else:
                        uploaded_design_path = design_json if design_json.exists() else None
                    report = summarize_validation(labels_path, report_path, uploaded_design_path)
                    with atomic_path(digest_path) as temporary:
                        temporary.write_text(uploaded_digest, encoding="utf-8")
                    status = "Independent reviewer labels supplied; area-adjusted report available. Review conclusions remain subject to sampling and reference-data limitations."
                    update_validation_status(run_directory, status, report_path)
                    report_is_current = True
                    st.success("Area-adjusted reviewer report created. This is an independent reference-label assessment, not a legal determination.")
                except (ValueError, OSError, json.JSONDecodeError) as exc:
                    st.error(f"Validation report could not be created: {exc}")
            if report_is_current:
                try:
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    st.metric("Reviewed samples", f"{report['records']:,}")
                    st.metric("Reviewer count", f"{report['reviewer_count']:,}")
                    st.caption(report.get("estimation_method", ""))
                    for scenario_name, scenario in report.get("unsure_scenarios", {}).items():
                        st.markdown("#### " + scenario_name.replace("_", " ").title())
                        st.metric("Area-adjusted overall accuracy", f"{scenario['overall_accuracy']['estimate']:.1%}")
                        metric_rows = []
                        for class_name, values in scenario["class_metrics"].items():
                            metric_rows.append({
                                "Reference class": class_name,
                                "Precision / user's accuracy": values["precision_user_accuracy"]["estimate"],
                                "Recall / producer's accuracy": values["recall_producer_accuracy"]["estimate"],
                                "F1": values["f1"]["estimate"],
                                "Estimated reference area (ha)": scenario["estimated_reference_area_ha"][class_name]["estimate"],
                                "Area 95% CI (ha)": scenario["estimated_reference_area_ha"][class_name]["ci95"],
                            })
                        st.dataframe(pd.DataFrame(metric_rows), hide_index=True, use_container_width=True)
                    st.info("Low-coverage pixels remain a separate unclassified stratum. They are not treated as no change.")
                except (OSError, KeyError, json.JSONDecodeError, TypeError) as exc:
                    st.error(f"Saved validation report could not be displayed: {exc}")
        st.caption(f"Sentinel-2 comparison · {parameters['past_date']} vs {parameters['current_date']} · {scale} m analysis grid")
        st.caption("The map, change polygons, area summary, and downloads use these comparison dates. Live imagery adaptively widens 31→61→91 days; demo mode uses illustrative synthetic imagery.")
        st.write("Red outlines mark candidate vegetation loss. Amber outlines mark candidate built-up or quarrying change. Seasonal dryness, fire, shadows, and quarrying can also cause changes.")
        hansen_path = screening_directory / "hansen_comparison.json"
        if hansen_path.is_file():
            try:
                hansen = json.loads(hansen_path.read_text(encoding="utf-8"))
                if hansen.get("status") == "available":
                    st.markdown("#### Hansen 2023–2024 dataset comparison")
                    hansen_cols = st.columns(2)
                    hansen_cols[0].metric("Precision vs Hansen", f"{100 * hansen['precision_vs_hansen']:.2f}%")
                    hansen_cols[1].metric("Recall vs Hansen", f"{100 * hansen['recall_vs_hansen']:.2f}%")
                    st.caption(f"{hansen.get('valid_comparison_pixels', 0):,} valid pixels. Hansen is a comparison dataset, not field truth; precision and recall depend on differing date windows and change definitions.")
                else:
                    st.caption("Hansen 2023–2024 comparison is unavailable for this run; it is not substituted with synthetic reference labels.")
            except (OSError, json.JSONDecodeError) as exc:
                st.warning(f"Hansen comparison could not be shown: {exc}")
        _render_map(bundle, screening, probability_path, float(medium_threshold), float(high_threshold), show_boundaries, historical_only=True, show_low_coverage=show_low_coverage)
        st.dataframe(pd.DataFrame([
            {"Change type": "Candidate vegetation loss", "Area (ha)": round(loss_ha, 2), "Polygons": len(screening.vegetation_loss)},
            {"Change type": "Candidate built-up / quarrying", "Area (ha)": round(built_ha, 2), "Polygons": len(screening.new_built_up)},
        ]), hide_index=True, use_container_width=True)
        persistence_path = screening_directory / "persistence_summary.json"
        if persistence_path.is_file():
            try:
                persistence = json.loads(persistence_path.read_text(encoding="utf-8"))
                if persistence.get("status") == "available":
                    st.markdown("#### Annual persistence check")
                    st.caption(persistence.get("warning", ""))
                    persistence_rows = []
                    for label, key in (("Vegetation loss", "vegetation_loss"), ("Built-up", "new_built_up")):
                        row = persistence[key]
                        disappeared = row["disappeared_pixels"] / max(row["original_pixels"], 1)
                        persistence_rows.append({"Candidate type": label, "Initial area (ha)": row["original_area_ha"],
                                                 "Persistent area (ha)": row["persistent_area_ha"],
                                                 "Disappeared under persistence": f"{disappeared:.1%}"})
                    st.dataframe(pd.DataFrame(persistence_rows), hide_index=True, use_container_width=True)
                    st.caption("Persistence requires an endpoint detection plus at least one earlier annual detection. This is not independent confirmation.")
                else:
                    st.info("Annual persistence unavailable: required year composites are missing.")
            except (OSError, KeyError, json.JSONDecodeError, TypeError) as exc:
                st.warning(f"Persistence diagnostics could not be displayed: {exc}")
        sensitivity_path = screening_directory / "threshold_sensitivity.json"
        if sensitivity_path.is_file():
            with st.expander("Threshold sensitivity (exploratory MAD sweep)"):
                try:
                    sensitivity = json.loads(sensitivity_path.read_text(encoding="utf-8"))
                    st.caption("Robust median/MAD cutoffs show how candidate counts vary; configured map thresholds remain unchanged.")
                    st.dataframe(pd.DataFrame(sensitivity.get("sensitivity_sweep", [])), hide_index=True, use_container_width=True)
                except (OSError, json.JSONDecodeError, TypeError) as exc:
                    st.warning(f"Threshold sensitivity could not be displayed: {exc}")
        cause_rows = _cause_display_rows(screening.vegetation_loss, screening.new_built_up)
        if cause_rows:
            st.markdown("#### Candidate cause notes")
            st.dataframe(pd.DataFrame(cause_rows), hide_index=True, use_container_width=True)
            st.caption("Cause notes are rule-based and uncalibrated. FIRMS unavailability means fire absence is unknown; dNBR/B12 may also be unavailable. Review imagery or field evidence before assigning a cause.")
        st.download_button("Download change summary CSV", _change_summary_csv(screening, run_config), "change_summary.csv", "text/csv")
        for label, filename in (("Vegetation change GeoJSON", "vegetation_loss.geojson"), ("Built-up change GeoJSON", "new_built_up.geojson")):
            path = screening_directory / filename
            if path.exists():
                st.download_button(f"Download {label}", path.read_bytes(), filename, "application/geo+json", key=f"download_{filename}")
    with tabs[2]:
        if actual_synthetic:
            st.warning(SYNTHETIC_BANNER)
        st.subheader("Relative susceptibility and model notes")
        st.write("The 100-tree Random Forest learns spatial patterns from historical change labels. The relative susceptibility rank helps compare locations for review; it is not a validated 1-year or 3-year forecast.")
        st.caption("Spatial cross-validation uses current OSM road distance only when enabled; the comparison table includes a no-roads ablation. Temporal models exclude roads because dated historical road layers are unavailable.")
        st.caption("Current model inputs can vary with available source data. The chart below shows only features actually used in this run.")
        toa_report = metrics.get("toa_fallback_stratification")
        if toa_report:
            st.markdown("#### TOA fallback stratification")
            st.caption(toa_report.get("interpretation", "Fallback-stratified metrics are descriptive; inspect sample counts."))
            st.caption(toa_report.get("limitations", "Thin strata may be unstable."))
            toa_rows = [
                {"Metric family": "Spatial CV", **row}
                for row in toa_report.get("spatial_cv", [])
            ] + [
                {"Metric family": f"Temporal {row.get('model', '')}", **row}
                for row in toa_report.get("temporal", [])
            ]
            if toa_rows:
                st.dataframe(pd.DataFrame(toa_rows), hide_index=True, use_container_width=True)
            annual_rows = toa_report.get("annual_fallback_share", [])
            if annual_rows:
                with st.expander("Annual TOA fallback shares"):
                    st.dataframe(pd.DataFrame(annual_rows), hide_index=True, use_container_width=True)
        domain_models = metrics.get("separate_domain_models", {})
        if domain_models:
            st.markdown("#### Separate change-type models")
            st.caption("Each domain-specific relative susceptibility rank layer is ranked within its own eligible domain. A nodata pixel means the pixel is outside that model's domain or lacks valid predictor data.")
            st.dataframe(pd.DataFrame([
                {"Model": label.replace("_", " ").title(), "Status": result.get("status", "not recorded"),
                 "Eligible pixels": result.get("domain_pixels"), "Candidate pixels": result.get("positive_pixels")}
                for label, result in domain_models.items()
            ]), hide_index=True, use_container_width=True)
            for label, filename in (("Vegetation-loss relative susceptibility rank GeoTIFF", "vegetation_loss_susceptibility.tif"),
                                    ("Built-up relative susceptibility rank GeoTIFF", "built_up_susceptibility.tif")):
                raster_path = output_directory / filename
                if raster_path.exists():
                    st.download_button(f"Download {label}", raster_path.read_bytes(), filename, "image/tiff", key=f"download_{filename}")
        design = metrics.get("spatial_validation_design", {})
        if design:
            st.caption(f"Spatial validation used {design.get('block_size_m')} m label-patch-derived blocks, a {design.get('buffer_gap_m')} m gap, {design.get('minimum_sample_spacing_m')} m minimum sample spacing, and {design.get('group_kfold_repeats')} repeated grouped CV runs.")
        if importance:
            importance_frame = pd.DataFrame(importance).set_index("driver")
            st.bar_chart(importance_frame[["impurity_importance", "permutation_importance"]])
        else:
            st.info("Feature-importance values are unavailable for this run.")
        uncertainty_path = output_directory / "susceptibility_uncertainty.tif"
        if uncertainty_path.exists():
            st.caption("Uncertainty is the spread (standard deviation) of tree votes in the Random Forest, not a calibrated confidence interval.")
            st.download_button("Download model uncertainty GeoTIFF", uncertainty_path.read_bytes(), "susceptibility_uncertainty.tif", "image/tiff")
        bivariate_path = output_directory / "rank_uncertainty_bivariate.tif"
        if bivariate_path.exists():
            st.caption("Bivariate cells encode low/medium/high relative susceptibility rank crossed with low/medium/high tree-vote spread (nine classes). This is a review-priority layer, not a probability or confidence interval.")
            st.download_button("Download relative susceptibility rank × uncertainty layer", bivariate_path.read_bytes(), "rank_uncertainty_bivariate.tif", "image/tiff")
        m1, m2, m3 = st.columns(3)
        m1.metric("Spatial CV accuracy", _metric_mean_std(metrics, "accuracy"))
        m2.metric("Spatial CV ROC-AUC (mean ± SD)", _metric_mean_std(metrics, "roc_auc"))
        m3.metric("Validation blocks", str(metrics.get("total_blocks", "Unavailable")))
        if metrics.get("low_confidence_validation"):
            st.warning("Few spatial blocks were available, so validation scores may be unstable.")
        if weak_spatial_rank(metrics):
            st.warning(WEAK_RANK_WARNING)
        st.markdown("#### Spatial model and baselines")
        st.dataframe(spatial_comparison_rows(metrics), hide_index=True)
        comparisons = metrics.get("model_comparisons", {})
        if comparisons:
            st.markdown("#### Same-fold baselines and ablations")
            compare_rows = []
            for model_name, score_set in comparisons.items():
                auc = score_set.get("roc_auc", {})
                pr = score_set.get("pr_auc", {})
                capture = score_set.get("top_10pct_capture", {})
                precision_k = score_set.get("precision_at_10pct", {})
                compare_rows.append({"Model / ablation": model_name, "Status": score_set.get("status", "evaluated"), "Note": score_set.get("reason", ""), "ROC-AUC": auc.get("mean"), "PR-AUC": pr.get("mean"), "Top 10% capture": capture.get("mean"), "Precision@10%": precision_k.get("mean")})
            st.dataframe(pd.DataFrame(compare_rows), hide_index=True, use_container_width=True)
            rf_auc = comparisons.get("random_forest_all_features", {}).get("roc_auc", {}).get("mean")
            other_aucs = [v.get("roc_auc", {}).get("mean") for k, v in comparisons.items() if k != "random_forest_all_features" and v.get("roc_auc", {}).get("mean") is not None]
            if rf_auc is not None and other_aucs and rf_auc <= max(other_aucs):
                st.warning("The Random Forest did not outperform every simple baseline on mean spatial-CV ROC-AUC. Treat its relative susceptibility rank cautiously.")
        holdout = metrics.get("holdout", {})
        gain_curve = holdout.get("gain_lift_curve", [])
        if gain_curve:
            st.markdown("#### Held-out gain / lift")
            st.caption("Cumulative capture shows the share of flagged holdout samples found by reviewing the highest relative susceptibility ranks. Labels are screening labels, not independently verified events.")
            gain_frame = pd.DataFrame(gain_curve).set_index("top_fraction")[["cumulative_gain", "lift", "precision_at_fraction"]]
            st.line_chart(gain_frame)
        block_rows = metrics.get("block_size_sensitivity", [])
        if block_rows:
            st.markdown("#### Block-size sensitivity")
            st.dataframe(pd.DataFrame(block_rows), hide_index=True, use_container_width=True)
        temporal = metrics.get("temporal_evaluation")
        if temporal:
            st.markdown("#### 10-year historical transition check")
            st.caption(temporal.get("leakage_note", ""))
            if temporal.get("excluded_temporal_features"):
                st.caption("Temporal leakage safeguard: " + " ".join(item["reason"] for item in temporal["excluded_temporal_features"]))
            if any(value.get("evaluation_strength") == "exploratory" for value in temporal.get("comparisons", {}).values()):
                st.warning("Temporal evaluation is exploratory: fewer than three eligible training pairs were available. Spatial block CV remains the primary model evidence.")
            pair_rows = []
            baseline = metrics.get("three_year_baseline", {}).get("holdout", {})
            if baseline:
                pair_rows.append({
                    "Run": "Current-window spatial baseline",
                    "Status": "ok",
                    "Training pairs": "Current 2023/2026 change labels",
                    "Accuracy": baseline.get("accuracy"), "Precision": baseline.get("precision"),
                    "Recall": baseline.get("recall"), "F1": baseline.get("f1"),
                    "ROC-AUC": baseline.get("roc_auc"),
                    "Confusion matrix [0,1]": json.dumps(baseline.get("confusion_matrix")),
                })
            for comparison, result in temporal.get("comparisons", {}).items():
                pair_rows.append({
                    "Run": "10-year SR + TOA fallback" if comparison == "with_toa_fallback" else "10-year SR-only",
                    "Status": result.get("evaluation_strength", result.get("status", "unavailable")),
                    "Eligible pair lists": (
                        "train: " + ", ".join(result.get("eligible_train_pairs", []))
                        + " | validation: " + ", ".join(result.get("eligible_validation_pairs", []))
                        + " | test: " + ", ".join(result.get("eligible_test_pairs", []))
                    ),
                    "Accuracy": (result.get("test") or {}).get("accuracy"),
                    "Precision": (result.get("test") or {}).get("precision"),
                    "Recall": (result.get("test") or {}).get("recall"),
                    "F1": (result.get("test") or {}).get("f1"),
                    "ROC-AUC": (result.get("test") or {}).get("roc_auc"),
                    "Confusion matrix [0,1]": json.dumps((result.get("test") or {}).get("confusion_matrix")),
                })
            if pair_rows:
                st.dataframe(pd.DataFrame(pair_rows), hide_index=True, use_container_width=True)
            st.caption("Baseline spatial holdout and temporal 2023→2026 test scores use different split designs; compare them as context, not as a controlled accuracy gain.")
            with st.expander("Annual SR and TOA image coverage"):
                try:
                    coverage = json.loads(bundle.annual_coverage_path.read_text(encoding="utf-8"))
                    coverage_rows = [{"Year": year, **values} for year, values in coverage.get("years", {}).items()]
                    if coverage_rows:
                        st.dataframe(pd.DataFrame(coverage_rows), hide_index=True, use_container_width=True)
                except (OSError, json.JSONDecodeError):
                    st.info("Annual coverage details are unavailable for this run.")
            temporal_importance_path = output_directory / "temporal_feature_importance.json"
            if temporal_importance_path.exists():
                temporal_importance = json.loads(temporal_importance_path.read_text(encoding="utf-8"))
                if temporal_importance:
                    st.caption("Historical evaluation feature importance (reported separately for each data-source comparison).")
                    st.dataframe(pd.DataFrame(temporal_importance), hide_index=True, use_container_width=True)
        else:
            st.info("Annual temporal comparison is unavailable; the current spatial relative susceptibility rank is still shown.")
        _render_map(bundle, screening, probability_path, float(medium_threshold), float(high_threshold), show_boundaries, risk_only=True, high_zones=high_zones)
    with tabs[3]:
        if actual_synthetic:
            st.warning(SYNTHETIC_BANNER)
        st.subheader("Priority areas for field review")
        st.write("Use these locations to guide checks, not as enforcement findings. Confirm access, land status, and conditions on the ground.")
        if not high_zones.empty:
            ranked = high_zones.to_crs("EPSG:4326").copy()
            projected_centroids = ranked.geometry.to_crs("EPSG:32643").centroid.to_crs("EPSG:4326")
            ranked["longitude"] = projected_centroids.x
            ranked["latitude"] = projected_centroids.y
            ranked = ranked.sort_values("mean_rank", ascending=False)
            ranked.insert(0, "priority", range(1, len(ranked) + 1))
            fields = ["priority", "latitude", "longitude", "mean_rank", "area_ha", "nearest_road_distance_m", "analysis_boundary_distance_m"]
            st.dataframe(ranked[fields].rename(columns={"mean_rank":"Mean relative susceptibility rank", "area_ha":"Area (ha)", "nearest_road_distance_m":"Nearest current road (m)", "analysis_boundary_distance_m":"Analysis-boundary edge (m)"}), hide_index=True, use_container_width=True)
            st.markdown("#### Polygon evidence card")
            chosen_priority = st.selectbox("High-priority polygon", ranked.priority.tolist(), key=f"evidence_polygon_{state_hash}")
            feature = ranked.loc[ranked.priority == chosen_priority].iloc[0]
            evidence_cols = st.columns(4)
            evidence_cols[0].metric("Area", f"{feature.area_ha:.2f} ha")
            evidence_cols[1].metric("Mean relative susceptibility rank", f"{feature.mean_rank:.1f}/100")
            evidence_cols[2].metric("Nearest road", f"{feature.nearest_road_distance_m:.0f} m" if pd.notna(feature.nearest_road_distance_m) else "Unavailable")
            evidence_cols[3].metric("Boundary edge", f"{feature.analysis_boundary_distance_m:.0f} m" if pd.notna(feature.analysis_boundary_distance_m) else "Unavailable")
            series = _polygon_ndvi_series(feature.geometry, bundle.annual_directory)
            if not series.empty:
                st.line_chart(series.set_index("year")["mean_ndvi"])
                st.caption("Mean NDVI from Jan–Apr annual composites inside this mapped priority polygon; a trend can reflect drought, seasonal variation, or disturbance.")
            else:
                st.info("Annual NDVI history is unavailable for this polygon.")
            reviewed_path = output_directory / "validation" / "reviewed_labels.csv"
            if reviewed_path.is_file():
                reviewed = pd.read_csv(reviewed_path, keep_default_na=False)
                st.caption(f"Review status: {len(reviewed)} point review(s) saved in this run; point-to-polygon linkage is not asserted by the report.")
            else:
                st.caption("Review status: no in-app reference labels saved for this run.")
            st.caption("Cause remains undetermined without independent fire, quarry, construction, and reference-imagery evidence.")
        else:
            st.info("No polygons meet the current high-priority cutoff.")
        high_geojson = output_directory / "high_susceptibility_zones.geojson"
        if high_geojson.exists():
            downloads = st.columns(3)
            downloads[0].download_button("Download high-priority GeoJSON", high_geojson.read_bytes(), "high_susceptibility_zones.geojson", "application/geo+json")
            try:
                clipped_kml = zones_to_kml(high_zones, boundary=study_boundary(bundle.boundaries_path))
                downloads[1].download_button("Download high-priority KML", clipped_kml, "high_susceptibility_zones.kml", "application/vnd.google-earth.kml+xml")
            except (OSError, ValueError) as exc:
                downloads[1].warning(f"KML export unavailable: {exc}")
            downloads[2].download_button("Download GPX patrol points", zones_to_gpx(high_zones), "high_susceptibility_patrol_points.gpx", "application/gpx+xml")
            st.download_button("Download one-page field brief (PDF)", patrol_brief_pdf(high_zones, metrics=metrics), "bannerghatta_field_brief.pdf", "application/pdf")
        st.caption("Road distances use the current OSM snapshot; boundary distances use the 5 km analysis-buffer edge. Neither is an official access or legal-boundary determination.")
    render_forecast_tabs(tabs[4:])
    with st.expander("Rainfall context and interpretation"):
        try:
            rainfall = json.loads(bundle.rainfall_path.read_text(encoding="utf-8"))
            st.write(f"Rainfall totals: past {rainfall['past']['total_mm']:.1f} mm · present {rainfall['present']['total_mm']:.1f} mm · difference {rainfall['percent_difference']:.1f}%.")
            if rainfall.get("drought_confounding_warning"):
                st.warning("Rainfall differed substantially between periods; drought may contribute to apparent vegetation change.")
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            st.warning(f"Rainfall context is unavailable: {exc}")
        st.warning(DISCLAIMER)


if __name__ == "__main__":
    main()
