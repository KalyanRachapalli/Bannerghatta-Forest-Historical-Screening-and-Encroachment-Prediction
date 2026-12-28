"""Reproducibility manifests and provenance metadata for one application run."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
import tempfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import geopandas as gpd
import rasterio
from rasterio.features import geometry_mask

from config import DATASET_VERSION_KEY, PIPELINE_SCHEMA_VERSION
from gee_pipeline import seasonal_offset_days

DISCLAIMER = (
    "Screening and decision-support only; detected change is not confirmed encroachment. "
    "The 5 km buffer is an analytical proxy, not the legally notified ESZ. "
    "No independent reference labels are connected unless the validation report says so."
)
BOUNDARY_NOTE = "5 km analytical buffer (ESZ proxy); not the legally notified MoEFCC ESZ."


def _versions() -> dict[str, str | None]:
    names = ("numpy", "pandas", "rasterio", "geopandas", "shapely", "pyproj", "scikit-learn", "streamlit", "earthengine-api")
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git_info(root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True).stdout.strip())
        return {"commit": commit, "working_tree_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "working_tree_dirty": None, "status": "git metadata unavailable; directory is not a Git checkout"}


def _quality_summary(bundle) -> dict[str, Any]:
    path = bundle.quality_path
    if not path.exists():
        return {"status": "unavailable"}
    boundaries = gpd.read_file(bundle.boundaries_path)
    with rasterio.open(path) as source:
        rows = boundaries.loc[boundaries["name"].isin(["official_esz_boundary", "analytical_buffer_5km"])] if "name" in boundaries else boundaries.iloc[0:0]
        if rows.empty:
            return {"status": "unavailable", "reason": "analysis boundary missing"}
        inside = geometry_mask([rows.to_crs(source.crs).geometry.union_all()], out_shape=(source.height, source.width), transform=source.transform, invert=True)
        if not inside.any():
            return {"status": "unavailable", "reason": "analysis boundary does not intersect the quality raster"}
        summary: dict[str, Any] = {"status": "available"}
        for label, low_band, window_band in (("first", 2, 3), ("second", 5, 6)):
            low = source.read(low_band) > 0.5
            if source.nodata is not None:
                low |= source.read(low_band) == source.nodata
            windows = source.read(window_band)
            summary[f"{label}_low_coverage_percent"] = float(low[inside].mean() * 100.0)
            summary[f"{label}_window_use_percent"] = {
                str(days): float((windows[inside] == days).mean() * 100.0) for days in (31, 61, 91)
            }
        return summary


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_records(paths: list[Path]) -> list[dict[str, Any]]:
    records = []
    for path in sorted({p.resolve() for p in paths if p.exists()}):
        records.append({"path": str(path), "size_bytes": path.stat().st_size, "sha256": _sha256(path)})
    return records


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Replace a JSON manifest atomically so an interrupted run cannot truncate it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".part", delete=False) as stream:
            temporary_name = stream.name
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        Path(temporary_name).replace(path)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _comparison_windows(center: date | None) -> list[dict[str, str | int]]:
    """Describe the exact inclusive calendar windows considered by the adaptive composite."""
    if center is None:
        return []
    result = []
    for days in (31, 61, 91):
        half = (days - 1) // 2
        start = center - timedelta(days=half)
        end_inclusive = center + timedelta(days=days - half - 1)
        result.append({"window_days": days, "start_inclusive": start.isoformat(), "end_inclusive": end_inclusive.isoformat()})
    return result


def _windows_used(center: date | None, quality: dict[str, Any], period: str) -> list[dict[str, Any]]:
    """Pair each actual selected adaptive window with its observed pixel share."""
    if center is None:
        return []
    usage = quality.get(f"{period}_window_use_percent", {})
    result = []
    for window in _comparison_windows(center):
        percent = float(usage.get(str(window["window_days"]), 0.0))
        if percent > 0:
            result.append({**window, "pixel_share_percent": percent})
    return result


def _provenance(config: dict[str, Any]) -> dict[str, str]:
    boundary = config.get("boundary", {})
    return {
        "DISCLAIMER": DISCLAIMER,
        "RUN_MODE": str(config["mode"]),
        "COMPARISON_DATES": json.dumps(config.get("actual_comparison_dates", {}), sort_keys=True),
        "BOUNDARY_NOTE": str(boundary.get("wording", BOUNDARY_NOTE)),
        "VALIDATION_STATUS": str(config["validation_status"]),
    }


def _tag_geotiffs(paths: list[Path], tags: dict[str, str]) -> None:
    for path in paths:
        if not path.exists() or path.suffix.lower() not in {".tif", ".tiff"}:
            continue
        try:
            with rasterio.open(path, "r+") as dataset:
                dataset.update_tags(**tags)
        except (OSError, rasterio.errors.RasterioError):
            continue


def _tag_geojson(paths: list[Path], tags: dict[str, str]) -> None:
    from atomic_io import atomic_path

    for path in paths:
        if not path.exists() or path.suffix.lower() != ".geojson":
            continue
        frame = gpd.read_file(path)
        for key, value in tags.items():
            frame[key.lower()] = value
        with atomic_path(path) as temporary:
            frame.to_file(temporary, driver="GeoJSON")


def add_csv_provenance(path: Path, config: dict[str, Any]) -> None:
    """Add a parseable comment line to a generated CSV, without duplicating it."""
    from atomic_io import atomic_path
    path = Path(path)
    if not path.exists():
        return
    content = path.read_text(encoding="utf-8")
    if content.startswith("# RUN_METADATA:"):
        _, _, content = content.partition("\n")
    comment = "# RUN_METADATA: " + json.dumps(_provenance(config), sort_keys=True, separators=(",", ":"))
    with atomic_path(path) as temporary:
        temporary.write_text(comment + "\n" + content, encoding="utf-8")


def csv_provenance_comment(config: dict[str, Any]) -> str:
    """Return a CSV comment header for download data assembled in memory."""
    return "# RUN_METADATA: " + json.dumps(_provenance(config), sort_keys=True, separators=(",", ":"))


def tag_run_artifact(path: Path, run_directory: Path) -> None:
    """Apply current run provenance to one artifact generated after the pipeline run."""
    config_path = Path(run_directory) / "run_config.json"
    path = Path(path)
    if not path.exists() or not config_path.exists():
        return
    config = json.loads(config_path.read_text(encoding="utf-8"))
    tags = _provenance(config)
    if path.suffix.lower() == ".geojson":
        _tag_geojson([path], tags)
    elif path.suffix.lower() in {".tif", ".tiff"}:
        _tag_geotiffs([path], tags)
    elif path.suffix.lower() == ".csv":
        add_csv_provenance(path, config)
    manifest_path = Path(run_directory) / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifact_path = path.resolve()
        artifacts = [item for item in manifest.get("artifacts", []) if Path(item.get("path", "")).resolve() != artifact_path]
        artifacts.extend(_artifact_records([path]))
        manifest["artifacts"] = artifacts
        _write_json_atomic(manifest_path, manifest)


def write_run_metadata(
    run_directory: Path,
    parameters: dict[str, Any],
    bundle,
    screening,
    settings,
    validation_status: str = "Change map not independently validated; no reviewer labels supplied.",
) -> tuple[Path, Path]:
    """Write run_config.json and run_manifest.json and annotate generated artifacts."""
    run_directory = Path(run_directory)
    run_directory.mkdir(parents=True, exist_ok=True)
    mode = str(parameters.get("data_mode") or ("synthetic" if parameters.get("synthetic", False) else "live"))
    input_bundle_mode = None
    if mode == "precomputed":
        try:
            with rasterio.open(bundle.stack_path) as input_stack:
                input_bundle_mode = input_stack.tags().get("RUN_MODE", "unknown")
        except (OSError, rasterio.errors.RasterioError):
            input_bundle_mode = "unknown"
    past_text = str(parameters.get("past_date", ""))
    selected_current = str(parameters.get("selected_current_date", parameters.get("current_date", "")))
    actual_current = str(parameters.get("current_date", selected_current))
    same_season = bool(parameters.get("same_season", False))
    past_date = date.fromisoformat(past_text) if past_text else None
    current_date = date.fromisoformat(actual_current) if actual_current else None
    seasonal_offset = seasonal_offset_days(past_date, current_date) if past_date and current_date else None
    monsoon_warning = bool(past_date and past_date.month in (6, 7, 8, 9) or current_date and current_date.month in (6, 7, 8, 9))
    quality = _quality_summary(bundle)
    annual_coverage = {}
    if bundle.annual_coverage_path.exists():
        try:
            annual_coverage = json.loads(bundle.annual_coverage_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            annual_coverage = {"status": "unreadable"}
    rainfall_context = {}
    try:
        rainfall_context = json.loads(bundle.rainfall_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        rainfall_context = {"status": "unavailable"}
    low_pct = max(float(quality.get("first_low_coverage_percent", 0)), float(quality.get("second_low_coverage_percent", 0)))
    boundary_names: set[str] = set()
    try:
        boundary_frame = gpd.read_file(bundle.boundaries_path)
        if "name" in boundary_frame:
            boundary_names = set(boundary_frame["name"].astype(str))
    except (OSError, ValueError):
        boundary_names = set()
    official_esz = "official_esz_boundary" in boundary_names
    official_esz_path = getattr(settings, "official_esz_path", None)
    official_esz_sha256 = (
        _sha256(Path(official_esz_path))
        if official_esz and official_esz_path is not None and Path(official_esz_path).is_file()
        else None
    )
    thresholds = {"dndvi": float(parameters.get("dndvi", -0.15)), "dndbi": float(parameters.get("dndbi", 0.10)),
                  "medium_risk_percent": float(parameters.get("medium_threshold", 40)), "high_risk_percent": float(parameters.get("high_threshold", 70))}
    actual_dates = {"first": past_text, "second": actual_current}
    config = {
        "pipeline_schema_version": PIPELINE_SCHEMA_VERSION,
        "dataset_version_key": DATASET_VERSION_KEY,
        "mode": mode,
        "input_bundle_mode": input_bundle_mode,
        "input_bundle_directory": str(bundle.directory.resolve()) if mode == "precomputed" else None,
        "selected_dates": {"first": past_text, "second": selected_current},
        "actual_comparison_dates": actual_dates,
        "adaptive_composite_candidate_windows": {
            "first_date": _comparison_windows(past_date),
            "second_date": _comparison_windows(current_date),
        },
        "actual_composite_windows_used": {
            "first_date": _windows_used(past_date, quality, "first"),
            "second_date": _windows_used(current_date, quality, "second"),
            "note": "Pixel shares come from the aligned per-pixel quality sidecar; synthetic-mode values are illustrative.",
        },
        "same_season_mode": same_season,
        "compositing": {
            "source": "COPERNICUS/S2_SR_HARMONIZED" if mode == "live" else ("precomputed local bundle; see input provenance" if mode == "precomputed" else "illustrative synthetic arrays"),
            "adaptive_windows_days": [31, 61, 91],
            "minimum_clear_observations_per_pixel": 3,
            "quality_summary": quality,
            "annual_sr_toa_coverage": annual_coverage,
        },
        "thresholds": thresholds,
        "model": {
            "name": "RandomForestClassifier",
            "trees": 100,
            "training_sample_target": int(parameters.get("samples", 0)),
            "current_osm_road_distance_included": bool(parameters.get("include_osm_roads", True)),
            "temporal_transition_years": int(parameters.get("transition_years", 2)),
            "spatial_cv_primary_evidence": True,
            "temporal_road_distance_excluded": True,
        },
        "indices": ["NDVI", "NDBI"],
        "masks": {"sentinel2_scl_excluded": [0, 1, 3, 7, 8, 9, 10, 11], "low_coverage_below_observations": 3},
        "boundary": {"source": "user-supplied official ESZ GeoJSON" if official_esz else "WCMC/WDPA/current/polygons + analytical buffer",
                     "analysis_buffer_m": int(settings.buffer_meters) if not official_esz else None,
                     "official_esz_mask_applied": official_esz,
                     "official_esz_sha256": official_esz_sha256,
                     "wording": "Official ESZ boundary mask applied from supplied GeoJSON." if official_esz else BOUNDARY_NOTE},
        "grid": {"crs": settings.target_crs, "scale_m": int(settings.scale_meters), "nodata": float(settings.nodata)},
        "random_seeds": {"model": 42, "review_sample_default": 42},
        "warnings": {
            "seasonal_offset_days": seasonal_offset,
            "seasonal_offset_warning": bool(seasonal_offset is not None and seasonal_offset > 45 and not same_season),
            "monsoon_warning": monsoon_warning,
            "low_coverage_warning": bool(low_pct >= 20),
            "rainfall_drought_confounding_warning": bool(rainfall_context.get("drought_confounding_warning", False)),
        },
        "screening_summary": {
            "vegetation_loss_area_ha": float(screening.vegetation_loss["area_ha"].sum()) if not screening.vegetation_loss.empty else 0.0,
            "new_built_up_area_ha": float(screening.new_built_up["area_ha"].sum()) if not screening.new_built_up.empty else 0.0,
            "vegetation_loss_polygons": len(screening.vegetation_loss),
            "new_built_up_polygons": len(screening.new_built_up),
        },
        "artifact_contract": ["aoi_stack.tif (8 bands)", "aoi_boundaries.geojson", "osm_roads.geojson", "rainfall_context.json"],
        "validation_status": validation_status,
        "disclaimer": DISCLAIMER,
    }
    git = _git_info(Path(__file__).resolve().parent)
    versions = _versions()
    dataset_ids = (
        ["synthetic_data.py (deterministic offline demonstration)"] if mode == "synthetic" else (["user-supplied local artifact bundle; source provenance not independently verified"] if mode == "precomputed" else [
            "COPERNICUS/S2_SR_HARMONIZED", "COPERNICUS/S2_HARMONIZED (annual TOA fallback)",
            "WCMC/WDPA/current/polygons", "NASA/NASADEM_HGT/001",
            "UMD/hansen/global_forest_change_2025_v1_13", "UCSB-CHG/CHIRPS/DAILY", "OpenStreetMap via OSMnx",
        ])
    )
    reflectance_health = {}
    health_path = bundle.directory / "reflectance_health.json"
    if health_path.is_file():
        try:
            reflectance_health = json.loads(health_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            reflectance_health = {"status": "unreadable"}
    manifest = {
        "manifest_version": 1,
        "pipeline_schema_version": PIPELINE_SCHEMA_VERSION,
        "dataset_version_key": DATASET_VERSION_KEY,
        "mode": mode,
        "input_bundle_mode": input_bundle_mode,
        "input_bundle_directory": str(bundle.directory.resolve()) if mode == "precomputed" else None,
        "run_config": "run_config.json",
        "git": git,
        "package_versions": versions,
        "dataset_ids": dataset_ids,
        "validation_status": validation_status,
        "disclaimer": DISCLAIMER,
        "boundary_wording": config["boundary"]["wording"],
        "actual_comparison_dates": actual_dates,
        "adaptive_composite_quality_summary": quality,
        "annual_sr_toa_coverage": annual_coverage,
        "live_reflectance_health": reflectance_health,
        "rainfall_context": rainfall_context,
        "warnings": config["warnings"],
    }
    tags = _provenance(config)
    geojson_paths = ([] if mode == "precomputed" else [bundle.boundaries_path, bundle.roads_path]) + list(run_directory.rglob("*.geojson"))
    geojson_paths = list({path.resolve() for path in geojson_paths})
    raster_paths = ([] if mode == "precomputed" else [bundle.stack_path, bundle.quality_path, *bundle.annual_directory.rglob("*.tif")]) + list(run_directory.rglob("*.tif"))
    raster_paths = list({path.resolve() for path in raster_paths})
    _tag_geojson(geojson_paths, tags)
    _tag_geotiffs(raster_paths, tags)
    csv_paths = list(run_directory.rglob("*.csv"))
    for csv_path in csv_paths:
        add_csv_provenance(csv_path, config)
    records = _artifact_records([
        path for path in run_directory.rglob("*")
        if path.is_file() and path.name not in {"run_config.json", "run_manifest.json", "run_metadata.json"}
    ])
    manifest["artifacts"] = records
    _write_json_atomic(run_directory / "run_config.json", config)
    _write_json_atomic(run_directory / "run_manifest.json", manifest)
    _write_json_atomic(run_directory / "run_metadata.json", config)
    return run_directory / "run_config.json", run_directory / "run_manifest.json"


def update_validation_status(run_directory: Path, status: str, report_path: Path | None = None) -> None:
    """Update the run record and GeoTIFF/GeoJSON tags after reviewer labels arrive."""
    root = Path(run_directory)
    config_path, manifest_path = root / "run_config.json", root / "run_manifest.json"
    if not config_path.exists() or not manifest_path.exists():
        return
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config["validation_status"] = status
    if report_path:
        config["validation_report"] = str(Path(report_path).resolve())
    manifest["validation_status"] = status
    if report_path:
        manifest["validation_report"] = str(Path(report_path).resolve())
    _write_json_atomic(config_path, config)
    _write_json_atomic(root / "run_metadata.json", config)
    tags = _provenance(config)
    _tag_geojson(list(root.rglob("*.geojson")), tags)
    _tag_geotiffs(list(root.rglob("*.tif")), tags)
    for csv_path in root.rglob("*.csv"):
        add_csv_provenance(csv_path, config)
    manifest["artifacts"] = _artifact_records([
        path for path in root.rglob("*")
        if path.is_file() and path.name not in {"run_config.json", "run_manifest.json", "run_metadata.json"}
    ])
    _write_json_atomic(manifest_path, manifest)
