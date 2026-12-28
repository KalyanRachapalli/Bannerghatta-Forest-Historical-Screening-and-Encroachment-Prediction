"""Optional B12/dNBR and NASA FIRMS evidence for cautious patch notes."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import Point

from atomic_io import atomic_path

LOGGER = logging.getLogger(__name__)
CAUSE_SIDECAR_SCHEMA = "1.0"
FIRMS_SOURCES = ("VIIRS_SNPP_SP", "MODIS_SP")


def build_dnbr_sidecar(annual_directory: Path, output_directory: Path,
                       past_year: int = 2023, present_year: int = 2026) -> dict[str, Any]:
    """Write a three-band B12/dNBR sidecar when annual B12 is available."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    destination = output_directory / "cause_evidence.tif"
    schema_path = output_directory / "cause_evidence_schema.json"
    sources = [Path(annual_directory) / f"annual_{year}.tif" for year in (past_year, present_year)]
    try:
        with rasterio.open(sources[0]) as past, rasterio.open(sources[1]) as present:
            if past.count < 6 or present.count < 6:
                raise ValueError("annual composites do not include B12 (band 6)")
            if (past.width, past.height, past.transform, past.crs) != (present.width, present.height, present.transform, present.crs):
                raise ValueError("past and present annual composites are not grid-aligned")
            nodata = float(past.nodata if past.nodata is not None else -9999)
            b8_past, b12_past = past.read(2).astype("float32"), past.read(6).astype("float32")
            b8_present, b12_present = present.read(2).astype("float32"), present.read(6).astype("float32")
            valid = np.all(np.isfinite([b8_past, b12_past, b8_present, b12_present]), axis=0)
            valid &= (b8_past != nodata) & (b12_past != nodata) & (b8_present != nodata) & (b12_present != nodata)
            den_past, den_present = b8_past + b12_past, b8_present + b12_present
            valid &= (np.abs(den_past) > 1e-6) & (np.abs(den_present) > 1e-6)
            nbr_past = np.divide(b8_past - b12_past, den_past, out=np.full_like(b8_past, nodata), where=valid)
            nbr_present = np.divide(b8_present - b12_present, den_present, out=np.full_like(b8_present, nodata), where=valid)
            # Standard dNBR sign: pre-fire NBR minus present NBR.
            dnbr = np.where(valid, nbr_past - nbr_present, nodata).astype("float32")
            profile = past.profile.copy()
            profile.update(count=3, dtype="float32", nodata=nodata, compress="deflate")
            with atomic_path(destination) as temporary, rasterio.open(temporary, "w", **profile) as output:
                output.write(b12_past, 1)
                output.write(b12_present, 2)
                output.write(dnbr, 3)
                output.set_band_description(1, "b12_past")
                output.set_band_description(2, "b12_present")
                output.set_band_description(3, "dnbr_past_minus_present")
                output.update_tags(schema_version=CAUSE_SIDECAR_SCHEMA, past_year=past_year,
                                   present_year=present_year, core_stack_unchanged="true")
    except (OSError, ValueError, rasterio.errors.RasterioError) as exc:
        status = {"schema_version": CAUSE_SIDECAR_SCHEMA, "status": "unavailable",
                  "reason": str(exc), "core_stack_unchanged": True}
        with atomic_path(schema_path) as temporary:
            temporary.write_text(json.dumps(status, indent=2), encoding="utf-8")
        return status
    status = {"schema_version": CAUSE_SIDECAR_SCHEMA, "status": "available",
              "path": destination.name, "bands": ["b12_past", "b12_present", "dnbr_past_minus_present"],
              "past_year": past_year, "present_year": present_year, "core_stack_unchanged": True}
    with atomic_path(schema_path) as temporary:
        temporary.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


def _parse_firms_csv(text: str, start: date, end: date) -> list[dict[str, Any]]:
    detections = []
    reader = csv.DictReader(io.StringIO(text))
    required = {"latitude", "longitude", "acq_date"}
    if not reader.fieldnames or not required.issubset(reader.fieldnames):
        raise ValueError("FIRMS response did not contain the required CSV columns")
    for row in reader:
        try:
            acquired = date.fromisoformat(row["acq_date"][:10])
            longitude, latitude = float(row["longitude"]), float(row["latitude"])
        except (KeyError, TypeError, ValueError):
            continue
        if start <= acquired <= end:
            detections.append({"date": acquired.isoformat(), "longitude": longitude,
                               "latitude": latitude, "source": row.get("satellite", "FIRMS")})
    return detections


def fetch_firms_detections(bbox: tuple[float, float, float, float], date_ranges: list[tuple[date, date]],
                           cache_directory: Path, *, map_key: str | None = None,
                           sources: tuple[str, ...] = FIRMS_SOURCES) -> dict[str, Any]:
    """Fetch and cache NASA FIRMS CSV detections; absent key/errors stay unavailable."""
    key = (map_key if map_key is not None else os.environ.get("FIRMS_MAP_KEY", "")).strip()
    if not key:
        return {"status": "unavailable", "reason": "FIRMS_MAP_KEY not supplied", "detections": []}
    west, south, east, north = bbox
    if west >= east or south >= north:
        return {"status": "unavailable", "reason": "Invalid FIRMS bounding box", "detections": []}
    cache_directory = Path(cache_directory)
    cache_directory.mkdir(parents=True, exist_ok=True)
    found: dict[tuple[str, str, float, float], dict[str, Any]] = {}
    errors: list[str] = []
    for source in sources:
        for window_start, window_end in date_ranges:
            cursor = window_start
            while cursor <= window_end:
                chunk_end = min(window_end, cursor + timedelta(days=9))
                day_count = (chunk_end - cursor).days + 1
                url = ("https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
                       f"{key}/{source}/{west:.6f},{south:.6f},{east:.6f},{north:.6f}/{day_count}/{cursor.isoformat()}")
                digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
                cache_path = cache_directory / f"{digest}.csv"
                try:
                    if cache_path.is_file():
                        payload = cache_path.read_text(encoding="utf-8")
                    else:
                        with urlopen(url, timeout=30) as response:
                            payload = response.read().decode("utf-8-sig")
                        with atomic_path(cache_path) as temporary:
                            temporary.write_text(payload, encoding="utf-8")
                    for detection in _parse_firms_csv(payload, cursor, chunk_end):
                        identity = (detection["date"], detection["source"], detection["longitude"], detection["latitude"])
                        found[identity] = detection
                except (OSError, HTTPError, URLError, TimeoutError, ValueError) as exc:
                    errors.append(f"{source} {cursor}–{chunk_end}: {exc}")
                cursor = chunk_end + timedelta(days=1)
    detections = list(found.values())
    state = "partial" if errors and detections else "unavailable" if errors else "available"
    return {"status": state,
            "reason": "Some FIRMS requests failed" if errors and detections else "FIRMS request failed" if errors else None,
            "detections": detections, "errors": errors, "sources": list(sources)}


def _dnbr_for_geometry(cause_path: Path | None, geometry: Any, transform: Any,
                       shape_: tuple[int, int], crs: Any) -> float | None:
    if cause_path is None or not Path(cause_path).is_file():
        return None
    from rasterio.features import geometry_mask
    with rasterio.open(cause_path) as source:
        if source.crs != crs or (source.height, source.width, source.transform) != (*shape_, transform):
            return None
        mask = geometry_mask([geometry], out_shape=shape_, transform=transform, invert=True)
        values = source.read(3, masked=True)
        selected = values[mask].compressed()
        if not selected.size:
            return None
        return float(np.median(selected))


def apply_patch_cause_evidence(vector_paths: tuple[Path, Path], boundaries_path: Path,
                               cause_path: Path | None, rainfall_path: Path,
                               date_ranges: list[tuple[date, date]], cache_directory: Path,
                               *, allow_firms: bool = True) -> dict[str, Any]:
    """Join FIRMS/dNBR/rain/persistence/shape evidence to exported patches."""
    boundaries = gpd.read_file(boundaries_path)
    boundary_rows = boundaries.loc[boundaries.get("name", "").isin(["official_esz_boundary", "analytical_buffer_5km"])] if "name" in boundaries else boundaries
    bbox = tuple(float(value) for value in boundary_rows.to_crs("EPSG:4326").total_bounds)
    firms = (fetch_firms_detections(bbox, date_ranges, cache_directory) if allow_firms else
             {"status": "unavailable", "reason": "FIRMS disabled for synthetic inputs", "detections": []})
    fire_points = list(gpd.GeoSeries(
        [Point(row["longitude"], row["latitude"]) for row in firms.get("detections", [])],
        crs="EPSG:4326",
    ).to_crs("EPSG:32643"))
    rain_change = None
    try:
        payload = json.loads(Path(rainfall_path).read_text(encoding="utf-8"))
        rain_change = float(payload["percent_difference"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        pass
    sidecar_status = "unavailable"
    schema_path = Path(cause_path).with_name("cause_evidence_schema.json") if cause_path else None
    if cause_path and Path(cause_path).is_file() and schema_path and schema_path.is_file():
        try:
            if json.loads(schema_path.read_text(encoding="utf-8")).get("status") == "available":
                sidecar_status = "available"
        except (OSError, json.JSONDecodeError):
            pass
    if sidecar_status != "available":
        cause_path = None
    detection_status = firms.get("status", "unavailable")
    transform, grid_shape, raster_crs = None, (0, 0), None
    if cause_path and Path(cause_path).is_file():
        with rasterio.open(cause_path) as raster_context:
            transform = raster_context.transform
            grid_shape = (raster_context.height, raster_context.width)
            raster_crs = raster_context.crs
    for vector_path in vector_paths:
        frame = gpd.read_file(vector_path).to_crs("EPSG:32643")
        causes, confidences, evidence_rows = [], [], []
        for _, feature in frame.iterrows():
            geometry = feature.geometry
            persistence = float(feature.get("persistent_fraction", 0.0) or 0.0)
            d_nbr = _dnbr_for_geometry(cause_path, geometry, transform, grid_shape, raster_crs) if transform is not None else None
            hits = sum(geometry.intersects(point) for point in fire_points)
            area_ha = float(feature.get("area_ha", geometry.area / 10_000.0))
            perimeter = float(geometry.length)
            compactness = min(1.0, (4.0 * np.pi * geometry.area / (perimeter * perimeter))) if perimeter > 0 else 0.0
            is_built = Path(vector_path).name == "new_built_up.geojson"
            evidence = [f"persistence fraction={persistence:.3f}", f"patch area={area_ha:.2f} ha",
                        f"patch compactness={compactness:.3f}"]
            if d_nbr is None:
                evidence.append("dNBR unavailable (B12 not supplied)")
            else:
                evidence.append(f"dNBR past-minus-present={d_nbr:.3f}")
            if detection_status != "available":
                evidence.append("FIRMS unavailable or incomplete; fire absence is unknown")
            elif hits == 0:
                evidence.append("FIRMS reported no detections in the queried windows; missed/omitted fire remains possible")
            else:
                evidence.append(f"FIRMS detections in patch/date windows={hits}")
            evidence.append("CHIRPS rainfall anomaly unavailable" if rain_change is None else f"CHIRPS rainfall difference={rain_change:.1f}%")
            if not is_built and hits and d_nbr is not None and d_nbr >= 0.1:
                cause, confidence = "Fire-related vegetation disturbance candidate", "rule-based: medium"
            elif is_built and area_ha >= 5 and compactness < 0.30:
                cause, confidence = "Quarry candidate", "rule-based: low"
            elif is_built and compactness >= 0.30:
                cause, confidence = "Construction or built-up expansion candidate", "rule-based: low"
            elif not is_built and rain_change is not None and rain_change <= -20 and persistence < 0.5 and hits == 0:
                cause, confidence = "Seasonal or drought stress candidate", "rule-based: low"
            elif not is_built and persistence >= 0.5:
                cause, confidence = "Persistent clearing candidate", "rule-based: low"
            else:
                cause, confidence = "Undetermined change candidate", "rule-based: low"
            causes.append(cause)
            confidences.append(confidence)
            evidence_rows.append(evidence)
        frame["probable_cause"] = causes
        frame["cause_confidence"] = confidences
        frame["cause_evidence"] = evidence_rows
        with atomic_path(vector_path) as temporary:
            frame.to_crs("EPSG:4326").to_file(temporary, driver="GeoJSON")
    result = {"cause_sidecar_status": sidecar_status, "firms_status": detection_status,
              "firms_detections": len(fire_points), "firms_errors": firms.get("errors", []),
              "firms_reason": firms.get("reason"),
              "firms_date_windows": [[start.isoformat(), end.isoformat()] for start, end in date_ranges],
              "firms_sources": firms.get("sources", list(FIRMS_SOURCES))}
    status_path = Path(vector_paths[0]).parent / "cause_evidence_status.json"
    with atomic_path(status_path) as temporary:
        temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
