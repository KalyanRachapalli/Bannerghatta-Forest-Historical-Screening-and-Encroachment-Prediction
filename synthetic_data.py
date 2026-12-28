"""Offline synthetic data producer implementing the GEE artifact contract."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from shapely.geometry import Polygon

from atomic_io import atomic_path
from config import (
    DISPLAY_CRS,
    PAST_RAIN_END,
    PAST_RAIN_START,
    PRESENT_RAIN_END,
    PRESENT_RAIN_START,
    RASTER_NODATA,
    TARGET_CRS,
    PipelineSettings,
)

LOGGER = logging.getLogger(__name__)
BAND_DESCRIPTIONS = (
    "b4_past", "b8_past", "b11_past", "b4_present", "b8_present",
    "b11_present", "slope_deg", "pre2023_loss",
)


@dataclass(frozen=True)
class ArtifactBundle:
    """Paths for the local artifact contract consumed by all later modules."""

    directory: Path
    stack_path: Path
    boundaries_path: Path
    roads_path: Path
    rainfall_path: Path

    @property
    def annual_directory(self) -> Path:
        """Annual 2016-2026 sidecar rasters, preserving the 8-band core stack."""
        return self.directory / "annual_composites"

    @property
    def annual_coverage_path(self) -> Path:
        """Per-year SR/TOA coverage and provenance metadata."""
        return self.directory / "annual_coverage.json"

    @property
    def quality_path(self) -> Path:
        """Per-pixel adaptive-composite observation counts and coverage flags."""
        return self.directory / "data_quality.tif"

    @property
    def hansen_2023_24_path(self) -> Path:
        """Hansen Global Forest Change 2023–2024 loss-year reference sidecar."""
        return self.directory / "hansen_loss_2023_24.tif"


def artifact_bundle(directory: Path) -> ArtifactBundle:
    """Return the standard artifact names in ``directory`` without creating them."""
    directory = Path(directory)
    return ArtifactBundle(
        directory=directory,
        stack_path=directory / "aoi_stack.tif",
        boundaries_path=directory / "aoi_boundaries.geojson",
        roads_path=directory / "osm_roads.geojson",
        rainfall_path=directory / "rainfall_context.json",
    )


def load_precomputed_bundle(directory: Path) -> ArtifactBundle:
    """Validate and return an existing local artifact bundle without network access."""
    bundle = artifact_bundle(Path(directory).expanduser())
    required = (bundle.stack_path, bundle.boundaries_path, bundle.roads_path, bundle.rainfall_path)
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Precomputed bundle is missing required files: {', '.join(missing)}")
    boundaries = gpd.read_file(bundle.boundaries_path)
    if boundaries.crs is None:
        raise ValueError("Precomputed aoi_boundaries.geojson must include a CRS.")
    with rasterio.open(bundle.stack_path) as stack:
        if stack.count != len(BAND_DESCRIPTIONS):
            raise ValueError(f"Precomputed aoi_stack.tif must have exactly {len(BAND_DESCRIPTIONS)} bands; found {stack.count}.")
        if stack.crs is None:
            raise ValueError("Precomputed aoi_stack.tif must include a CRS.")
        descriptions = tuple(stack.descriptions)
        if descriptions != BAND_DESCRIPTIONS:
            raise ValueError(f"Precomputed aoi_stack.tif band order must be {BAND_DESCRIPTIONS}; found {descriptions}.")
        nodata = stack.nodata if stack.nodata is not None else RASTER_NODATA
        analysis_rows = boundaries.loc[boundaries["name"].isin(["official_esz_boundary", "analytical_buffer_5km"])] if "name" in boundaries else boundaries.iloc[0:0]
        if analysis_rows.empty:
            analysis_rows = boundaries
        analysis_geom = analysis_rows.to_crs(stack.crs).geometry.union_all()
        analysis_mask = geometry_mask([analysis_geom], out_shape=(stack.height, stack.width),
                                      transform=stack.transform, invert=True)
        total = int(analysis_mask.sum())
        for index, name in enumerate(BAND_DESCRIPTIONS[:6], start=1):
            values = stack.read(index)
            valid = analysis_mask & np.isfinite(values) & (values != nodata)
            sample = values[valid]
            fraction = float(valid.sum() / total) if total else 0.0
            if fraction < 0.50 or not sample.size or float(sample.max()) <= 0 or float(sample.max()) <= float(sample.min()):
                raise ValueError(f"Precomputed reflectance band {name} is unhealthy: {fraction:.1%} valid, range "
                                 f"[{float(sample.min()) if sample.size else 'empty'}, {float(sample.max()) if sample.size else 'empty'}].")
    return bundle


def _park_polygon() -> Polygon:
    """Create a realistic-sized synthetic park polygon in UTM 43N coordinates."""
    # Centre is near Bannerghatta; coordinates deliberately form a non-rectangular park.
    return Polygon([
        (767_500, 1_426_000), (773_000, 1_425_300), (776_500, 1_420_000),
        (774_500, 1_414_300), (768_500, 1_412_800), (764_000, 1_416_800),
        (763_500, 1_422_500), (767_500, 1_426_000),
    ])


def _write_boundaries(bundle: ArtifactBundle, park: Polygon, buffer_meters: int) -> None:
    """Write park and analytical-buffer boundary features as WGS84 GeoJSON."""
    analytical = park.buffer(buffer_meters)
    frame = gpd.GeoDataFrame(
        {"name": ["park_boundary", "analytical_buffer_5km"]},
        geometry=[park, analytical], crs=TARGET_CRS,
    ).to_crs(DISPLAY_CRS)
    with atomic_path(bundle.boundaries_path) as temporary:
        frame.to_file(temporary, driver="GeoJSON")


def _write_roads(bundle: ArtifactBundle, extent: Polygon) -> None:
    """Write deterministic road linework extending beyond the analysis extent."""
    from shapely.geometry import LineString

    padded = extent.buffer(1_000)
    minx, miny, maxx, maxy = padded.bounds
    roads = [
        LineString([(minx, miny + (maxy - miny) * 0.23), (maxx, miny + (maxy - miny) * 0.72)]),
        LineString([(minx + (maxx - minx) * 0.34, miny), (minx + (maxx - minx) * 0.55, maxy)]),
        LineString([(minx, miny + (maxy - miny) * 0.78), (maxx, miny + (maxy - miny) * 0.54)]),
    ]
    frame = gpd.GeoDataFrame({"highway": ["primary", "secondary", "track"]}, geometry=roads, crs=TARGET_CRS).to_crs(DISPLAY_CRS)
    with atomic_path(bundle.roads_path) as temporary:
        frame.to_file(temporary, driver="GeoJSON")


def _write_rainfall(bundle: ArtifactBundle) -> None:
    """Write plausible six-month rainfall totals using the required JSON schema."""
    past_mm, present_mm = 421.6, 332.9
    percent_difference = (present_mm - past_mm) / past_mm * 100.0
    content: dict[str, Any] = {
        "past": {"start": PAST_RAIN_START, "end": PAST_RAIN_END, "total_mm": past_mm},
        "present": {"start": PRESENT_RAIN_START, "end": PRESENT_RAIN_END, "total_mm": present_mm},
        "percent_difference": round(percent_difference, 2),
        "drought_confounding_warning": present_mm < 0.8 * past_mm or past_mm < 0.8 * present_mm,
    }
    with atomic_path(bundle.rainfall_path) as temporary:
        temporary.write_text(json.dumps(content, indent=2), encoding="utf-8")


def _synthetic_stack(extent: Polygon, scale: int, nodata: float, seed: int) -> tuple[np.ndarray, Any]:
    """Create an eight-band aligned stack with realistic forest and change patches."""
    minx, miny, maxx, maxy = extent.bounds
    width = int(np.ceil((maxx - minx) / scale))
    height = int(np.ceil((maxy - miny) / scale))
    transform = from_origin(minx, maxy, scale, scale)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    centre_x, centre_y = width * 0.50, height * 0.48
    forest = (((xx - centre_x) / (width * 0.44)) ** 2 + ((yy - centre_y) / (height * 0.41)) ** 2) < 1
    b4_past = np.where(forest, 0.075, 0.16) + rng.normal(0, 0.008, (height, width))
    b8_past = np.where(forest, 0.47, 0.20) + rng.normal(0, 0.018, (height, width))
    b11_past = np.where(forest, 0.19, 0.29) + rng.normal(0, 0.012, (height, width))
    b4_now, b8_now, b11_now = b4_past.copy(), b8_past.copy(), b11_past.copy()
    changed = (((xx - width * 0.63) / (width * 0.10)) ** 2 + ((yy - height * 0.47) / (height * 0.09)) ** 2) < 1
    quarry = (((xx - width * 0.39) / (width * 0.055)) ** 2 + ((yy - height * 0.62) / (height * 0.06)) ** 2) < 1
    # Keep the two teaching labels spectrally distinct: canopy-loss patches
    # lose greenness without a strong SWIR/built-up rise, while quarry/build-up
    # patches show both vegetation decline and a strong SWIR increase.
    loss_pixels = changed & forest
    built_pixels = quarry & forest
    b4_now[loss_pixels] = 0.18 + rng.normal(0, 0.01, loss_pixels.sum())
    b8_now[loss_pixels] = 0.26 + rng.normal(0, 0.02, loss_pixels.sum())
    b11_now[loss_pixels] = 0.21 + rng.normal(0, 0.02, loss_pixels.sum())
    b4_now[built_pixels] = 0.12 + rng.normal(0, 0.01, built_pixels.sum())
    b8_now[built_pixels] = 0.19 + rng.normal(0, 0.02, built_pixels.sum())
    b11_now[built_pixels] = 0.40 + rng.normal(0, 0.02, built_pixels.sum())
    slope = np.clip(7 + 18 * np.sin(xx / width * np.pi) * np.cos(yy / height * np.pi) + rng.normal(0, 1.2, (height, width)), 0, 55)
    historical = ((((xx - width * 0.68) / (width * 0.075)) ** 2 + ((yy - height * 0.27) / (height * 0.06)) ** 2) < 1).astype("float32")
    stack = np.stack([b4_past, b8_past, b11_past, b4_now, b8_now, b11_now, slope, historical]).astype("float32")
    stack[:, ~forest] = nodata
    return stack, transform


def generate_synthetic_bundle(directory: Path, settings: PipelineSettings | None = None, seed: int = 42) -> ArtifactBundle:
    """Generate a complete offline input bundle matching :mod:`gee_pipeline`.

    Parameters
    ----------
    directory:
        Destination directory for the four contract artifacts.
    settings:
        Optional spatial settings. The requested scale must be practical for a
        small synthetic demonstration.
    seed:
        Random seed used solely for deterministic reflectance texture.
    """
    settings = (settings or PipelineSettings()).validated()
    bundle = artifact_bundle(Path(directory))
    bundle.directory.mkdir(parents=True, exist_ok=True)
    park = _park_polygon()
    analysis_extent = park.buffer(settings.buffer_meters)
    stack, transform = _synthetic_stack(analysis_extent, settings.scale_meters, settings.nodata, seed)
    profile = {
        "driver": "GTiff", "width": stack.shape[2], "height": stack.shape[1], "count": 8,
        "dtype": "float32", "crs": settings.target_crs, "transform": transform,
        "nodata": settings.nodata, "compress": "deflate", "tiled": True,
    }
    with atomic_path(bundle.stack_path) as temporary, rasterio.open(temporary, "w", **profile) as destination:
        destination.write(stack)
        for index, description in enumerate(BAND_DESCRIPTIONS, start=1):
            destination.set_band_description(index, description)
    _write_synthetic_quality(bundle, stack, transform, settings)
    _write_boundaries(bundle, park, settings.buffer_meters)
    _write_roads(bundle, analysis_extent)
    _write_rainfall(bundle)
    _write_synthetic_annual_series(bundle, stack, transform, settings, seed)
    LOGGER.info("Created synthetic artifact bundle at %s", bundle.directory)
    return bundle


def _write_synthetic_quality(bundle: ArtifactBundle, stack: np.ndarray, transform: Any, settings: PipelineSettings) -> None:
    """Create deterministic coverage sidecars for the offline demo path."""
    valid = np.all(np.isfinite(stack[:6]) & (stack[:6] != settings.nodata), axis=0)
    observations = np.where(valid, 4, 0).astype("float32")
    low_coverage = (~valid).astype("float32")
    window_days = np.where(valid, 31, 91).astype("float32")
    values = np.stack([observations, low_coverage, window_days,
                       observations.copy(), low_coverage.copy(), window_days.copy()])
    profile = {"driver": "GTiff", "height": stack.shape[1], "width": stack.shape[2],
               "count": 6, "dtype": "float32", "crs": settings.target_crs,
               "transform": transform, "nodata": settings.nodata,
               "compress": "deflate", "tiled": True}
    descriptions = ("observations_first", "low_coverage_first", "window_days_first",
                    "observations_second", "low_coverage_second", "window_days_second")
    with atomic_path(bundle.quality_path) as temporary, rasterio.open(temporary, "w", **profile) as destination:
        destination.write(values)
        for index, name in enumerate(descriptions, start=1):
            destination.set_band_description(index, name)


def _write_synthetic_annual_series(bundle: ArtifactBundle, current_stack: np.ndarray, transform: Any, settings: PipelineSettings, seed: int) -> None:
    """Write aligned annual sidecars for offline temporal-pipeline verification."""
    from config import TEMPORAL_END_YEAR, TEMPORAL_START_YEAR

    output = bundle.annual_directory
    output.mkdir(parents=True, exist_ok=True)
    nodata = settings.nodata
    height, width = current_stack.shape[1:]
    base_red, base_nir, base_swir = current_stack[0], current_stack[1], current_stack[2]
    valid = np.all(np.isfinite(current_stack[:6]) & (current_stack[:6] != nodata), axis=0)
    years = list(range(TEMPORAL_START_YEAR, TEMPORAL_END_YEAR + 1))
    coverage: dict[str, Any] = {"years": {}}
    profile = {"driver":"GTiff", "width":width, "height":height, "count":5, "dtype":"float32", "crs":settings.target_crs, "transform":transform, "nodata":nodata, "compress":"deflate", "tiled":True}
    # Synthetic disturbance develops gradually across the full 2016-2026 span,
    # ensuring every rolling three-year interval exercises temporal labeling.
    for year in years:
        red = base_red.copy()
        nir = base_nir.copy()
        swir = base_swir.copy()
        fraction = (year - TEMPORAL_START_YEAR) / (TEMPORAL_END_YEAR - TEMPORAL_START_YEAR)
        red = red * (1 - fraction) + current_stack[3] * fraction
        nir = nir * (1 - fraction) + current_stack[4] * fraction
        swir = swir * (1 - fraction) + current_stack[5] * fraction
        # Use the same deterministic elevation surface in every annual sidecar;
        # band 5 records per-pixel TOA fallback provenance.
        elevation = 650.0 + 90.0 * (current_stack[6] / 55.0)
        annual = np.stack([red, nir, swir, elevation, np.zeros_like(red)], axis=0).astype("float32")
        annual[:, ~valid] = nodata
        # Mark the 2016-2018 synthetic years as TOA-filled to exercise the
        # provenance and SR-only comparison paths without network access.
        fallback = 1.0 if year < 2019 else 0.0
        annual[4, valid] = fallback
        path = output / f"annual_{year}.tif"
        with atomic_path(path) as temporary, rasterio.open(temporary, "w", **profile) as destination:
            destination.write(annual)
            for index, name in enumerate(("b4", "b8", "b11", "elevation_m", "toa_fallback"), start=1):
                destination.set_band_description(index, name)
        coverage["years"][str(year)] = {"valid_pixels": int(valid.sum()), "sr_pixels": int(valid.sum() if year >= 2019 else 0), "toa_fallback_pixels": int(valid.sum() if year < 2019 else 0), "source": "TOA fallback" if year < 2019 else "SR"}
    with atomic_path(bundle.annual_coverage_path) as temporary:
        temporary.write_text(json.dumps(coverage, indent=2), encoding="utf-8")
