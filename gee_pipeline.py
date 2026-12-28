"""Google Earth Engine ingestion for the common local artifact contract.

The module intentionally imports Earth Engine lazily so the synthetic demo and
unit tests remain fully offline when Earth Engine is not installed or configured.
"""
from __future__ import annotations

import http.client
import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.merge import merge
from shapely.geometry import box, mapping, shape

from atomic_io import atomic_path
from config import (
    DISPLAY_CRS,
    PAST_RAIN_END,
    PAST_RAIN_START,
    PAST_START,
    PRESENT_RAIN_END,
    PRESENT_RAIN_START,
    TEMPORAL_END_YEAR,
    TEMPORAL_START_YEAR,
    PipelineSettings,
)
from esz_boundary import validate_esz_geojson
from performance import measure, observe, record_detail, timed
from synthetic_data import BAND_DESCRIPTIONS, ArtifactBundle, artifact_bundle

LOGGER = logging.getLogger(__name__)


def assert_stack_healthy(stack_path: Path, settings: PipelineSettings,
                         analysis_geometry: Any | None = None) -> dict[str, dict[str, float | int]]:
    """Reject live reflectance exports that are mostly masked or constant-zero.

    Earth Engine can return syntactically valid GeoTIFFs for empty/masked image
    composites. A non-nodata pixel count alone is insufficient: old exports can
    contain zeros where the upstream composite had no observations.
    """
    minimum_fraction = 0.50
    report: dict[str, dict[str, float | int]] = {}
    with rasterio.open(stack_path) as dataset:
        if dataset.count != len(BAND_DESCRIPTIONS):
            raise RuntimeError(f"Expected an eight-band {stack_path.name}; found {dataset.count} bands.")
        inside = (
            geometry_mask([analysis_geometry], out_shape=(dataset.height, dataset.width),
                          transform=dataset.transform, invert=True)
            if analysis_geometry is not None
            else np.ones((dataset.height, dataset.width), dtype=bool)
        )
        total = int(inside.sum())
        for index, name in enumerate(BAND_DESCRIPTIONS[:6], start=1):
            band = dataset.read(index)
            valid = inside & np.isfinite(band) & (band != settings.nodata)
            values = band[valid]
            fraction = float(valid.sum() / total) if total else 0.0
            minimum = float(values.min()) if values.size else float("nan")
            maximum = float(values.max()) if values.size else float("nan")
            report[name] = {"valid_pixels": int(values.size), "analysis_pixels": total, "valid_fraction": fraction,
                            "minimum": minimum, "maximum": maximum}
            LOGGER.info("Stack health %s: valid=%.1f%% range=[%.6f, %.6f]", name,
                        fraction * 100.0, minimum, maximum)
            if fraction < minimum_fraction or not values.size or maximum <= 0 or maximum <= minimum:
                raise RuntimeError(
                    f"Unhealthy reflectance band {name}: {fraction:.1%} valid pixels, "
                    f"range [{minimum}, {maximum}]. Expected at least 50% valid pixels "
                    "and a non-zero range. Rebuild the composite; do not reuse this tile cache."
                )
    return report


def reflectance_tile_is_healthy(tile_path: Path, settings: PipelineSettings,
                                band_descriptions: tuple[str, ...] = BAND_DESCRIPTIONS,
                                reflectance_band_count: int = 6) -> bool:
    """Return whether a cached tile has usable, varying reflectance in every required band."""
    try:
        with rasterio.open(tile_path) as existing:
            if existing.count != len(band_descriptions) or existing.width < 1 or existing.height < 1:
                return False
            tile_nodata = existing.nodata if existing.nodata is not None else settings.nodata
            for band_index in range(1, reflectance_band_count + 1):
                band = existing.read(band_index)
                valid = np.isfinite(band) & (band != tile_nodata)
                values = band[valid]
                if not values.size or float(values.max()) <= 0 or float(values.max()) <= float(values.min()):
                    return False
            return True
    except (OSError, rasterio.errors.RasterioError):
        return False


def _normalise_downloaded_tile(tile_path: Path, nodata: float) -> None:
    """Rewrite EE TIFF metadata into a plain, correctly described multiband GeoTIFF."""
    tile_path = Path(tile_path)
    temporary = tile_path.with_name(tile_path.stem + ".normalised.part.tif")
    with rasterio.open(tile_path) as source:
        data = source.read()
        profile = source.profile.copy()
        descriptions = source.descriptions
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    profile.update(driver="GTiff", dtype="float32", nodata=nodata, compress="deflate",
                   tiled=True, photometric="MINISBLACK")
    try:
        with rasterio.open(temporary, "w", **profile) as target:
            target.write(data.astype("float32"))
            for index, description in enumerate(descriptions, start=1):
                if description:
                    target.set_band_description(index, description)
        temporary.replace(tile_path)
    finally:
        temporary.unlink(missing_ok=True)


class EarthEngineSetupError(RuntimeError):
    """Raised when Earth Engine credentials or project configuration are unavailable."""


@timed("Earth Engine initialization")
def initialise_earth_engine(project_id: str) -> Any:
    """Import and initialise Earth Engine with an actionable configuration error."""
    if not project_id:
        raise EarthEngineSetupError(
            "GEE_PROJECT_ID is required. Run `earthengine authenticate`, then set GEE_PROJECT_ID before running the pipeline."
        )
    try:
        import ee  # type: ignore
        LOGGER.info("Initializing Earth Engine (RPC timeout 120s, max retries 2)")
        ee.Initialize(project=project_id)
        ee.data.setDeadline(120_000)
        ee.data.setMaxRetries(2)
        return ee
    except Exception as exc:  # EE emits several credential exception classes
        raise EarthEngineSetupError(
            f"Earth Engine setup failed ({type(exc).__name__}): {exc}"
        ) from exc


def scl_valid_mask_values(values: np.ndarray) -> np.ndarray:
    """Return true for Sentinel-2 SCL classes retained by the cloud mask."""
    invalid = np.isin(values, [0, 1, 3, 7, 8, 9, 10, 11])
    return ~invalid


def _scl_mask_function(ee: Any) -> Any:
    """Return the server-side Sentinel-2 masking function using SCL only."""
    def mask(image: Any) -> Any:
        scl = image.select("SCL")
        valid = scl.neq(0).And(scl.neq(1)).And(scl.neq(3)).And(scl.neq(7)).And(
            scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        return image.updateMask(valid).select(["B4", "B8", "B11", "B12"]).multiply(0.0001).copyProperties(image, image.propertyNames())
    return mask


@timed("WDPA boundary and AOI")
def _load_boundaries(ee: Any, settings: PipelineSettings, bundle: ArtifactBundle) -> tuple[Any, Any, tuple[float, float, float, float]]:
    """Find the park and use an uploaded official ESZ or the 5 km proxy."""
    collection = ee.FeatureCollection("WCMC/WDPA/current/polygons").filter(ee.Filter.eq("ISO3", "IND"))
    # Earth Engine exposes ``stringContains`` but has no case-insensitive
    # string filter. Fetching this one metadata column is tiny, lets Python
    # apply Unicode-aware casefolding, and keeps geometry filtering server-side.
    park_names = collection.aggregate_array("NAME").getInfo()
    matched_names = [name for name in park_names if isinstance(name, str) and "bannerghatta" in name.casefold()]
    candidates = collection.filter(ee.Filter.inList("NAME", matched_names))
    info = candidates.getInfo()
    features = info.get("features", [])
    if not features:
        raise ValueError("No Bannerghatta feature was found in WCMC/WDPA/current/polygons for ISO3='IND'.")
    names = [feature.get("properties", {}).get("NAME", "unnamed") for feature in features]
    if len(features) > 1:
        LOGGER.warning("Dissolving %d matched park features: %s", len(features), names)
    # ``FeatureCollection.union`` is the supported way to dissolve all matched
    # protected-area geometries into one feature before extracting its geometry.
    park = candidates.union().geometry()
    park_geojson = park.getInfo()
    park_geometry = shape(park_geojson)
    official_geometry = None
    if settings.official_esz_path is not None:
        try:
            official = validate_esz_geojson(settings.official_esz_path, park_geometry)
            official_geometry = official.to_crs(DISPLAY_CRS).geometry.iloc[0]
        except (OSError, TypeError, ValueError) as exc:
            LOGGER.warning("Official ESZ rejected; using the 5 km analytical proxy: %s", exc)
    if official_geometry is not None:
        analytical = ee.Geometry(mapping(official_geometry))
    else:
        analytical = park.buffer(settings.buffer_meters)
    analytical_geojson = analytical.getInfo()
    boundary_name = "official_esz_boundary" if official_geometry is not None else "analytical_buffer_5km"
    frame = gpd.GeoDataFrame({"name": ["park_boundary", boundary_name]}, geometry=[shape(park_geojson), shape(analytical_geojson)], crs=DISPLAY_CRS)
    with atomic_path(bundle.boundaries_path) as temporary:
        frame.to_file(temporary, driver="GeoJSON")
    bounds = frame.iloc[1].geometry.bounds
    return park, analytical, bounds


def seasonal_offset_days(first: date, second: date) -> int:
    """Return shortest circular day-of-year separation (leap-year robust enough for warnings)."""
    a, b = first.timetuple().tm_yday, second.timetuple().tm_yday
    return min(abs(a-b), 366-abs(a-b))


def select_adaptive_window(count_arrays: list[np.ndarray], minimum_observations: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Pure array helper selecting the first 31/61/91-day window meeting coverage."""
    if len(count_arrays) != 3 or any(a.shape != count_arrays[0].shape for a in count_arrays):
        raise ValueError("Expected three aligned observation-count arrays for 31, 61, and 91 days.")
    selected = np.full(count_arrays[0].shape, 91, dtype="uint8")
    chosen_count = count_arrays[2].copy()
    selected[count_arrays[1] >= minimum_observations] = 61
    chosen_count[count_arrays[1] >= minimum_observations] = count_arrays[1][count_arrays[1] >= minimum_observations]
    selected[count_arrays[0] >= minimum_observations] = 31
    chosen_count[count_arrays[0] >= minimum_observations] = count_arrays[0][count_arrays[0] >= minimum_observations]
    return selected, chosen_count


def _collection_for_window(ee: Any, geometry: Any, center: date, label: str) -> tuple[Any, Any, Any]:
    """Build adaptive 31/61/91-day SR composites, counts and selected-window image."""
    widths = (31, 61, 91)
    composites, counts = [], []
    cloud_mask = _scl_mask_function(ee)
    collections = []
    for width in widths:
        half = (width - 1) // 2
        start = center - timedelta(days=half); end = center + timedelta(days=width-half)
        collection = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(geometry).filterDate(start.isoformat(), end.isoformat()).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 15))
        collections.append(collection)
    with measure(f"{label}: scene counts"):
        scene_counts = ee.List([collection.size() for collection in collections]).getInfo()
    for width, collection, count_scenes in zip(widths, collections, scene_counts, strict=True):
        LOGGER.info("Sentinel-2 images in %s %d-day window: %d", label, width, count_scenes)
        if count_scenes:
            masked = collection.map(cloud_mask).select(["B4", "B8", "B11"])
            composites.append(masked.median().clip(geometry))
            counts.append(masked.select("B8").count().unmask(0, False).rename(f"obs_{width}").clip(geometry))
        else:
            empty = ee.Image.constant([0, 0, 0]).rename(["B4", "B8", "B11"]).updateMask(ee.Image.constant(0))
            composites.append(empty.clip(geometry))
            counts.append(ee.Image.constant(0).rename(f"obs_{width}").clip(geometry))
    count_chosen = counts[0].where(counts[0].lt(3), counts[1]).where(counts[1].lt(3), counts[2]).rename("valid_observations")
    chosen = composites[0].updateMask(counts[0].gte(3)).unmask(
        composites[1].updateMask(counts[1].gte(3)), False
    ).unmask(composites[2], False).updateMask(count_chosen.gte(3))
    window_chosen = ee.Image.constant(91).where(counts[1].gte(3), 61).where(counts[0].gte(3), 31).rename("window_days")
    low_coverage = count_chosen.lt(3).rename("low_coverage")
    quality = ee.Image.cat([count_chosen, low_coverage, window_chosen]).toFloat().clip(geometry)
    return chosen.clip(geometry), quality, {"windows_days": list(widths), "minimum_observations": 3}


def _annual_composite(ee: Any, geometry: Any, year: int) -> tuple[Any, dict[str, int]]:
    """Build an SR-first annual dry-season stack with per-pixel TOA fallback."""
    start, end = f"{year}-01-01", f"{year}-05-01"  # Earth Engine end dates are exclusive.
    sr_collection = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(geometry).filterDate(start, end).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 15))
    toa_collection = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(geometry).filterDate(start, end).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 15))
    with measure("annual scene counts"):
        sr_count, toa_count = ee.List([sr_collection.size(), toa_collection.size()]).getInfo()
    if toa_count == 0:
        raise ValueError(f"No Sentinel-2 TOA scenes for annual composite {year}.")
    sr_all = sr_collection.map(_scl_mask_function(ee)).median() if sr_count else ee.Image.constant([0, 0, 0, 0]).rename(["B4", "B8", "B11", "B12"]).updateMask(ee.Image.constant(0))
    sr = sr_all.select(["B4", "B8", "B11"]).rename(["b4", "b8", "b11"])
    sr_b12 = sr_all.select("B12").rename("b12")
    def mask_toa(image: Any) -> Any:
        qa = image.select("QA60")
        clear = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
        return image.updateMask(clear).select(["B4", "B8", "B11", "B12"]).multiply(0.0001).rename(["b4", "b8", "b11", "b12"])
    toa_all = toa_collection.map(mask_toa).median()
    toa = toa_all.select(["b4", "b8", "b11"])
    toa_b12 = toa_all.select("b12")
    sr_valid = sr.select("b8").mask()
    toa_valid = toa.select("b8").mask()
    fallback = sr_valid.Not().And(toa_valid).rename("toa_fallback").toFloat()
    # NASADEM is a static ancillary predictor shared by every temporal pair.
    elevation = ee.Image("NASA/NASADEM_HGT/001").select("elevation").rename("elevation_m")
    composite = sr.unmask(toa).addBands(elevation).addBands(fallback).addBands(sr_b12.unmask(toa_b12)).clip(geometry).toFloat()
    with measure("annual coverage reducer"):
        counts = ee.Image.cat([
            sr_valid.rename("sr_valid"),
            toa_valid.And(sr_valid.Not()).rename("toa_fallback_valid"),
        ]).reduceRegion(reducer=ee.Reducer.sum(), geometry=geometry, scale=20, maxPixels=1e10, tileScale=8).getInfo()
    record_detail(kind="annual_coverage", year=year, sr_scenes=sr_count, toa_scenes=toa_count)
    coverage = {"year": year, "sr_scene_count": sr_count, "toa_scene_count": toa_count,
                "sr_valid_pixels": int(counts.get("sr_valid") or 0),
                "toa_fallback_pixels": int(counts.get("toa_fallback_valid") or 0)}
    return composite, coverage


@timed("CHIRPS rainfall")
def _rainfall_context(ee: Any, geometry: Any, bundle: ArtifactBundle) -> None:
    """Calculate CHIRPS six-month regional precipitation totals and write JSON."""
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
    def total(start: str, end: str) -> float:
        image = chirps.filterDate(start, end).select("precipitation").sum()
        result = image.reduceRegion(reducer=ee.Reducer.mean(), geometry=geometry, scale=5_000, maxPixels=1e9).get("precipitation").getInfo()
        return float(result or 0.0)
    past, present = total(PAST_RAIN_START, PAST_RAIN_END), total(PRESENT_RAIN_START, PRESENT_RAIN_END)
    difference = ((present - past) / past * 100.0) if past else 0.0
    payload = {"past": {"start": PAST_RAIN_START, "end": PAST_RAIN_END, "total_mm": past}, "present": {"start": PRESENT_RAIN_START, "end": PRESENT_RAIN_END, "total_mm": present}, "percent_difference": round(difference, 2), "drought_confounding_warning": bool(past and present < 0.8 * past) or bool(present and past < 0.8 * present)}
    with atomic_path(bundle.rainfall_path) as temporary:
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _download_image(ee: Any, image: Any, region: Any, destination: Path, settings: PipelineSettings) -> None:
    started = time.perf_counter()
    name = f"{destination.parent.parent.name}/{destination.name}"
    with observe(name):
        _download_image_attempts(image, region, destination, settings, name, started)


def _download_image_attempts(image, region, destination, settings, name, started):
    """Download one GeoTIFF atomically, retrying transient network failures."""
    destination = Path(destination)
    part_path = destination.with_name(destination.name + ".part")
    request = {"region": region, "scale": settings.scale_meters, "crs": settings.target_crs, "format": "GEO_TIFF", "filePerBand": False}
    retryable = (ConnectionError, TimeoutError, URLError, http.client.HTTPException, OSError)
    for attempt in range(4):
        try:
            # Signed URLs may expire or be invalidated by a dropped connection.
            url = image.getDownloadURL(request)
            with urlopen(url, timeout=120) as response, part_path.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if part_path.stat().st_size == 0:
                raise OSError("Earth Engine returned an empty download.")
            part_path.replace(destination)
            record_detail(kind="tile", tile=name, bytes=destination.stat().st_size,
                          seconds=time.perf_counter() - started, retries=attempt)
            return
        except retryable as exc:
            part_path.unlink(missing_ok=True)
            status = exc.code if isinstance(exc, HTTPError) else None
            reason = f"HTTP {status}" if status is not None else type(exc).__name__
            retry = status is None or status in (408, 429, 500, 502, 503, 504)
            if attempt == 3 or not retry:
                record_detail(kind="tile_failure", tile=name, seconds=time.perf_counter() - started,
                              retries=attempt, reason=reason)
                raise RuntimeError(f"Earth Engine tile {name} on earthengine.googleapis.com failed "
                                   f"after {attempt + 1} attempt(s): {reason}") from None
            delay = 2 ** (attempt + 1)
            LOGGER.warning("Tile %s attempt %d/4 failed (%s); retrying in %d seconds.",
                           name, attempt + 1, reason, delay)
            time.sleep(delay)
        except Exception:
            part_path.unlink(missing_ok=True)
            raise


@timed("tile export")
def _export_tiled_stack(ee: Any, image: Any, bounds_wgs84: tuple[float, float, float, float], analytical: Any, bundle: ArtifactBundle, settings: PipelineSettings, band_descriptions: tuple[str, ...] = BAND_DESCRIPTIONS, reflectance_band_count: int = 6, *, analytical_utm=None) -> None:
    """Download manageable UTM tiles from EE, mosaic them locally, and set metadata."""
    transformer = Transformer.from_crs(DISPLAY_CRS, settings.target_crs, always_xy=True)
    reverse = Transformer.from_crs(settings.target_crs, DISPLAY_CRS, always_xy=True)
    west, south, east, north = bounds_wgs84
    minx, miny = transformer.transform(west, south)
    maxx, maxy = transformer.transform(east, north)
    if analytical_utm is None:
        with measure("tile AOI lookup"):
            analytical_utm = gpd.GeoSeries([shape(analytical.getInfo())], crs=DISPLAY_CRS).to_crs(settings.target_crs).iloc[0]
    tile_dir = bundle.directory / "ee_tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    tiles: list[Path] = []
    downloads = []
    for col, x in enumerate(np.arange(math.floor(minx / settings.tile_size_meters) * settings.tile_size_meters, maxx, settings.tile_size_meters)):
        for row, y in enumerate(np.arange(math.floor(miny / settings.tile_size_meters) * settings.tile_size_meters, maxy, settings.tile_size_meters)):
            tile_box = box(x, y, x + settings.tile_size_meters, y + settings.tile_size_meters)
            if not analytical_utm.intersects(tile_box):
                LOGGER.debug("Skipping empty tile cell (%d, %d).", col, row)
                continue
            lon1, lat1 = reverse.transform(x, y)
            lon2, lat2 = reverse.transform(x + settings.tile_size_meters, y + settings.tile_size_meters)
            tile = tile_dir / f"tile_{col}_{row}.tif"
            if tile.exists() and tile.stat().st_size > 0:
                if reflectance_tile_is_healthy(tile, settings, band_descriptions, reflectance_band_count):
                    _normalise_downloaded_tile(tile, settings.nodata)
                    tiles.append(tile)
                    LOGGER.info("Reusing completed tile %s.", tile.name)
                    continue
                LOGGER.warning("Cached tile %s has empty/constant reflectance or is invalid; downloading it again.", tile.name)
                tile.unlink(missing_ok=True)
            tile_region = ee.Geometry.Rectangle([lon1, lat1, lon2, lat2], proj="EPSG:4326", geodesic=False)
            # Preserve pixels in the AOI and explicitly fill only the exterior;
            # unmask's default sameFootprint=True can leave masked tile pixels
            # as an implicit -inf nodata on Earth Engine GeoTIFF downloads.
            tile_image = image.clip(tile_region).unmask(settings.nodata, False)
            tiles.append(tile)
            downloads.append((tile_image, tile_region, tile))
    if not tiles:
        raise RuntimeError("No export tiles were created for the requested analysis extent.")

    def download(item):
        tile_image, tile_region, tile = item
        _download_image(ee, tile_image, tile_region, tile, settings)
        _normalise_downloaded_tile(tile, settings.nodata)

    if downloads:
        workers = min(4, len(downloads))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gee-tile") as executor:
            futures = [executor.submit(copy_context().run, download, item) for item in downloads]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    record_detail(kind="mosaic", product=bundle.stack_path.name, tile_count=len(tiles),
                  raw_bytes_per_tile=int((settings.tile_size_meters / settings.scale_meters) ** 2)
                  * len(band_descriptions) * 4)
    with measure("mosaicking"):
        _mosaic_tiles(tiles, bundle, settings, band_descriptions)
    with measure("raster export validation"):
        _validate_export(bundle, settings, band_descriptions, reflectance_band_count, analytical_utm)


def _mosaic_tiles(tiles, bundle, settings, band_descriptions):
    sources = [rasterio.open(tile) for tile in tiles]
    try:
        mosaic, transform = merge(sources, nodata=settings.nodata)
        profile = sources[0].profile.copy()
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
        profile.update(driver="GTiff", height=mosaic.shape[1], width=mosaic.shape[2], transform=transform, count=len(band_descriptions), dtype="float32", nodata=settings.nodata, compress="deflate", tiled=True)
        with atomic_path(bundle.stack_path) as temporary, rasterio.open(temporary, "w", **profile) as target:
            target.write(mosaic.astype("float32"))
            for index, description in enumerate(band_descriptions, start=1):
                target.set_band_description(index, description)
    finally:
        for source in sources:
            source.close()


def _validate_export(bundle, settings, band_descriptions, reflectance_band_count, analytical_utm):
    with rasterio.open(bundle.stack_path) as exported:
        band_counts: dict[str, int] = {}
        for index, description in enumerate(band_descriptions, start=1):
            values = exported.read(index)
            valid = np.isfinite(values) & (values != settings.nodata)
            count = int(valid.sum())
            band_counts[description] = count
            LOGGER.info("Exported band %s has %d valid pixels.", description, count)
        empty_reflectance = [name for name in band_descriptions[:reflectance_band_count] if band_counts[name] == 0]
        if empty_reflectance:
            raise RuntimeError(
                "Earth Engine export produced empty reflectance bands: "
                + ", ".join(empty_reflectance)
                + ". Check the Sentinel-2 composites, masks, and tile export."
            )
        if reflectance_band_count == 6:
            health = assert_stack_healthy(bundle.stack_path, settings, analytical_utm)
            with atomic_path(bundle.directory / "reflectance_health.json") as temporary:
                temporary.write_text(json.dumps(health, indent=2), encoding="utf-8")


@timed("OSM roads")
def _fetch_roads(bundle: ArtifactBundle, bounds: tuple[float, float, float, float]) -> None:
    """Cache line roads from OSM, retaining an existing cache on API failure."""
    if bundle.roads_path.exists():
        LOGGER.info("Using cached OSM roads from %s", bundle.roads_path)
        return
    west, south, east, north = bounds
    try:
        import osmnx as ox
        padding_degrees = 1_000 / 111_000
        roads = ox.features_from_bbox(bbox=(west - padding_degrees, south - padding_degrees, east + padding_degrees, north + padding_degrees), tags={"highway": True})
        roads = roads[roads.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()
        if roads.empty:
            raise RuntimeError("OSM returned no line road geometries.")
        with atomic_path(bundle.roads_path) as temporary:
            roads.to_crs(DISPLAY_CRS).to_file(temporary, driver="GeoJSON")
    except Exception as exc:  # noqa: BLE001 - provider SDK/network failures vary by backend
        if bundle.roads_path.exists():
            LOGGER.warning("OSM download failed; retaining cached roads: %s", exc)
            return
        LOGGER.warning("OSM roads unavailable (%s); writing an empty valid road layer.", exc)
        with atomic_path(bundle.roads_path) as temporary:
            gpd.GeoDataFrame({"highway": []}, geometry=[], crs=DISPLAY_CRS).to_file(temporary, driver="GeoJSON")


def submit_drive_export(ee: Any, image: Any, region: Any, settings: PipelineSettings, description: str = "bannerghatta_change_stack") -> Any:
    """Optionally start a Drive export alongside the normal direct tiled download.

    This hook is useful when a direct Earth Engine tile request is rate-limited;
    it leaves the artifact-contract path unchanged and returns the EE task.
    """
    task = ee.batch.Export.image.toDrive(
        image=image,
        description=description,
        folder="SatelliteChangeScreening",
        region=region,
        scale=settings.scale_meters,
        crs=settings.target_crs,
        maxPixels=1_000_000_000_000,
        fileFormat="GeoTIFF",
    )
    task.start()
    LOGGER.info("Started optional Drive export task %s.", description)
    return task


def refresh_hansen_reference(bundle: ArtifactBundle, settings: PipelineSettings, *, ee: Any = None) -> Path:
    """Export a full-footprint binary 2023–24 Hansen reference sidecar.

    A constant-zero base is painted with observed loss pixels so masked regions
    in the Hansen loss-year band remain valid no-loss reference pixels.
    """
    if ee is None:
        ee = initialise_earth_engine(settings.gee_project_id)
    boundaries = gpd.read_file(bundle.boundaries_path)
    if boundaries.crs is None:
        raise ValueError("Boundary GeoJSON has no CRS; cannot refresh Hansen reference.")
    candidates = boundaries
    if "name" in boundaries:
        candidates = boundaries.loc[boundaries["name"] == "official_esz_boundary"]
        if candidates.empty:
            candidates = boundaries.loc[boundaries["name"] == "analytical_buffer_5km"]
    if candidates.empty:
        raise ValueError("The analysis geometry is missing from the boundary file.")
    geometry = candidates.to_crs(DISPLAY_CRS).geometry.union_all()
    region = ee.Geometry(mapping(geometry))
    loss_year = ee.Image("UMD/hansen/global_forest_change_2025_v1_13").select("lossyear")
    observed = loss_year.gte(23).And(loss_year.lte(24))
    reference = ee.Image.constant(0).where(observed, 1).rename("hansen_loss_2023_24").clip(region).toFloat()
    temporary_reference = bundle.hansen_2023_24_path.with_name(bundle.hansen_2023_24_path.stem + ".download.tif")
    _download_image(ee, reference, region, temporary_reference, settings)
    _normalise_downloaded_tile(temporary_reference, settings.nodata)
    temporary_reference.replace(bundle.hansen_2023_24_path)
    with rasterio.open(bundle.hansen_2023_24_path, "r+") as target:
        target.set_band_description(1, "Hansen loss-year codes 2023-2024")
        target.update_tags(SOURCE="UMD/hansen/global_forest_change_2025_v1_13",
                           STATUS="comparison benchmark; not independent field validation",
                           VALID_ZERO="No observed 2023-2024 loss within exported footprint")
    return bundle.hansen_2023_24_path


def build_gee_bundle(directory: Path, settings: PipelineSettings | None = None, past_date: date | None = None, current_date: date | None = None, same_season: bool = False) -> ArtifactBundle:
    """Build the shared local artifact bundle from live Earth Engine and OSM data."""
    settings = (settings or PipelineSettings()).validated()
    bundle = artifact_bundle(Path(directory))
    bundle.directory.mkdir(parents=True, exist_ok=True)
    ee = initialise_earth_engine(settings.gee_project_id)
    _park, analytical, bounds = _load_boundaries(ee, settings, bundle)
    boundary_frame = gpd.read_file(bundle.boundaries_path).to_crs(settings.target_crs)
    analytical_utm = boundary_frame.geometry.iloc[1]
    past_date = past_date or date.fromisoformat(PAST_START)
    current_date = current_date or date.today()
    if same_season:
        try: current_date = current_date.replace(month=past_date.month, day=past_date.day)
        except ValueError: current_date = current_date.replace(month=2, day=28)
    with measure("baseline composite"):
        past, quality_past, _ = _collection_for_window(ee, analytical, past_date, f"baseline around {past_date}")
    with measure("comparison composite"):
        present, quality_present, _ = _collection_for_window(ee, analytical, current_date, f"comparison around {current_date}")
    # Let the download request reproject bands onto the target UTM grid. Median
    # composites no longer carry a reliable native projection for resample().
    slope = ee.Terrain.slope(ee.Image("NASA/NASADEM_HGT/001").select("elevation")).clip(analytical).unmask(settings.nodata)
    try:
        loss = ee.Image("UMD/hansen/global_forest_change_2025_v1_13").select("lossyear").unmask(0, False)
        pre2023 = loss.gt(0).And(loss.lt(23)).rename("pre2023_loss").clip(analytical).unmask(settings.nodata)
    except Exception as exc:  # noqa: BLE001 - Earth Engine SDK failures vary by operation
        LOGGER.warning("Historical-clearing layer unavailable; filling with nodata: %s", exc)
        pre2023 = ee.Image.constant(settings.nodata).rename("pre2023_loss").clip(analytical)
    # Give each observation band its own validity mask. Combined image stacks
    # otherwise intersect masks across dates and optional ancillary layers.
    reflectance = [
        past.select("B4").rename("b4_past"),
        past.select("B8").rename("b8_past"),
        past.select("B11").rename("b11_past"),
        present.select("B4").rename("b4_present"),
        present.select("B8").rename("b8_present"),
        present.select("B11").rename("b11_present"),
    ]
    reflectance = [band.toFloat().unmask(settings.nodata, False) for band in reflectance]
    slope = slope.toFloat().unmask(settings.nodata, False)
    pre2023 = pre2023.toFloat().unmask(settings.nodata, False)
    stack = reflectance[0]
    for band in reflectance[1:]:
        stack = stack.addBands(band)
    stack = stack.addBands(slope.rename("slope_deg")).addBands(pre2023.rename("pre2023_loss"))
    if settings.use_drive_export:
        submit_drive_export(ee, stack, analytical, settings)
    with measure("historical imagery"):
        _export_tiled_stack(ee, stack, bounds, analytical, bundle, settings, analytical_utm=analytical_utm)
    # Keep the independent 2023–2024 Hansen layer separate from the eight-band
    # compatibility stack. It is an external benchmark, not a local truth label.
    try:
        with measure("Hansen export"):
            refresh_hansen_reference(bundle, settings, ee=ee)
    except Exception as exc:  # noqa: BLE001 - Earth Engine SDK failures vary by operation
        LOGGER.warning("Could not export separate Hansen 2023–2024 benchmark: %s", exc)
    quality = quality_past.rename(["observations_first", "low_coverage_first", "window_days_first"]).addBands(
        quality_present.rename(["observations_second", "low_coverage_second", "window_days_second"])
    ).unmask(0, False)
    quality_bundle = replace(bundle, directory=bundle.directory / "data_quality_export", stack_path=bundle.quality_path)
    with measure("coverage raster"):
        _export_tiled_stack(ee, quality, bounds, analytical, quality_bundle, settings,
                            band_descriptions=("observations_first", "low_coverage_first", "window_days_first", "observations_second", "low_coverage_second", "window_days_second"),
                            reflectance_band_count=0, analytical_utm=analytical_utm)
    # Annual series are separate sidecars so the downstream eight-band artifact
    # contract stays byte-for-byte compatible in band count and descriptions.
    annual_coverage: dict[str, Any] = {"years": {}}
    annual_descriptions = ("b4", "b8", "b11", "elevation_m", "toa_fallback", "b12")
    for year in range(TEMPORAL_START_YEAR, TEMPORAL_END_YEAR + 1):
        with measure(f"annual {year} composite and coverage"):
            annual_image, coverage = _annual_composite(ee, analytical, year)
        # Keep tile caches isolated by year but place each completed raster at
        # annual_composites/annual_YYYY.tif, the shared temporal evaluator path.
        year_dir = bundle.annual_directory / str(year)
        year_dir.mkdir(parents=True, exist_ok=True)
        year_bundle = replace(bundle, directory=year_dir,
                              stack_path=bundle.annual_directory / f"annual_{year}.tif")
        with measure(f"annual {year} imagery"):
            _export_tiled_stack(ee, annual_image, bounds, analytical, year_bundle, settings,
                                band_descriptions=annual_descriptions, reflectance_band_count=3,
                                analytical_utm=analytical_utm)
        annual_coverage["years"][str(year)] = coverage
        LOGGER.info("Annual %d SR pixels=%d; TOA fallback pixels=%d (SR scenes=%d, TOA scenes=%d).",
                    year, coverage["sr_valid_pixels"], coverage["toa_fallback_pixels"], coverage["sr_scene_count"], coverage["toa_scene_count"])
    with atomic_path(bundle.annual_coverage_path) as temporary:
        temporary.write_text(json.dumps(annual_coverage, indent=2), encoding="utf-8")
    _rainfall_context(ee, analytical, bundle)
    _fetch_roads(bundle, bounds)
    LOGGER.info("Created Earth Engine artifact bundle at %s", bundle.directory)
    return bundle
