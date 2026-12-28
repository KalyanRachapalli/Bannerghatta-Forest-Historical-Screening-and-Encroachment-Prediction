"""Read and export the separate 2016–2026 forecast inputs."""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
from dataclasses import replace
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

from atomic_io import atomic_path
from config import PipelineSettings
from gee_pipeline import (
    _export_tiled_stack,
    _fetch_roads,
    _load_boundaries,
    initialise_earth_engine,
)
from synthetic_data import artifact_bundle

SCHEMA = "bannerghatta-forecast-1"
EXPORT_RECIPE = "forecast-annual-v1"  # Bump when compositing, masks or sources change.
YEARS = range(2016, 2027)
PAIR_YEARS = (2021, 2026)
BANDS = ("red", "nir", "swir1", "swir2", "blue", "elevation_m", "slope_deg", "aspect_deg",
         "toa_fallback", "land_cover", "prior_year_rain_anomaly")
BUILT_PROB_BAND = "built_probability"
BAND_TOA = tuple(f"toa_{name}" for name in BANDS[:5])


def annual_bands(include_built_probability=False, include_band_toa=False):
    return (*BANDS, *((BUILT_PROB_BAND,) if include_built_probability else ()),
            *(BAND_TOA if include_band_toa else ()))
TREE, BUILT = 1, 6
NODATA = -9999.0
REFLECTANCE = ["B4", "B8", "B11", "B12", "B2"]
COVER = ["water", "trees", "grass", "flooded_vegetation", "crops", "shrub_and_scrub", "built", "bare", "snow_and_ice"]
LOGGER = logging.getLogger(__name__)


def write_json(path: Path, payload) -> None:
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    if path.name == "forecast_manifest.json":
        from time import perf_counter

        from performance import _active
        from slack_integration.notify import completed

        recorder = _active.get()
        seconds = perf_counter() - recorder.start if recorder is not None else None
        completed(path.parent, path.name, seconds=seconds)


def _export_year(ee, region, year, climatology, *, include_built_probability=False, include_band_toa=False, local_layers=False):
    reflectance = [*REFLECTANCE, "B3"] if local_layers else REFLECTANCE
    start, end = f"{year}-01-01", f"{year}-05-01"
    dw = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(region).filterDate(start, end)
    cover = dw.select(COVER).mean()
    land = cover.toArray().arrayArgmax().arrayGet(ee.Image.constant([0])).rename("land_cover")
    land = land.updateMask(cover.reduce(ee.Reducer.max()).gte(0.5)).updateMask(dw.select("label").count().gte(3))

    def clear_sr(image):
        scl = image.select("SCL")
        clear = scl.remap([2, 4, 5, 6], [1, 1, 1, 1], 0)
        return image.updateMask(clear).select(reflectance).multiply(0.0001)

    sr = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate(start, end)
    sr_count = sr.size().getInfo()
    empty = ee.Image.constant([0] * len(reflectance)).rename(reflectance).toFloat().selfMask()
    composite = sr.map(clear_sr).median() if sr_count else empty
    sr_valid = composite.select("B8").mask().unmask(0, False)
    fallback = sr_valid.multiply(0)
    if include_band_toa:
        sr_masks = composite.mask().unmask(0, False)
        band_fallback = sr_masks.multiply(0)
    toa_count = 0
    if year <= 2018:
        toa = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(region).filterDate(start, end)
        toa = toa.filter(ee.Filter.inList("system:index", dw.aggregate_array("system:index"))).linkCollection(dw, ["label"])
        toa_count = toa.size().getInfo()
        if toa_count:
            def clear_toa(im):
                valid = im.select("label").mask()
                if local_layers:
                    valid = valid.And(im.select("QA60").bitwiseAnd((1 << 10) | (1 << 11)).eq(0))
                return im.updateMask(valid).select(reflectance).multiply(0.0001)
            toa_image = toa.map(clear_toa).median()
            fallback = sr_valid.Not().And(toa_image.select("B8").mask().unmask(0, False))
            if include_band_toa:
                band_fallback = sr_masks.Not().And(toa_image.mask().unmask(0, False))
            composite = composite.unmask(toa_image, False)
    fallback = fallback.updateMask(composite.select("B8").mask()).rename("toa_fallback")
    terrain = ee.Terrain.products(ee.Image("NASA/NASADEM_HGT/001").select("elevation"))
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select("precipitation")
    rain = chirps.filterDate(f"{year - 1}-01-01", f"{year}-01-01").sum()
    if local_layers:
        # Reduce daily rainfall on its own grid before Earth Engine samples it
        # into the 10 m archive tiles. Otherwise the request can pull the
        # temporal reducers to the 10 m grid as well.
        native = ee.Image(chirps.first()).projection()
        rain = rain.reproject(native)
        climatology = climatology.reproject(native)
    anomaly = rain.subtract(climatology).divide(climatology).rename("prior_year_rain_anomaly")
    model_composite = composite.select(REFLECTANCE) if local_layers else composite
    result = (model_composite.rename(list(BANDS[:5]))
              .addBands(terrain.select(["elevation", "slope", "aspect"], list(BANDS[5:8])))
              .addBands(fallback).addBands(land).addBands(anomaly))
    if include_built_probability:
        result = result.addBands(cover.select("built").updateMask(dw.select("label").count().gte(3)).rename(BUILT_PROB_BAND))
    if include_band_toa:
        flags = band_fallback.updateMask(composite.mask())
        flags = flags.select(REFLECTANCE) if local_layers else flags
        result = result.addBands(flags.rename(list(BAND_TOA)))
    if local_layers:
        result = result.addBands(composite.select(["B3"], ["green"])).addBands(dw.select("label").mode().rename("label"))
        result = result.addBands(cover.select(["built", "trees"]))
    return result.clip(region).toFloat(), {"sr_scenes": sr_count, "matched_toa_scenes": toa_count}


def _export_key(year, geometry, bounds, settings, bands=BANDS):
    contract = {"recipe": EXPORT_RECIPE, "year": year, "geometry": geometry.normalize().wkb_hex,
                "bounds": list(bounds), "scale": settings.scale_meters, "crs": settings.target_crs,
                "tile_size": settings.tile_size_meters, "nodata": settings.nodata, "bands": bands}
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def _file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _export_cached_year(ee, region, bounds, year, climatology, year_bundle, settings, key, bands=BANDS):
    cache = settings.cache_dir / "forecast_downloads" / f"{year}-{key}"
    saved = cache / f"annual_{year}.tif"
    metadata = cache / "export.json"
    try:
        receipt = json.loads(metadata.read_text(encoding="utf-8"))
        if receipt["key"] == key:
            with atomic_path(year_bundle.stack_path) as temporary:
                shutil.copyfile(saved, temporary)
                if _file_digest(temporary) != receipt["sha256"]:
                    raise ValueError("Cached raster digest differs from its receipt.")
            LOGGER.info("Forecast input year %s reused from download cache", year)
            return receipt["counts"]
    except (OSError, ValueError, KeyError):
        pass

    image, counts = _export_year(ee, region, year, climatology, include_built_probability=BUILT_PROB_BAND in bands,
                                 include_band_toa=BAND_TOA[0] in bands)
    _export_tiled_stack(ee, image, bounds, region, year_bundle, settings,
                        band_descriptions=bands, reflectance_band_count=5)
    with atomic_path(saved) as temporary:
        shutil.copyfile(year_bundle.stack_path, temporary)
        digest = _file_digest(temporary)
    write_json(metadata, {"key": key, "sha256": digest, "counts": counts})
    LOGGER.info("Forecast input year %s exported", year)
    return counts


def acquire_live_inputs(root: Path, settings: PipelineSettings, *, include_built_probability=False, include_band_toa=False) -> None:
    """Download native 10 m forecast sidecars without rebuilding Part 1."""
    settings = replace(settings, scale_meters=10, nodata=NODATA)
    root.mkdir(parents=True, exist_ok=True)
    ee = initialise_earth_engine(settings.gee_project_id)
    bundle = artifact_bundle(root)
    _, region, bounds = _load_boundaries(ee, settings, bundle)
    boundaries = gpd.read_file(bundle.boundaries_path)
    if settings.official_esz_path and "official_esz_boundary" not in set(boundaries["name"]):
        raise ValueError("The supplied official ESZ did not pass validation.")
    climatology = (ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
                   .filterDate("1981-01-01", "2011-01-01").mean().multiply(365.2425))
    series = root / "forecast_annual"
    series.mkdir(exist_ok=True)
    counts = {}
    geometry = boundaries.loc[boundaries["name"] != "park_boundary", "geometry"].union_all()
    bands = annual_bands(include_built_probability, include_band_toa)
    for year in YEARS:
        year_bundle = replace(bundle, directory=series / str(year), stack_path=series / f"annual_{year}.tif")
        key = _export_key(year, geometry, bounds, settings, bands)
        counts[str(year)] = _export_cached_year(ee, region, bounds, year, climatology, year_bundle, settings, key, bands)
    _fetch_roads(bundle, bounds)  # Current roads are used only for patrol distances.
    write_json(root / "forecast_inputs.json", {"schema": SCHEMA, "provenance": "REAL",
               "sources": ["COPERNICUS/S2_SR_HARMONIZED", "COPERNICUS/S2_HARMONIZED",
                           "GOOGLE/DYNAMICWORLD/V1", "NASA/NASADEM_HGT/001", "UCSB-CHG/CHIRPS/DAILY"],
               "dry_season": "January–April", "scene_counts": counts})


def annual_path(root: Path, year: int) -> Path:
    return root / "forecast_annual" / f"annual_{year}.tif"


def local_forecast_years(root: Path):
    """Use the full evaluation when available, or the fixed two-snapshot scenario."""
    from local_screening import cached_years

    cached = tuple(year for year in cached_years(root) if annual_path(root, year).is_file())
    if cached == tuple(YEARS):
        return cached
    return PAIR_YEARS if all(year in cached for year in PAIR_YEARS) else ()


def validate_inputs(root: Path, *, years=tuple(YEARS)):
    """Check alignment, provenance and reflectance health on the analysis mask."""
    years = tuple(years)
    if not years:
        raise ValueError("No local forecast years were selected.")
    if years == PAIR_YEARS:
        # Older downloads publish forecast_inputs.json only for full archives.
        from local_screening import cached_years

        if not set(years).issubset(cached_years(root)):
            raise ValueError("Download the completed 2021 and 2026 seasons before running a paired forecast.")
        archive = json.loads((root / "download_manifest.json").read_text(encoding="utf-8"))
        manifest = {"schema": SCHEMA, "provenance": archive.get("provenance"),
                    "sources": archive.get("sources", []), "dry_season": archive.get("season"),
                    "scene_counts": {str(year): archive["years"][str(year)].get("scene_counts", {}) for year in years}}
    else:
        manifest = json.loads((root / "forecast_inputs.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA or manifest.get("provenance") not in {"REAL", "SYNTHETIC"}:
        raise ValueError("Forecast inputs need a recognized schema and provenance.")
    boundaries = gpd.read_file(root / "aoi_boundaries.geojson")
    selected = boundaries.loc[boundaries["name"] == "official_esz_boundary"]
    official = not selected.empty
    if not official:
        selected = boundaries.loc[boundaries["name"].isin(["analytical_buffer_5km", "analytical_buffer"])]
    if selected.empty or selected.crs is None:
        raise ValueError("Forecast inputs need an official ESZ or analytical buffer geometry with a CRS.")
    health = {}
    for year in years:
        with rasterio.open(annual_path(root, year)) as source:
            if source.descriptions != annual_bands(BUILT_PROB_BAND in source.descriptions, BAND_TOA[0] in source.descriptions) or source.nodata != NODATA:
                raise ValueError(f"{year}: forecast bands or nodata differ from the {SCHEMA} contract.")
            if year == years[0]:
                profile = source.profile
                transform = source.transform
                if (not source.crs or not source.crs.is_projected or source.crs.linear_units_factor[1] != 1
                        or transform.a != 10 or transform.e != -10 or transform.b != 0 or transform.d != 0):
                    raise ValueError("Forecast inputs need an aligned, north-up projected 10 m grid in metres.")
                if years == PAIR_YEARS and source.crs != "EPSG:32643":
                    raise ValueError("The local two-season archive requires EPSG:32643.")
                geom = selected.to_crs(source.crs).geometry.union_all()
                if not geom.is_valid or geom.is_empty:
                    raise ValueError("Invalid analysis boundary geometry.")
                inside = geometry_mask([geom], out_shape=source.shape, transform=transform, invert=True)
                area_pixels = int(inside.sum())
                if area_pixels == 0:
                    raise ValueError("Analysis geometry does not overlap the forecast grid.")
            if (source.crs, source.transform, source.shape) != (profile["crs"], profile["transform"],
                                                               (profile["height"], profile["width"])):
                raise ValueError(f"{year}: forecast grid is not aligned.")
            low = np.full(5, np.inf)
            high = np.full(5, -np.inf)
            valid_count = np.zeros(5, dtype="int64")
            toa_count = sr_count = 0
            for _, window in source.block_windows(1):
                rows, cols = window.toslices()
                local_mask = inside[rows, cols]
                if not local_mask.any():
                    continue
                data = source.read((1, 2, 3, 4, 5, 9), window=window)[:, local_mask]
                for index, values in enumerate(data[:5]):
                    valid = values[np.isfinite(values) & (values != NODATA)]
                    valid_count[index] += valid.size
                    if valid.size:
                        low[index] = min(low[index], valid.min())
                        high[index] = max(high[index], valid.max())
                provenance = data[5]
                observed = provenance != NODATA
                if (not np.isin(provenance[observed], [0, 1]).all()
                        or (year > 2018 and (provenance == 1).any())):
                    raise ValueError(f"{year}: invalid early-season TOA provenance.")
                toa_count += int((provenance == 1).sum())
                sr_count += int((provenance == 0).sum())
            bands = {}
            for index, name in enumerate(BANDS[:5]):
                coverage = float(valid_count[index] / area_pixels)
                if coverage < 0.5 or high[index] <= 0 or high[index] <= low[index]:
                    raise ValueError(f"{year} {name}: unhealthy reflectance ({coverage:.1%} valid).")
                bands[name] = {"valid_fraction": coverage, "min": float(low[index]), "max": float(high[index])}
            health[str(year)] = {"reflectance": bands, "toa_pixels": toa_count, "sr_pixels": sr_count}
    return manifest, profile, inside, geom, official, health


def generate_demo(root: Path, seed: int = 42, *, include_built_probability=False, include_band_toa=False) -> None:
    """Generate repeatable, clearly synthetic annual conversions for offline checks."""
    rng = np.random.default_rng(seed)
    size = 144
    transform = from_origin(775000, 1410000, 10, 10)
    extent = box(775000, 1410000 - size * 10, 775000 + size * 10, 1410000)
    annual_path(root, 2016).parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame({"name": ["park_boundary", "analytical_buffer_5km"]},
                     geometry=[extent.buffer(-200), extent], crs="EPSG:32643").to_crs(4326).to_file(
                         root / "aoi_boundaries.geojson", driver="GeoJSON")
    rows, cols = np.indices((size, size))
    land = np.ones((size, size), dtype="float32")
    land[cols < 5] = 0
    land[(rows % 38 < 4) & (cols > 80)] = 4
    land[(cols % 39 < 3) & (rows % 21 < 6)] = BUILT
    elevation = 840 + rows + 12 * np.sin(cols / 9)
    slope = 3 + 12 * (np.sin(rows / 19) ** 2)
    noise = rng.normal(0, 0.012, land.shape)
    hazard = (0.004 + 0.024 * (cols % 39 < 12)) * (0.55 + (slope < 9))
    bands = annual_bands(include_built_probability, include_band_toa)
    profile = {"driver": "GTiff", "dtype": "float32", "count": len(bands), "nodata": NODATA, "crs": "EPSG:32643",
                   "width": size, "height": size, "transform": transform, "compress": "deflate"}
    roads = {}
    for year in YEARS:
        if year > 2016:
            land[(land == TREE) & (rng.random(land.shape) < hazard)] = BUILT
        forest = land == TREE
        sample = np.stack([
            np.where(forest, .13, .25) + noise, np.where(forest, .57, .29) + noise,
            np.where(forest, .22, .39) + noise, np.where(forest, .19, .35) + noise,
            np.where(forest, .06, .14) + noise, elevation, slope, (cols * 6) % 360,
            (cols > 130) & (year <= 2018), land, 0.13 * np.sin(year + rows / 160),
        ]).astype("float32")
        if include_built_probability:
            # A deterministic mock score, with no changes to the original synthetic bands or RNG.
            built_score = np.where(land == BUILT, .75 + .2 * np.sin(cols / 20), .15).astype("float32")
            sample = np.concatenate((sample, built_score[None]), axis=0)
        if include_band_toa:
            sample = np.concatenate((sample, np.repeat(sample[8:9], len(BAND_TOA), axis=0)), axis=0)
        with rasterio.open(annual_path(root, year), "w", **profile) as target:
            target.write(sample)
            target.descriptions = bands
        roads[str(year)] = {"as_of": f"{year}-04-30", "path": "demo_roads.geojson"}
    gpd.GeoDataFrame(geometry=[LineString([(775000 + col * 10, 1408560), (775000 + col * 10, 1410000)])
                               for col in (6, 45, 84, 123)], crs=profile["crs"]).to_file(
                                   root / "demo_roads.geojson", driver="GeoJSON")
    write_json(root / "demo_road_history.json", roads)
    write_json(root / "forecast_inputs.json", {"schema": SCHEMA, "provenance": "SYNTHETIC",
               "sources": ["generated demo arrays"], "dry_season": "simulated January–April"})
