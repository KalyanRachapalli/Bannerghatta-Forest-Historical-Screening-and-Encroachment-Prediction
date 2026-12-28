"""Acquire an aligned, resumable local archive for both Bannerghatta workflows."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import UTC, datetime
from io import BytesIO
from itertools import cycle
from pathlib import Path
from threading import Lock

import geopandas as gpd
import numpy as np
import rasterio
import requests
from ee.ee_exception import EEException
from rasterio.features import geometry_mask, rasterize
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt
from shapely.geometry import box, mapping, shape

from atomic_io import atomic_path
from forecast_data import (
    NODATA,
    PAIR_YEARS,
    SCHEMA,
    YEARS,
    _export_year,
    annual_bands,
    annual_path,
    write_json,
)
from gee_pipeline import initialise_earth_engine

CRS = "EPSG:32643"
ARCHIVE = "bannerghatta-local-1"
SR = "COPERNICUS/S2_SR_HARMONIZED"
TOA = "COPERNICUS/S2_HARMONIZED"
DW = "GOOGLE/DYNAMICWORLD/V1"
RAIN = "UCSB-CHG/CHIRPS/DAILY"
PARK = "WCMC/WDPA/current/polygons"
PARK_ATLAS = ("https://github.com/yashveeeeeeer/india-geodata/releases/download/environment/forests/"
              "GatiShakti_Wildlife_Sanctuaries_and_National_Parks.parquet")
SRTM = "USGS/SRTMGL1_003"
WC = "ESA/WorldCover/v100"
HANSEN = "UMD/hansen/global_forest_change_2023_v1_11"
MODEL = annual_bands(True, True)
SENTINEL = ("B2", "B3", "B4", "B8", "B11", "B12", "NDVI", "NBR", "NDBI", "toa_fallback")
DYNAMIC = ("label", "built", "trees")
STATIC = {"srtm_terrain_10m.tif": ("elevation", "slope", "aspect"),
          "esa_worldcover_2020_10m.tif": ("Map",), "forest_mask.tif": ("forest_mask",),
          "water_mask.tif": ("water_mask",), "hansen_gfc_10m.tif": ("treecover2000", "lossyear")}
LOGGER = logging.getLogger(__name__)
DOWNLOAD_URL_LOCK = Lock()
OVERPASS = ("https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter")
OSM = {"roads": {"highway": True},
       "settlements": {"building": True, "place": ["city", "town", "village", "hamlet"],
                       "landuse": ["residential", "commercial", "industrial", "retail"]}}


def now():
    return datetime.now(UTC).isoformat()


def progress(name, done, total):
    filled = 20 * done // total
    print(f"{name} [{'#' * filled}{'.' * (20 - filled)}] {done}/{total}", flush=True)


def retry(action, *, stop=None):
    for attempt in range(3):
        try:
            return action()
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if attempt == 2 or status in {400, 401, 403, 404} or (stop and stop(exc)):
                raise
            LOGGER.warning("Attempt %d failed: %s", attempt + 1, exc)
            time.sleep(2 ** attempt)


def parse_years(values):
    selected = set()
    for term in ",".join(values).split(","):
        ends = term.split("-")
        if len(ends) not in {1, 2} or any(not item.isdecimal() for item in ends):
            raise ValueError(f"Invalid year range: {term}")
        first, last = int(ends[0]), int(ends[-1])
        if first not in YEARS or last not in YEARS or last < first:
            raise ValueError("Choose years from 2016 through 2026 in ascending ranges.")
        selected.update(range(first, last + 1))
    return sorted(selected)


def vector(path):
    try:
        frame = gpd.read_file(path)
        if frame.crs and not frame.empty and frame.geometry.notna().all() and not frame.geometry.is_empty.any():
            return frame
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def save_vector(frame, path):
    with atomic_path(path) as temp:
        frame.to_crs(4326).to_file(temp, driver="GeoJSON", index=False)


def park_from_atlas():
    def query():
        with requests.get(PARK_ATLAS, timeout=(15, 90)) as response:
            response.raise_for_status()
            return gpd.read_parquet(BytesIO(response.content),
                                    columns=["name", "category", "state", "source", "geometry"])
    frame = retry(query)
    selected = frame.loc[frame["name"].str.casefold().eq("bannerghatta national park")
                         & frame["category"].eq("National Park")
                         & frame["state"].eq("Karnataka")
                         & frame["source"].eq("State Forest Department Data")]
    if len(selected) != 1:
        raise ValueError("The GatiShakti data did not return the State Forest Department park polygon.")
    return selected.geometry


def boundaries(root, buffer_m, engine, park_file=None):
    path = root / "bannerghatta_boundary.geojson"
    frame = vector(path)
    if frame is None:
        if park_file:
            supplied = vector(park_file)
            if supplied is None:
                raise ValueError("Provide a readable park polygon with a CRS using --park-boundary.")
            park_outline = supplied.geometry
            source = f"User-supplied park boundary: {park_file.name}"
        else:
            ee = engine()
            parks = ee.FeatureCollection(PARK).filter(ee.Filter.eq("ISO3", "IND")).filter(
                ee.Filter.eq("DESIG_ENG", "National Park"))
            names = retry(lambda: parks.aggregate_array("NAME").getInfo())
            matches = [n for n in names if isinstance(n, str) and "bannerghatta" in n.casefold()]
            if matches:
                geom = retry(lambda: parks.filter(ee.Filter.inList("NAME", matches)).geometry().getInfo())
                park_outline = gpd.GeoSeries([shape(geom)], crs=4326)
                source = PARK
            else:
                LOGGER.info("Using the named National Park polygon from the GatiShakti State Forest Department data.")
                park_outline = park_from_atlas()
                source = PARK_ATLAS
        if not park_outline.geom_type.isin(["Polygon", "MultiPolygon"]).all():
            raise ValueError("The park boundary must contain polygon geometries.")
        park = park_outline.to_crs(CRS).make_valid().union_all()
        if park.is_empty or park.geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError("The park boundary has no valid polygon area.")
        frame = gpd.GeoDataFrame({"name": ["park_boundary", "analytical_buffer"], "buffer_m": [0, buffer_m],
                                  "boundary_source": [source, source]},
                                 geometry=[park, park.buffer(buffer_m)], crs=CRS)
        save_vector(frame, path)
        frame = gpd.read_file(path)
    roi = frame.loc[frame["name"] == "analytical_buffer"]
    if park_file:
        supplied = vector(park_file)
        park_rows = frame.loc[frame["name"] == "park_boundary"].to_crs(CRS)
        original = park_rows.geometry.union_all().normalize()
        if supplied is None or not original.equals_exact(
                supplied.to_crs(CRS).geometry.make_valid().union_all().normalize(), tolerance=.001):
            raise ValueError("The supplied park boundary differs from the saved one. Choose another --data-dir.")
    if len(roi) != 1 or int(roi.iloc[0]["buffer_m"]) != buffer_m:
        raise ValueError("The archive has a different buffer. Choose another --data-dir.")
    alias = root / "aoi_boundaries.geojson"
    if not alias.exists() or alias.read_bytes() != path.read_bytes():
        with atomic_path(alias) as temp:
            shutil.copyfile(path, temp)
    return roi.to_crs(CRS).geometry.iloc[0], roi.iloc[0]["boundary_source"]


def grid_for(roi):
    west, south, east, north = roi.bounds
    left, bottom = math.floor(west / 10), math.floor(south / 10)
    right, top = math.ceil(east / 10), math.ceil(north / 10)
    return {"driver": "GTiff", "width": right - left, "height": top - bottom,
            "transform": from_origin(left * 10, top * 10, 10, 10), "crs": CRS, "dtype": "float32",
            "nodata": NODATA, "compress": "deflate", "tiled": True, "blockxsize": 256,
            "blockysize": 256, "predictor": 3, "BIGTIFF": "IF_SAFER"}


def valid_raster(path, grid, names, key):
    if not path.is_file():
        return False
    try:
        with rasterio.open(path) as src:
            if (src.descriptions != tuple(names) or src.nodata != NODATA or src.crs != grid["crs"] or src.transform != grid["transform"]
                    or src.shape != (grid["height"], grid["width"]) or src.tags().get("ARCHIVE_KEY") != key):
                return False
            for _, w in src.block_windows(1):
                src.read(window=w)
            return True
    except (OSError, rasterio.errors.RasterioError):
        return False


def windows(grid, step):
    for row in range(0, grid["height"], step):
        for col in range(0, grid["width"], step):
            yield Window(col, row, min(step, grid["width"]-col), min(step, grid["height"]-row))


def get_tile(image, grid, names, key, path):
    def fetch():
        req = {"crs": CRS, "crs_transform": list(grid["transform"])[:6],
               "dimensions": [grid["width"], grid["height"]], "format": "GEO_TIFF"}
        # Earth Engine shares an httplib2 client for URL creation.
        with DOWNLOAD_URL_LOCK:
            url = image.getDownloadURL(req)
        with requests.get(url, timeout=(15, 120)) as response:
            response.raise_for_status()
            with MemoryFile(response.content) as mem, mem.open() as src:
                if (src.shape != (grid["height"], grid["width"]) or src.count != len(names)
                        or src.crs != CRS or not src.transform.almost_equals(grid["transform"])):
                    raise ValueError("Earth Engine returned a tile on the wrong grid or with missing bands.")
                with atomic_path(path) as temp, rasterio.open(temp, "w", count=len(names), **grid) as dst:
                    dst.write(src.read())
                    dst.descriptions = names
                    dst.update_tags(ARCHIVE_KEY=key)
    span = max(grid["width"], grid["height"])
    can_split = span > 128
    def can_subdivide(exc):
        if not can_split or not isinstance(exc, (EEException, requests.RequestException)):
            return False
        message = str(exc).lower()
        return isinstance(exc, requests.Timeout) or any(reason in message for reason in
                      ("memory limit", "request size", "computation timed out", "deadline exceeded"))

    try:
        retry(fetch, stop=can_subdivide)
        return
    except (EEException, requests.RequestException) as exc:
        if not can_subdivide(exc):
            raise
        LOGGER.warning("Splitting tile %s after an Earth Engine timeout or size limit.", path.name)
    subtiles = []
    with atomic_path(path) as temp, rasterio.open(temp, "w", count=len(names), **grid) as dst:
        dst.descriptions = names
        dst.update_tags(ARCHIVE_KEY=key)
        for window in windows(grid, math.ceil(span / 2)):
            local = dict(grid, transform=rasterio.windows.transform(window, grid["transform"]),
                         width=window.width, height=window.height)
            part = path.with_name(f"{path.stem}_{window.row_off}_{window.col_off}_{local['width']}_{local['height']}.tif")
            if not valid_raster(part, local, names, key):
                get_tile(image, local, names, key, part)
            subtiles.append(part)
            with rasterio.open(part) as src:
                dst.write(src.read(), window=window)
    for part in subtiles:
        part.unlink(missing_ok=True)


def export_group(root, label, products, grid, key, build, roi, *, workers=3):
    """Share one remote request per tile across related local outputs."""
    missing = {p: bands for p, bands in products.items() if not valid_raster(root / p, grid, bands, key)}
    if not missing:
        return
    image, names, counts = build()
    image = image.select(list(names)).toFloat().unmask(NODATA, False)
    side_limit = 512 if label == "static" else 256
    step = min(side_limit, math.isqrt(24 * 1024**2 // (4 * len(names))))
    tiles, outside = [], []
    for win in windows(grid, step):
        bounds = rasterio.windows.bounds(win, grid["transform"])
        (tiles if roi.intersects(box(*bounds)) else outside).append(win)

    def stage(win):
        local = dict(grid, transform=rasterio.windows.transform(win, grid["transform"]),
                     width=win.width, height=win.height)
        tile = root / ".tiles" / key / label / f"{win.row_off}_{win.col_off}.tif"
        reused = valid_raster(tile, local, names, key)
        if not reused:
            get_tile(image, local, names, key, tile)
        return tile, reused

    staged = []
    with ExitStack() as files:
        pool = files.enter_context(ThreadPoolExecutor(max_workers=workers, thread_name_prefix="archive-tile"))
        writers = {}
        for path, bands in missing.items():
            temp = files.enter_context(atomic_path(root / path))
            dst = files.enter_context(rasterio.open(temp, "w", count=len(bands), **grid))
            dst.descriptions = bands
            dst.update_tags(ARCHIVE_KEY=key, CREATED_UTC=now(), SCENES=json.dumps(counts))
            writers[path] = (dst, [names.index(n) + 1 for n in bands])
        for win in outside:
            for dst, indexes in writers.values():
                dst.write(np.full((len(indexes), win.height, win.width), NODATA, dtype="float32"), window=win)

        started = time.perf_counter()
        print(f"{label}: processing {len(tiles)} AOI tiles with {workers} workers", flush=True)
        pending = {pool.submit(stage, win): win for win in tiles}
        reused = 0
        try:
            for done, future in enumerate(as_completed(pending), start=1):
                win = pending[future]
                tile, was_cached = future.result()
                reused += was_cached
                staged.append(tile)
                with rasterio.open(tile) as src:
                    for dst, indexes in writers.values():
                        dst.write(src.read(indexes), window=win)
                elapsed = time.perf_counter() - started
                progress(f"{label} ({reused} reused, {elapsed:.0f}s)", done, len(tiles))
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    for tile in staged:
        tile.unlink(missing_ok=True)


def year_products(year):
    return {f"sentinel2_{year}.tif": SENTINEL, f"dynamic_world_{year}.tif": DYNAMIC,
            annual_path(Path("."), year).as_posix(): MODEL}


def year_image(ee, region, year):
    normal = ee.ImageCollection(RAIN).filterDate("1981-01-01", "2011-01-01").mean().multiply(365.2425)
    stack, counts = retry(lambda: _export_year(ee, region, year, normal, include_built_probability=True,
                                              include_band_toa=True, local_layers=True))
    if not (counts["sr_scenes"] or counts["matched_toa_scenes"]):
        raise ValueError(f"No dry-season Sentinel-2 scenes for {year}.")
    s2 = stack.select(["blue", "green", "red", "nir", "swir1", "swir2"], list(SENTINEL[:6]))
    for label, left, right in (("NDVI", "B8", "B4"), ("NBR", "B8", "B12"), ("NDBI", "B11", "B8")):
        a, b = s2.select(left), s2.select(right)
        denominator = a.add(b)
        s2 = s2.addBands(a.subtract(b).divide(denominator).updateMask(denominator.neq(0)).rename(label))
    return stack.addBands(s2), (*MODEL, *DYNAMIC, *SENTINEL[:-1]), counts


def static_image(ee, region):
    terrain = ee.Terrain.products(ee.Image(SRTM).select("elevation")).select(["elevation", "slope", "aspect"])
    cover = ee.ImageCollection(WC).first().select("Map")
    image = terrain.addBands(cover).addBands(cover.eq(10).rename("forest_mask")).addBands(
        cover.eq(80).rename("water_mask"))
    hansen = ee.Image(HANSEN)
    canopy = hansen.select("treecover2000")
    loss = hansen.select("lossyear").unmask(0).updateMask(canopy.mask())
    image = image.addBands(canopy).addBands(loss)
    return image.clip(region), tuple(name for names in STATIC.values() for name in names), {}


def osm_cell(polygon, tags, temp, endpoint):
    import osmnx as ox
    west, south, east, north = polygon.bounds
    bbox = f"({south},{west},{north},{east})"
    tests = []
    for tag, values in tags.items():
        selector = f'["{tag}"]' if values is True else f'["{tag}"~"^({"|".join(values)})$"]'
        element = "way" if tag == "highway" else "nwr"
        tests.append(f"{element}{selector}{bbox};")
    if "highway" in tags:
        query = f"[out:xml][timeout:25];{tests[0]}(._;>;);out body;"
    else:
        query = "[out:xml][timeout:55];(" + "".join(tests) + ");(._;>>;);out body;"
    with requests.get(endpoint, params={"data": query},
                       headers={"User-Agent": "BannerghattaForestMonitor/1.0"}, timeout=(15, 120)) as response:
        response.raise_for_status()
        doc = ET.fromstring(response.content)
        if doc.tag != "osm":
            raise ValueError(f"Overpass returned a non-OSM response from {endpoint}.")
        if doc.find("remark") is not None:
            raise RuntimeError(doc.findtext("remark"))
        if not len(doc.findall("node")):
            return gpd.GeoDataFrame(geometry=[], crs=4326)
        temp.write_bytes(response.content)
    try:
        return ox.features_from_xml(temp, tags=tags).reset_index()
    except ox._errors.InsufficientResponseError:
        return gpd.GeoDataFrame(geometry=[], crs=4326)


def fetch_osm(root, kind, extent, osm_xml=None):
    import pandas as pd
    path = root / f"osm_{kind}.geojson"
    saved = vector(path)
    if saved is not None:
        return saved
    if osm_xml:
        import osmnx as ox

        bbox = gpd.GeoSeries([extent], crs=CRS).to_crs(4326).iloc[0]
        merged = ox.features_from_xml(osm_xml, polygon=bbox, tags=OSM[kind]).reset_index().to_crs(CRS)
        merged = merged[[c for c in ("element", "id", *OSM[kind], "geometry") if c in merged]]
        merged.geometry = merged.geometry.make_valid()
        merged = merged.clip(extent)
        if merged.empty:
            raise ValueError(f"The supplied OSM extract has no {kind} within the requested extent.")
        save_vector(merged, path)
        return merged
    west, south, east, north = extent.bounds
    parts = []
    endpoints = (os.environ["BANNERGHATTA_OVERPASS_URL"],) if os.environ.get("BANNERGHATTA_OVERPASS_URL") else OVERPASS
    hosts = cycle(endpoints)
    cells = [box(x, y, min(x + 5000, east), min(y + 5000, north))
             for x in np.arange(west, east, 5000) for y in np.arange(south, north, 5000)]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for i, cell in enumerate(cells):
            cache = root / ".tiles" / "osm" / kind / f"{i}.geojson"
            if cache.exists():
                try:
                    parts.append(gpd.read_file(cache))
                    continue
                except (OSError, ValueError, RuntimeError):
                    pass
            poly = gpd.GeoSeries([cell], crs=CRS).to_crs(4326).iloc[0]
            frame = retry(lambda poly=poly: osm_cell(poly, OSM[kind], Path(tmp) / "cell.osm", next(hosts)))
            frame = frame[[c for c in ("element", "id", *OSM[kind], "geometry") if c in frame]]
            save_vector(frame, cache)
            parts.append(frame)
            progress(f"OSM {kind}", i+1, len(cells))
    merged = pd.concat([part for part in parts if not part.empty], ignore_index=True) if any(
        not part.empty for part in parts) else None
    if merged is None:
        raise ValueError(f"No mapped OSM {kind} in the query area. Check the Overpass response.")
    merged = merged.drop_duplicates(["element", "id"]).to_crs(CRS)
    merged.geometry = merged.geometry.make_valid()
    merged = merged.clip(extent)
    if merged.empty:
        raise ValueError(f"No OSM {kind} remained after clipping to the requested extent.")
    save_vector(merged, path)
    return merged


def save_distance(path, frame, grid, roi, halo, key, name):
    if valid_raster(path, grid, (name,), key):
        return
    # Compute independently in strips, with a halo. Expand until every distance is
    # established or the edge of the downloaded OSM extent is reached.
    geo = frame.to_crs(CRS).geometry
    left, bottom, right, top = rasterio.transform.array_bounds(grid["height"], grid["width"], grid["transform"])
    extent = box(left-halo, bottom-halo, right+halo, top+halo)
    with atomic_path(path) as temp, rasterio.open(temp, "w", count=1, **grid) as dst:
        dst.descriptions = (name,)
        dst.update_tags(ARCHIVE_KEY=key, CREATED_UTC=now(), UNOBSERVED="nearest feature outside surveyed extent possible")
        for w in windows(grid, 512):
            transform = rasterio.windows.transform(w, grid["transform"])
            shape2d = (w.height, w.width)
            inside = geometry_mask([roi], out_shape=shape2d, transform=transform, invert=True)
            out = np.full(shape2d, NODATA, "float32")
            if inside.any():
                # A nearest feature beyond the halo might lie outside the queried area.
                # Use all features in the query extent if a larger search radius is needed.
                pad = halo // 10
                while True:
                    area = Window(w.col_off-pad, w.row_off-pad, w.width+2*pad, w.height+2*pad)
                    search = box(*rasterio.windows.bounds(area, grid["transform"]))
                    subset = geo.iloc[geo.sindex.query(search, predicate="intersects")]
                    if len(subset):
                        burned = rasterize(subset, out_shape=(area.height, area.width), all_touched=True,
                                           transform=rasterio.windows.transform(area, grid["transform"]))
                        if burned.any():
                            dist = distance_transform_edt(burned == 0, sampling=10)[pad:pad+w.height, pad:pad+w.width]
                            if dist[inside].max() <= (pad-1)*10 or search.covers(extent):
                                yy, xx = np.indices(shape2d)
                                xs, ys = transform.c+(xx+.5)*10, transform.f-(yy+.5)*10
                                edge = np.minimum.reduce((xs-extent.bounds[0], extent.bounds[2]-xs,
                                                          ys-extent.bounds[1], extent.bounds[3]-ys))
                                known = inside & (dist + 10 < edge)
                                out[known] = dist[known]
                                break
                    if search.covers(extent):
                        break
                    pad *= 2
            dst.write(out, 1, window=w)


def acquire(root, years, buffer_m, project, park_file=None, osm_xml=None, *, tile_workers=3):
    root.mkdir(parents=True, exist_ok=True)
    ee = None
    def engine():
        nonlocal ee
        if ee is None:
            ee = initialise_earth_engine(project)
        return ee

    manifest_path = root / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if manifest and (manifest.get("schema") != ARCHIVE or manifest.get("buffer_m") != buffer_m):
        raise ValueError("This directory holds another archive configuration. Choose a new --data-dir.")
    roi, boundary_source = boundaries(root, buffer_m, engine, park_file)
    grid = grid_for(roi)
    key = hashlib.sha256(ARCHIVE.encode() + roi.normalize().wkb).hexdigest()
    if manifest and manifest.get("grid_key") != key:
        raise ValueError("The boundary differs from this archive's grid. Choose a new directory.")
    osm_source = f"OSM XML: {osm_xml.name}" if osm_xml else "OpenStreetMap/Overpass"
    osm_sources = manifest.setdefault("osm_vector_sources", {})
    recorded_osm_sources = sorted({osm_source, *osm_sources.values()})
    bbox = rasterio.transform.array_bounds(grid["height"], grid["width"], grid["transform"])
    manifest.update(schema=ARCHIVE, grid_key=key, buffer_m=buffer_m, crs=CRS, resolution_m=10, bounds=bbox,
                    transform=list(grid["transform"])[:6], width=grid["width"], height=grid["height"],
                    boundary_source=boundary_source,
                    sources=[boundary_source, *recorded_osm_sources, SR, TOA, DW, SRTM, WC, HANSEN, RAIN, "NASA/NASADEM_HGT/001"],
                    season="January 1 through April 30", provenance="REAL")
    records = manifest.setdefault("years", {})
    def checkpoint():
        manifest["updated_utc"] = now()
        manifest["available_years"] = sorted(map(int, records))
        write_json(manifest_path, manifest)
    checkpoint()
    region_mapping = mapping(gpd.GeoSeries([roi], crs=CRS).to_crs(4326).iloc[0])
    def region():
        return engine().Geometry(region_mapping)
    export_group(root, "static", STATIC, grid, key, lambda: static_image(engine(), region()), roi, workers=tile_workers)
    static = manifest.setdefault("static", {})
    vectors = manifest.setdefault("vectors", {})
    for name, bands in STATIC.items():
        with rasterio.open(root / name) as src:
            static[name] = {"bands": bands, "created_utc": src.tags()["CREATED_UTC"]}
    park_path = root / "bannerghatta_boundary.geojson"
    vectors[park_path.name] = datetime.fromtimestamp(park_path.stat().st_mtime, UTC).isoformat()
    checkpoint()
    for year in years:
        products = year_products(year)
        export_group(root, str(year), products, grid, key, lambda year=year: year_image(engine(), region(), year), roi,
                     workers=tile_workers)
        with rasterio.open(root / f"sentinel2_{year}.tif") as src:
            tags = src.tags()
            sr_pixels = toa_pixels = 0
            for _, w in src.block_windows(1):
                flags = src.read(len(SENTINEL), window=w)
                sr_pixels += int((flags == 0).sum())
                toa_pixels += int((flags == 1).sum())
            if not (sr_pixels or toa_pixels):
                raise ValueError(f"{year}: no valid reflectance pixels in the buffered park.")
            records[str(year)] = {"created_utc": tags["CREATED_UTC"], "products": products,
                                  "sr_pixels": sr_pixels, "toa_pixels": toa_pixels,
                                  "source_flag": "toa_fallback: B8 source (0=SR, 1=TOA)",
                                  "scene_counts": json.loads(tags["SCENES"])}
        checkpoint()
    available = set(map(int, records))
    forecast_years = tuple(YEARS) if set(YEARS) <= available else PAIR_YEARS
    if set(forecast_years) <= available:
        write_json(root / "forecast_inputs.json", {"schema": SCHEMA, "provenance": "REAL",
                   "sources": manifest["sources"], "dry_season": manifest["season"],
                   "available_years": forecast_years,
                   "scene_counts": {str(year): records[str(year)]["scene_counts"] for year in forecast_years}})
    west, south, east, north = bbox
    extent = box(west - buffer_m, south - buffer_m, east + buffer_m, north + buffer_m)
    for kind in OSM:
        distances = root / f"dist_to_{kind}.tif"
        frame = fetch_osm(root, kind, extent, osm_xml=osm_xml)
        name = f"distance_to_{kind}_m"
        save_distance(distances, frame, grid, roi, buffer_m, key, name)
        with rasterio.open(distances) as src:
            static[distances.name] = {"bands": [name], "created_utc": src.tags()["CREATED_UTC"]}
        vector_path = root / f"osm_{kind}.geojson"
        osm_sources.setdefault(vector_path.name, osm_source)
        vectors[vector_path.name] = datetime.fromtimestamp(vector_path.stat().st_mtime, UTC).isoformat()
        checkpoint()
    print(f"Archive: {manifest_path.resolve()} | cached years: {', '.join(sorted(records))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/bannerghatta_local"))
    parser.add_argument("--years", nargs="+", default=[str(year) for year in PAIR_YEARS],
                        help="Years or inclusive ranges. Default: 2021 2026.")
    parser.add_argument("--buffer-km", type=int, choices=range(2, 6), default=5)
    parser.add_argument("--project", default=os.environ.get("GEE_PROJECT_ID", ""))
    parser.add_argument("--park-boundary", type=Path, help="Official park GeoJSON supplied for a new archive.")
    parser.add_argument("--osm-xml", type=Path, help="Local .osm extract covering the park and distance halo, in place of Overpass.")
    parser.add_argument("--tile-workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        years = parse_years(args.years)
        print(f"{args.data_dir.resolve()} | {CRS}, 10 m | park + {args.buffer_km} km")
        if args.dry_run:
            print("Boundary, OSM roads and settlements, distances,", ", ".join(STATIC))
            for y in years:
                print(y, ", ".join(year_products(y)))
            return
        acquire(args.data_dir, years, args.buffer_km*1000, args.project, args.park_boundary, args.osm_xml,
                tile_workers=args.tile_workers)
    except (ValueError, OSError, RuntimeError, EEException) as exc:
        parser.exit(1, f"Download stopped: {exc}\n")


if __name__ == "__main__":
    main()

