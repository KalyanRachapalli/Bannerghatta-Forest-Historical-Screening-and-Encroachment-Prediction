"""Download the real 2021â€“2026 Bannerghatta archive without replacing any files.

The repository's downloader provides Earth Engine recipes, tile downloads and
OSM parsing. This CLI publishes verified files once and isolates force runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from itertools import cycle
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from xml.etree.ElementTree import ParseError

# Import shared recipes without writing bytecode into the existing project.
sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from ee.ee_exception import EEException
from rasterio.merge import merge
from shapely.geometry import box, mapping, shape

import download_bannerghatta_data as shared
from forecast_data import SCHEMA

YEARS = tuple(range(2021, 2027))
BASE_DIR = REPO / "data" / "bannerghatta_local"
BOUNDARY = "bannerghatta_boundary.geojson"
MANIFEST = "download_manifest.json"
HANSEN = "UMD/hansen/global_forest_change_2025_v1_13"
STATIC = {("esa_worldcover_10m.tif" if name == "esa_worldcover_2020_10m.tif" else name): bands
          for name, bands in shared.STATIC.items()}
RECIPE = "bannerghatta-live-2021-2026-v1"
LOG = logging.getLogger(__name__)


def archive_path(parent, force):
    if force:
        parent.mkdir(parents=True, exist_ok=True)
        return Path(mkdtemp(prefix="real_2021_2026-", dir=parent))
    # A legacy archive already occupies the requested directory on this machine.
    manifest = parent / MANIFEST
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")).get("recipe") != RECIPE:
        return parent / "real_2021_2026"
    if (parent / BOUNDARY).is_file() and not manifest.exists():
        frame = shared.vector(parent / BOUNDARY)
        if frame is None or "archive_recipe" not in frame or not frame["archive_recipe"].eq(RECIPE).all():
            return parent / "real_2021_2026"
    return parent


@contextmanager
def archive_lock(root):
    """Hold an operating-system lock for this archive until the writer exits."""
    with (root / ".download.lock").open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"A downloader is already using {root}. Follow that run's progress.") from exc
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"A downloader is already using {root}. Follow that run's progress.") from exc
        # The OS releases the lock when the handle closes, including after a crash.
        yield


def publish(source, destination):
    """Commit a complete file without a race that could overwrite the target."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, destination)


def write_vector(frame, target, scratch):
    candidate = scratch / target.name
    frame.to_crs(4326).to_file(candidate, driver="GeoJSON", index=False)
    saved = shared.vector(candidate)
    if saved is None or not saved.geometry.is_valid.all():
        raise ValueError(f"{target.name}: empty, invalid or unreadable geometry.")
    publish(candidate, target)
    return saved


def read_vector(path):
    frame = shared.vector(path)
    if frame is None or not frame.geometry.is_valid.all():
        raise ValueError(f"{path}: invalid saved vector. Use a new --data-dir or --force for a separate run.")
    return frame


def official_park(engine, dataset, explicit_asset):
    LOG.info("Looking up the park boundary in %s", dataset)
    if dataset == shared.PARK_ATLAS:
        geometry = shared.park_from_atlas()
        park = geometry.to_crs(shared.CRS).make_valid().union_all()
        if park.is_empty or park.geom_type not in {"Polygon", "MultiPolygon"} or not park.is_valid:
            raise ValueError("The GatiShakti record did not return a valid National Park polygon.")
        return park
    ee = engine()
    extent = ee.Geometry.Rectangle([77.35, 12.26, 77.78, 12.95], proj="EPSG:4326", geodesic=False)
    collection = ee.FeatureCollection(dataset).filterBounds(extent)
    if not explicit_asset:
        collection = collection.filter(ee.Filter.eq("ISO3", "IND")).filter(
            ee.Filter.eq("DESIG_ENG", "National Park"))
        names = shared.retry(lambda: collection.aggregate_array("NAME").getInfo())
        matches = [name for name in names if isinstance(name, str) and "bannerghatta" in name.casefold()]
        collection = collection.filter(ee.Filter.inList("NAME", matches))
    if not shared.retry(lambda: collection.size().getInfo()):
        raise ValueError(f"{dataset} returned no Bannerghatta National Park polygon. "
                         "Use --park-asset with a verified official park polygon hosted in Earth Engine.")
    geom = shape(shared.retry(lambda: collection.geometry().getInfo()))
    park = gpd.GeoSeries([geom], crs=4326).to_crs(shared.CRS).make_valid().union_all()
    if park.is_empty or park.geom_type not in {"Polygon", "MultiPolygon"} or not park.is_valid:
        raise ValueError(f"{dataset} did not return a usable park polygon.")
    return park


def boundary(root, engine, buffer_m, dataset, explicit_asset, scratch):
    path = root / BOUNDARY
    if path.exists():
        frame = read_vector(path)
        if ("archive_recipe" not in frame or not frame["archive_recipe"].eq(RECIPE).all()
                or not frame["boundary_source"].eq(dataset).all()):
            raise ValueError("The existing boundary has a different source or archive recipe. Choose a new --data-dir.")
    else:
        park = official_park(engine, dataset, explicit_asset)
        frame = write_vector(gpd.GeoDataFrame(
            {"name": ["park_boundary", "analytical_buffer"], "buffer_m": [0, buffer_m],
             "boundary_source": [dataset, dataset], "archive_recipe": [RECIPE, RECIPE],
             "acquired_utc": [shared.now()] * 2},
            geometry=[park, park.buffer(buffer_m)], crs=shared.CRS), path, scratch)
    row = frame[frame["name"] == "analytical_buffer"]
    if len(row) != 1 or int(row["buffer_m"].iloc[0]) != buffer_m:
        raise ValueError("The archive has a different buffer. Choose a new --data-dir.")
    alias = root / "aoi_boundaries.geojson"
    if alias.exists():
        read_vector(alias)
        if path.read_bytes() != alias.read_bytes():
            raise ValueError(f"{alias}: boundary differs from {path.name}.")
    else:
        publish(path, alias)
    return row.to_crs(shared.CRS).geometry.iloc[0], dataset, str(row["acquired_utc"].iloc[0])


def raster_details(path, grid, bands, key):
    counts = np.zeros(len(bands), dtype="int64")
    with rasterio.open(path) as src:
        tags = src.tags()
        if (src.descriptions != bands or src.nodata != shared.NODATA or src.crs != grid["crs"]
                or src.transform != grid["transform"] or src.shape != (grid["height"], grid["width"])
                or tags.get("ARCHIVE_KEY") != key):
            raise ValueError(f"{path}: wrong grid, bands or archive provenance. Use a fresh --data-dir.")
        if not src.compression or src.compression.name.lower() != "deflate":
            raise ValueError(f"{path}: expected DEFLATE compression.")
        if not tags.get("CREATED_UTC"):
            raise ValueError(f"{path}: the raster has no download timestamp.")
        for _, window in src.block_windows(1):
            values = src.read(window=window)
            counts += (np.isfinite(values) & (values != shared.NODATA)).sum(axis=(1, 2))
    if not counts.all():
        empty = ", ".join(name for name, count in zip(bands, counts, strict=True) if not count)
        raise ValueError(f"{path.name}: Earth Engine or OSM returned empty data for {empty}.")
    return {"bands": bands, "created_utc": tags["CREATED_UTC"], "valid_pixels": counts.tolist(),
            "scene_counts": json.loads(tags.get("SCENES", "{}"))}


def static_image(ee, region):
    terrain = ee.Terrain.products(ee.Image(shared.SRTM).select("elevation")).select(["elevation", "slope", "aspect"])
    land = ee.ImageCollection(shared.WC).first().select("Map")
    forest = ee.Image(HANSEN)
    canopy = forest.select("treecover2000")
    loss = forest.select("lossyear").unmask(0).updateMask(canopy.mask())
    result = terrain.addBands(land).addBands(land.eq(10).rename("forest_mask")).addBands(
        land.eq(80).rename("water_mask")).addBands(canopy).addBands(loss)
    return result.clip(region), tuple(band for bands in STATIC.values() for band in bands), {}


def year_image(ee, region, year):
    dw_count = shared.retry(lambda: ee.ImageCollection(shared.DW).filterBounds(region)
                            .filterDate(f"{year}-01-01", f"{year}-05-01").size().getInfo())
    if not dw_count:
        raise ValueError(f"{year}: {shared.DW} returned no scenes.")
    image, names, counts = shared.year_image(ee, region, year)
    return image, names, {**counts, "dynamic_world_scenes": dw_count}


def exports(root, label, products, roi, grid, key, builder, workers, scratch):
    existing = {}
    for name, bands in products.items():
        target = root / name
        if target.exists():
            existing[name] = raster_details(target, grid, bands, key)
            LOG.info("Reusing %s", target.name)
    if len(existing) == len(products):
        return existing
    image, names, counts = builder()
    image = image.select(list(names)).toFloat().unmask(shared.NODATA, False)
    # 256 Ã— 256 Ã— 29 Ã— 4 bytes is below 32 MiB. Shared transport splits
    # any tile that still hits an Earth Engine size or computation limit.
    windows = [win for win in shared.windows(grid, 256)
               if roi.intersects(box(*rasterio.windows.bounds(win, grid["transform"])))]
    if not windows:
        raise ValueError(f"{label}: no tiles overlap the study area.")

    def tile_for(win):
        tile_dir = root / ".tiles" / key / label
        name = f"{win.row_off}_{win.col_off}.tif"
        target = tile_dir / name
        tile_grid = dict(grid, transform=rasterio.windows.transform(win, grid["transform"]),
                         width=win.width, height=win.height)
        if target.exists():
            if not shared.valid_raster(target, tile_grid, names, key):
                raise ValueError(f"{target}: invalid saved tile. Use a fresh --data-dir.")
        else:
            with TemporaryDirectory(dir=scratch) as directory:
                candidate = Path(directory) / name
                shared.get_tile(image, tile_grid, names, key, candidate)
                if not shared.valid_raster(candidate, tile_grid, names, key):
                    raise ValueError(f"{label}: invalid Earth Engine tile {name}.")
                try:
                    publish(candidate, target)
                except FileExistsError:
                    # An older downloader may already be running without the archive lock.
                    if not shared.valid_raster(target, tile_grid, names, key):
                        raise ValueError(f"{target}: another process published an invalid tile.") from None
        return target

    LOG.info("%s: %d tiles", label, len(windows))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(tile_for, win) for win in windows]
        try:
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                shared.progress(label, done, len(windows))
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    tiles = [future.result() for future in futures]
    mosaic = scratch / f"mosaic-{label}.tif"
    bounds = rasterio.transform.array_bounds(grid["height"], grid["width"], grid["transform"])
    merge(tiles, bounds=bounds, res=10, nodata=shared.NODATA, dtype="float32",
          dst_path=mosaic, dst_kwds={"compress": "deflate", "BIGTIFF": "IF_SAFER"})
    with rasterio.open(mosaic) as source:
        for name, bands in products.items():
            if name in existing:
                continue
            target = root / name
            candidate = scratch / target.name
            source_indexes = [names.index(band) + 1 for band in bands]
            with rasterio.open(candidate, "w", count=len(bands), **grid) as dst:
                dst.descriptions = bands
                dst.update_tags(ARCHIVE_KEY=key, CREATED_UTC=shared.now(), SCENES=json.dumps(counts))
                for _, win in dst.block_windows(1):
                    dst.write(source.read(source_indexes, window=win), window=win)
            existing[name] = raster_details(candidate, grid, bands, key)
            try:
                publish(candidate, target)
            except FileExistsError:
                existing[name] = raster_details(target, grid, bands, key)
    return existing


def osm(root, kind, extent, endpoints, scratch):
    path = root / f"osm_{kind}.geojson"
    if path.exists():
        LOG.info("Reusing %s", path.name)
        frame = read_vector(path)
        if "osm_source" not in frame or frame["osm_source"].isna().any():
            raise ValueError(f"{path}: lacks Overpass provenance.")
        return frame
    west, south, east, north = extent.bounds
    cells = [box(x, y, min(x + 5_000, east), min(y + 5_000, north))
             for x in np.arange(west, east, 5_000) for y in np.arange(south, north, 5_000)]
    rotation = cycle(endpoints)
    parts = []
    for i, cell in enumerate(cells, 1):
        saved = root / ".tiles" / "osm" / kind / f"{kind}-{i}.geojson"
        if saved.exists():
            frame = read_vector(saved)
        else:
            wgs84 = gpd.GeoSeries([cell], crs=shared.CRS).to_crs(4326).iloc[0]

            def fetch(wgs84=wgs84, i=i):
                host = next(rotation)
                data = shared.osm_cell(wgs84, shared.OSM[kind], scratch / f"{kind}-{i}.osm", host)
                return data.assign(osm_source=host, acquired_utc=shared.now())

            frame = shared.retry(fetch)
            if not frame.empty:
                frame.geometry = frame.geometry.make_valid()
                write_vector(frame, saved, scratch)
        if not frame.empty:
            parts.append(frame)
        shared.progress(f"OSM {kind}", i, len(cells))
    if not parts:
        raise ValueError(f"OpenStreetMap returned no {kind} in the park and distance halo.")
    merged = pd.concat(parts, ignore_index=True).drop_duplicates(["element", "id"]).to_crs(shared.CRS).clip(extent)
    return write_vector(merged, path, scratch)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(payload, target, scratch):
    candidate = scratch / target.name
    candidate.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    read_json(candidate)
    publish(candidate, target)


def reuse_annual(root, legacy, years, grid, key, boundary_source, scratch):
    """Import completed REAL Earth Engine products from the same archive grid."""
    source = read_json(legacy / MANIFEST)
    if source.get("provenance") != "REAL" or source.get("boundary_source") != boundary_source:
        raise ValueError("The requested reuse archive has different boundary provenance or is not marked REAL.")
    for year in years:
        if str(year) not in source.get("years", {}):
            continue
        record = source["years"][str(year)]
        for name, bands in shared.year_products(year).items():
            existing = legacy / name
            target = root / name
            if target.exists() or not existing.is_file() or record["products"].get(name) != list(bands):
                continue
            candidate = scratch / target.name
            # Copy into scratch before applying the new archive key. The source always stays read-only.
            shutil.copyfile(existing, candidate)
            raster_details(candidate, grid, bands, source["grid_key"])
            with rasterio.open(candidate, "r+") as raster:
                raster.update_tags(ARCHIVE_KEY=key)
            publish(candidate, target)
            LOG.info("Imported existing real archive data from %s", existing)
            candidate.unlink()


def acquire(root, years, buffer_m, project, dataset, explicit_asset, endpoints, workers, legacy=None):
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / MANIFEST
    manifest = read_json(manifest_path) if manifest_path.exists() else None
    if manifest and (manifest.get("recipe") != RECIPE or manifest.get("available_years") != list(years)):
        raise ValueError(f"{manifest_path}: this completed archive has another recipe or year list. "
                         "Choose a new --data-dir or use --force for a separate run.")
    ee_client = None

    def engine():
        nonlocal ee_client
        if ee_client is None:
            ee_client = shared.initialise_earth_engine(project)
        return ee_client

    with TemporaryDirectory(prefix=".acquire-", dir=root) as workspace:
        scratch = Path(workspace)
        roi, boundary_source, boundary_time = boundary(root, engine, buffer_m, dataset, explicit_asset, scratch)
        grid = shared.grid_for(roi)
        key = hashlib.sha256(RECIPE.encode() + roi.normalize().wkb).hexdigest()
        if legacy is not None:
            reuse_annual(root, legacy, years, grid, key, boundary_source, scratch)

        def region():
            return engine().Geometry(mapping(gpd.GeoSeries([roi], crs=shared.CRS).to_crs(4326).iloc[0]))

        static = exports(root, "static", STATIC, roi, grid, key, lambda: static_image(engine(), region()),
                         workers, scratch)
        seasons = {}
        for year in years:
            products = shared.year_products(year)
            files = exports(root, str(year), products, roi, grid, key,
                            lambda year=year: year_image(engine(), region(), year), workers, scratch)
            scenes = files[f"sentinel2_{year}.tif"]["scene_counts"]
            seasons[str(year)] = {"products": products, "files": files, "scene_counts": scenes,
                                  "created_utc": files[f"sentinel2_{year}.tif"]["created_utc"]}
        bounds = rasterio.transform.array_bounds(grid["height"], grid["width"], grid["transform"])
        west, south, east, north = bounds
        extent = box(west - buffer_m, south - buffer_m, east + buffer_m, north + buffer_m)
        vectors = {BOUNDARY: {"source": boundary_source, "acquired_utc": boundary_time}}
        for kind in shared.OSM:
            frame = osm(root, kind, extent, endpoints, scratch)
            file = f"dist_to_{kind}.tif"
            band = f"distance_to_{kind}_m"
            path = root / file
            if not path.exists():
                candidate = scratch / file
                shared.save_distance(candidate, frame, grid, roi, buffer_m, key, band)
                static[file] = raster_details(candidate, grid, (band,), key)
                publish(candidate, path)
            else:
                static[file] = raster_details(path, grid, (band,), key)
            vectors[f"osm_{kind}.geojson"] = {"sources": sorted(frame["osm_source"].unique().tolist()),
                                               "acquired_utc": sorted(frame["acquired_utc"].astype(str).unique().tolist())}
        osm_sources = sorted({origin for entry in vectors.values() for origin in entry.get("sources", [])})
        sources = [shared.SR, shared.DW, shared.SRTM, shared.WC, HANSEN, shared.RAIN,
                   "NASA/NASADEM_HGT/001", boundary_source, *osm_sources]
        season = "January 1 through April 30"
        inputs = root / "forecast_inputs.json"
        metadata = {"schema": SCHEMA, "provenance": "REAL", "sources": sources, "dry_season": season,
                    "available_years": list(years),
                    "scene_counts": {year: record["scene_counts"] for year, record in seasons.items()}}
        if inputs.exists():
            if read_json(inputs) != metadata:
                raise ValueError(f"{inputs}: saved metadata differs from the verified downloads.")
        else:
            write_json(metadata, inputs, scratch)
        if not manifest:
            write_json({"schema": shared.ARCHIVE, "recipe": RECIPE, "provenance": "REAL",
                        "created_utc": shared.now(), "resolution_m": 10, "crs": shared.CRS,
                        "bounds": bounds, "transform": list(grid["transform"])[:6], "grid_key": key,
                        "width": grid["width"], "height": grid["height"], "buffer_m": buffer_m,
                        "season": season, "available_years": list(years), "sources": sources,
                        "boundary_source": boundary_source, "years": seasons, "static": static,
                        "vectors": vectors}, manifest_path, scratch)
    print(f"Verified real archive: {manifest_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR, help="Dedicated archive directory.")
    parser.add_argument("--years", nargs="+", default=["2021-2026"], help="2021â€“2026 years or inclusive ranges.")
    parser.add_argument("--force", action="store_true",
                        help="Download again into a new directory under --data-dir. Prior files remain intact.")
    parser.add_argument("--buffer-km", type=int, choices=range(2, 6), default=5)
    parser.add_argument("--project", default=os.environ.get("GEE_PROJECT_ID", ""))
    boundaries = parser.add_mutually_exclusive_group()
    boundaries.add_argument("--park-asset", help="Earth Engine asset ID for a verified official park polygon.")
    boundaries.add_argument("--park-from-gatishakti", action="store_true",
                            help="Fetch the State Forest Department record in the published PM GatiShakti dataset.")
    parser.add_argument("--reuse-local-gee", type=Path,
                        help="Import completed REAL Earth Engine files from this same-grid archive, read-only.")
    parser.add_argument("--overpass-url", action="append", help="Overpass interpreter URL. May be repeated.")
    parser.add_argument("--tile-workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without writing files or calling APIs.")
    parser.add_argument("--check-boundary", action="store_true",
                        help="Verify the official boundary source from Earth Engine without writing files.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        years = tuple(shared.parse_years(args.years))
        if not set(years) <= set(YEARS):
            raise ValueError("Only 2021 through 2026 may be requested.")
        parent = args.data_dir.resolve()
        dataset = shared.PARK_ATLAS if args.park_from_gatishakti else args.park_asset or shared.PARK
        if args.dry_run:
            destination = f"{parent} / new real_2021_2026-* folder" if args.force else str(archive_path(parent, False))
            print(f"Destination: {destination}\nYears: {', '.join(map(str, years))}\nGrid: {shared.CRS}, 10 m")
            print(f"Park source: {dataset}; buffer: {args.buffer_km} km")
            print(f"Annual sources: {shared.SR}, {shared.DW}; static: {shared.SRTM}, {shared.WC}, {HANSEN}")
            return
        if args.check_boundary:
            park = official_park(lambda: shared.initialise_earth_engine(args.project), dataset,
                                 args.park_asset is not None)
            print(f"Verified boundary from {dataset}: {park.area / 1_000_000:,.2f} km²")
            return
        root = archive_path(parent, args.force)
        print(f"Downloading real data into {root}", flush=True)
        endpoints = args.overpass_url or ([os.environ["BANNERGHATTA_OVERPASS_URL"]]
                                          if os.environ.get("BANNERGHATTA_OVERPASS_URL") else shared.OVERPASS)
        root.mkdir(parents=True, exist_ok=True)
        with archive_lock(root):
            acquire(root, years, args.buffer_km * 1000, args.project, dataset, args.park_asset is not None,
                    endpoints, args.tile_workers, args.reuse_local_gee)
    except (EEException, OSError, ValueError, RuntimeError, KeyError, ParseError, requests.RequestException) as exc:
        parser.exit(1, f"Download stopped: {exc}\n")


if __name__ == "__main__":
    main()
