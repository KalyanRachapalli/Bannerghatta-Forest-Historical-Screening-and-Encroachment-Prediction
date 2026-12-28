"""Compare two downloaded dry-season composites on their native grid, entirely offline."""
from __future__ import annotations

import json
import shutil
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from time import perf_counter

import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform_geom
from shapely.geometry import shape

from atomic_io import atomic_path
from forecast_data import BUILT, NODATA, TREE, YEARS, write_json
from slack_integration import notify as slack_notify
from slack_integration.messages import ARCHIVE as SLACK_ARCHIVE

DIFFERENCES = ("start_ndvi", "end_ndvi", "delta_ndvi", "delta_ndbi", "forest_to_built")


def cached_years(root):
    manifest = json.loads((root / "download_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "bannerghatta-local-1" or manifest.get("crs") != "EPSG:32643" or manifest.get("resolution_m") != 10:
        raise ValueError("Expected a Bannerghatta local 10 m archive.")
    return sorted(year for year in YEARS if str(year) in manifest.get("years", {})
                  and all((root / f"{source}_{year}.tif").is_file() for source in ("sentinel2", "dynamic_world")))


def season_year(value):
    text = str(value)
    return int(text) if len(text) == 4 and text.isdecimal() else date.fromisoformat(text).year


def screen_period(root: Path, output: Path, start, end):
    started = perf_counter()
    stage = "screen_validation"

    def progress(name):
        nonlocal stage
        stage = name

    slack_notify.started(output, SLACK_ARCHIVE, mode="local", period=(start, end), scale=10)
    try:
        result = _screen_period(root, output, start, end, progress)
    except (Exception, KeyboardInterrupt) as exc:
        slack_notify.failed(output, SLACK_ARCHIVE, stage,
                            event="cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                            period=(start, end))
        raise
    slack_notify.completed(output, SLACK_ARCHIVE, seconds=perf_counter() - started)
    return result


def _screen_period(root: Path, output: Path, start, end, progress):
    first, last = season_year(start), season_year(end)
    years = cached_years(root)
    if not (first < last and first in years and last in years):
        raise ValueError(f"Choose two different cached years, earliest first. Available years: {years}")
    if (output / "period_summary.json").exists():
        raise ValueError(f"Screening already exists at {output}. Choose another output directory.")
    progress("screen_raster")
    converted = observed = 0
    with ExitStack() as files:
        s0, s1, d0, d1 = [files.enter_context(rasterio.open(root / f"{product}_{year}.tif"))
                           for product in ("sentinel2", "dynamic_world") for year in (first, last)]
        if s0.crs != "EPSG:32643" or tuple(s0.transform)[:2] != (10, 0) or (s0.transform.d, s0.transform.e) != (0, -10):
            raise ValueError("Expected north-up EPSG:32643, 10 m imagery.")
        if any((src.crs, src.transform, src.shape) != (s0.crs, s0.transform, s0.shape) for src in (s1, d0, d1)):
            raise ValueError("Historical inputs are on different grids.")
        profile = dict(s0.profile, count=len(DIFFERENCES), dtype="float32", nodata=NODATA, compress="deflate")
        indices = [[src.descriptions.index(name) + 1 for name in names] for src, names in
                   ((s0, ("NDVI", "NDBI")), (s1, ("NDVI", "NDBI")), (d0, ("label",)), (d1, ("label",)))]
        with atomic_path(output / "historical_change.tif") as temp, rasterio.open(temp, "w", **profile) as dst:
            dst.descriptions = DIFFERENCES
            dst.update_tags(START_YEAR=first, END_YEAR=last, SEASON="January-April")
            for _, w in s0.block_windows(1):
                before, after, old, new = [src.read(bands, window=w, masked=True) for src, bands in
                                           zip((s0, s1, d0, d1), indices, strict=True)]
                delta = np.ma.masked_invalid(after - before)
                known = np.isin(old.data[0], range(9)) & np.isin(new.data[0], range(9))
                known &= ~np.ma.getmaskarray(old)[0] & ~np.ma.getmaskarray(new)[0]
                hits = (old.data[0] == TREE) & (new.data[0] == BUILT) & known
                converted += int(hits.sum())
                observed += int(known.sum())
                dst.write(np.stack([before[0].filled(NODATA), after[0].filled(NODATA),
                                    *delta.filled(NODATA), np.where(known, hits, NODATA)]).astype("float32"), window=w)
    progress("screen_vectors")
    polygon_count = 0
    with rasterio.open(output / "historical_change.tif") as src, atomic_path(output / "forest_to_built.geojson") as dest:
        mask = src.read(5, out_dtype="float32") == 1
        with dest.open("w", encoding="utf-8") as out:
            out.write('{"type":"FeatureCollection","features":[')
            for geom, _ in shapes(mask.astype("uint8"), mask=mask, transform=src.transform):
                if polygon_count:
                    out.write(",")
                area = shape(geom).area
                json.dump({"type": "Feature", "properties": {"area_ha": area / 10000, "start": first, "end": last},
                           "geometry": transform_geom(src.crs, "EPSG:4326", geom)}, out, separators=(",", ":"))
                polygon_count += 1
            out.write("]}")
    # The saved-results viewer needs the study boundary alongside the
    # comparison layers. Keep a copy inside this run so it can load the map
    # without reaching back into the source archive.
    archive_boundary = root / "aoi_boundaries.geojson"
    if archive_boundary.is_file():
        with atomic_path(output / "aoi_boundaries.geojson") as boundary_copy:
            shutil.copyfile(archive_boundary, boundary_copy)
    manifest = json.loads((root / "download_manifest.json").read_text(encoding="utf-8"))
    result = {"start_year": first, "end_year": last, "season": "January-April",
              "provenance": manifest["provenance"], "conversion_ha": converted * .01,
              "conversion_km2": converted * .0001, "paired_land_cover_ha": observed * .01,
              "polygons": polygon_count, "label": "Dynamic World modal trees to modal built"}
    if type(manifest.get("buffer_m")) is int:
        result["analysis_buffer_m"] = manifest["buffer_m"]
    progress("publish")
    write_json(output / "period_summary.json", result)
    return result
