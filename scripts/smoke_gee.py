"""Exercise one live Sentinel-2 composite and the normal tile/mosaic path."""
from __future__ import annotations

import argparse
import faulthandler
import os
import sys
from datetime import date
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rasterio

from config import PipelineSettings
from gee_pipeline import (
    _collection_for_window,
    _export_tiled_stack,
    initialise_earth_engine,
)
from performance import StageRecorder, measure
from synthetic_data import artifact_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-aoi", action="store_true", required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or Path("work") / f"smoke-gee-{os.getpid()}"
    output.mkdir(parents=True, exist_ok=False)
    faulthandler.dump_traceback_later(110, exit=True)
    started = perf_counter()
    settings = PipelineSettings(scale_meters=20, tile_size_meters=1000)
    bounds = (77.575, 12.790, 77.584, 12.798)
    bundle = artifact_bundle(output)
    try:
        with StageRecorder().record(output), measure("live smoke"):
            ee = initialise_earth_engine(settings.gee_project_id)
            aoi = ee.Geometry.Rectangle(list(bounds), geodesic=False)
            with measure("Sentinel-2 composite"):
                image, _, _ = _collection_for_window(ee, aoi, date(2024, 2, 14), "smoke")
            _export_tiled_stack(ee, image.toFloat(), bounds, aoi, bundle, settings,
                                band_descriptions=("B4", "B8", "B11"), reflectance_band_count=3)
            with rasterio.open(bundle.stack_path) as raster:
                assert raster.descriptions == ("B4", "B8", "B11")
                assert raster.crs.to_string() == settings.target_crs
                assert raster.read(1, masked=True).count() > 0
                print(f"Mosaic: {raster.width} x {raster.height}, {raster.count} bands", flush=True)
        assert (output / "run_timings.json").is_file()
        print(f"Live smoke passed in {perf_counter() - started:.1f}s. Results: {output}")
    finally:
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
