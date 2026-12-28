"""Reuse completed Earth Engine inputs independently of model settings."""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tempfile
from datetime import date
from pathlib import Path

from atomic_io import atomic_path
from config import (
    DATASET_VERSION_KEY,
    TEMPORAL_END_YEAR,
    TEMPORAL_START_YEAR,
    PipelineSettings,
)
from performance import measure, record_detail
from synthetic_data import ArtifactBundle, artifact_bundle, load_precomputed_bundle

LOGGER = logging.getLogger(__name__)


def cache_key(settings: PipelineSettings, past: date, current: date) -> str:
    boundary = settings.official_esz_path
    try:
        boundary_id = hashlib.sha256(boundary.read_bytes()).hexdigest() if boundary else "wdpa-proxy"
    except OSError:
        boundary_id = "wdpa-proxy"
    identity = {
        "version": 1, "datasets": DATASET_VERSION_KEY, "past": past.isoformat(), "current": current.isoformat(),
        "annual_years": [TEMPORAL_START_YEAR, TEMPORAL_END_YEAR], "crs": settings.target_crs,
        "scale": settings.scale_meters, "tile_size": settings.tile_size_meters, "nodata": settings.nodata,
        "buffer": settings.buffer_meters,
        "boundary": boundary_id,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]


def product_paths(bundle: ArtifactBundle) -> list[Path]:
    return [bundle.stack_path, bundle.boundaries_path, bundle.roads_path, bundle.rainfall_path,
            bundle.quality_path, bundle.annual_coverage_path, bundle.hansen_2023_24_path,
            bundle.directory / "reflectance_health.json",
            *(bundle.annual_directory / f"annual_{year}.tif"
              for year in range(TEMPORAL_START_YEAR, TEMPORAL_END_YEAR + 1))]


def copy_products(source: ArtifactBundle, destination: ArtifactBundle) -> None:
    for source_file, target_file in zip(product_paths(source), product_paths(destination), strict=True):
        target_file.parent.mkdir(parents=True, exist_ok=True)
        with atomic_path(target_file) as temporary:
            shutil.copyfile(source_file, temporary)


def load_cached(cache_dir: Path, key: str, directory: Path) -> ArtifactBundle | None:
    with measure("live input cache lookup"):
        cached = artifact_bundle(cache_dir / key)
        if not all(path.is_file() and path.stat().st_size for path in product_paths(cached)):
            record_detail(kind="live_cache", key=key, hit=False)
            return None
        load_precomputed_bundle(cached.directory)
        local = artifact_bundle(directory)
        copy_products(cached, local)
        record_detail(kind="live_cache", key=key, hit=True)
        return local


def publish_cache(cache_dir: Path, key: str, source: ArtifactBundle) -> None:
    if not all(path.is_file() and path.stat().st_size for path in product_paths(source)):
        LOGGER.info("Live bundle is missing a sidecar; skipping shared input cache publication.")
        return
    with measure("live input cache publication"):
        cache_dir.mkdir(parents=True, exist_ok=True)
        target = cache_dir / key
        with tempfile.TemporaryDirectory(prefix=f".{key}-", dir=cache_dir) as temporary:
            staged = Path(temporary) / "products"
            copy_products(source, artifact_bundle(staged))
            try:
                staged.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
