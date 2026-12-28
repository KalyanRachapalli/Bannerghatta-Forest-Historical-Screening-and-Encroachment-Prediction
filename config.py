"""Configuration for the satellite-based change screening application.

All filesystem locations are derived from this module location or environment
variables, keeping the project portable between Windows and Linux.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

GEE_PROJECT_ID = os.environ.get("GEE_PROJECT_ID", "").strip()
OFFICIAL_ESZ_PATH = Path(os.environ["OFFICIAL_ESZ_PATH"]).expanduser() if os.environ.get("OFFICIAL_ESZ_PATH", "").strip() else None
PAST_START = "2023-01-01"
PAST_END = "2023-04-30"
PRESENT_START = "2026-01-01"
PRESENT_END = "2026-04-30"
PAST_RAIN_START = "2022-07-01"
PAST_RAIN_END = "2022-12-31"
PRESENT_RAIN_START = "2025-07-01"
PRESENT_RAIN_END = "2025-12-31"
TEMPORAL_START_YEAR = 2016
TEMPORAL_END_YEAR = 2026
TEMPORAL_START_MONTH_DAY = (1, 1)
TEMPORAL_END_MONTH_DAY = (4, 30)
ANALYTICAL_BUFFER_METERS = 5_000
TARGET_CRS = "EPSG:32643"
DISPLAY_CRS = "EPSG:4326"
RASTER_NODATA = -9999.0
DEFAULT_SCALE_METERS = 10
FALLBACK_SCALE_METERS = 20
TILE_SIZE_METERS = 5_000
MAX_DISTANCE_GRID_PIXELS = 60_000_000
MIN_HOLDOUT_BLOCKS = 5
MIN_TOTAL_BLOCKS = 15
BLOCK_SIZE_METERS = 2_000
MAX_SAMPLES_PER_BLOCK_FRACTION = 0.10
DEFAULT_TOTAL_SAMPLES = 5_000
RANDOM_SEED = 42
PIPELINE_SCHEMA_VERSION = "2.6"
DATASET_VERSION_KEY = "S2_SR_HARMONIZED|S2_HARMONIZED|B12_dNBR_v1|WDPA_current|NASADEM_001|Hansen_2025_v1_13|CHIRPS_DAILY|OSM_current"
DEFAULT_DNDVI_THRESHOLD = -0.15
DEFAULT_DNDBI_THRESHOLD = 0.10
DEFAULT_MIN_PATCH_PIXELS = 25
DEFAULT_HIGH_RISK_PERCENT = 70.0
DEFAULT_MEDIUM_RISK_PERCENT = 40.0


def _default_cache_dir() -> Path:
    """Return an overridable, platform-neutral local cache directory."""
    configured = os.environ.get("SATELLITE_SCREENING_CACHE_DIR")
    return Path(configured).expanduser() if configured else Path(__file__).resolve().parent / ".cache"


CACHE_DIR = _default_cache_dir()


@dataclass(frozen=True)
class PipelineSettings:
    """Runtime settings used to build a reproducible input artifact bundle."""

    gee_project_id: str = GEE_PROJECT_ID
    cache_dir: Path = CACHE_DIR
    scale_meters: int = DEFAULT_SCALE_METERS
    fallback_scale_meters: int = FALLBACK_SCALE_METERS
    tile_size_meters: int = TILE_SIZE_METERS
    buffer_meters: int = ANALYTICAL_BUFFER_METERS
    target_crs: str = TARGET_CRS
    nodata: float = RASTER_NODATA
    use_drive_export: bool = False
    official_esz_path: Path | None = OFFICIAL_ESZ_PATH

    def validated(self) -> PipelineSettings:
        """Validate values that affect spatial processing and return ``self``."""
        if self.scale_meters <= 0 or self.fallback_scale_meters <= 0:
            raise ValueError("Raster scale values must be positive meters.")
        if self.tile_size_meters <= 0 or self.buffer_meters <= 0:
            raise ValueError("Tile size and analytical buffer must be positive meters.")
        if self.nodata >= -1_000:
            raise ValueError("Raster nodata must remain a clearly out-of-range negative value.")
        return self
