"""Validation for user-supplied legally notified ESZ boundaries."""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
from shapely.geometry.base import BaseGeometry

VALIDATION_CRS = "EPSG:32643"
DEFAULT_AREA_RANGE_KM2 = (100.0, 2_000.0)


def validate_esz_geojson(
    path: Path,
    park_boundary: gpd.GeoDataFrame | BaseGeometry,
    *,
    area_range_km2: tuple[float, float] = DEFAULT_AREA_RANGE_KM2,
) -> gpd.GeoDataFrame:
    """Load, validate, dissolve and return an ESZ polygon in EPSG:32643.

    ``park_boundary`` must be the park polygon in a CRS-aware GeoDataFrame, or
    a geometry already expressed in EPSG:4326 (the CRS returned by Earth
    Engine GeoJSON). The default area range is a broad plausibility check, not
    a legal boundary determination.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Official ESZ file does not exist: {path}")
    minimum_area, maximum_area = area_range_km2
    if minimum_area <= 0 or maximum_area <= minimum_area:
        raise ValueError("ESZ area range must be positive and increasing, in square kilometres.")
    try:
        esz = gpd.read_file(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read official ESZ GeoJSON: {exc}") from exc
    if esz.crs is None:
        raise ValueError("Official ESZ GeoJSON must declare its coordinate reference system.")
    if esz.empty or esz.geometry.isna().any() or esz.geometry.is_empty.any():
        raise ValueError("Official ESZ GeoJSON must contain non-empty polygon features.")
    if not esz.geometry.is_valid.all():
        raise ValueError("Official ESZ GeoJSON contains invalid geometry; repair it before use.")
    if not esz.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).all():
        raise ValueError("Official ESZ GeoJSON may contain only Polygon or MultiPolygon features.")

    esz_utm = esz.to_crs(VALIDATION_CRS)
    esz_geometry = esz_utm.geometry.union_all()
    if esz_geometry.is_empty or not esz_geometry.is_valid:
        raise ValueError("Dissolved official ESZ geometry is empty or invalid.")
    area_km2 = float(esz_geometry.area / 1_000_000.0)
    if not minimum_area <= area_km2 <= maximum_area:
        raise ValueError(
            f"Official ESZ area is {area_km2:.2f} km², outside the configured plausible range "
            f"{minimum_area:.2f}–{maximum_area:.2f} km²."
        )

    if isinstance(park_boundary, gpd.GeoDataFrame):
        if park_boundary.crs is None or park_boundary.empty:
            raise ValueError("Park boundary must be non-empty and include a CRS for overlap validation.")
        if not park_boundary.geometry.is_valid.all():
            raise ValueError("Park boundary contains invalid geometry; overlap cannot be checked safely.")
        park_utm = park_boundary.to_crs(VALIDATION_CRS).geometry.union_all()
    elif isinstance(park_boundary, BaseGeometry):
        park_utm = gpd.GeoSeries([park_boundary], crs="EPSG:4326").to_crs(VALIDATION_CRS).iloc[0]
    else:
        raise TypeError("park_boundary must be a CRS-aware GeoDataFrame or an EPSG:4326 geometry.")
    if park_utm.is_empty or esz_geometry.intersection(park_utm).area <= 0:
        raise ValueError("Official ESZ geometry does not overlap the Bannerghatta park boundary.")
    return gpd.GeoDataFrame({"name": ["official_esz_boundary"]}, geometry=[esz_geometry], crs=VALIDATION_CRS)
