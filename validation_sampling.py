"""Stratified reviewer sample creation for independent change-map assessment."""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import geometry_mask, rasterize
from scipy.ndimage import distance_transform_edt
from shapely.geometry import Point

from atomic_io import atomic_path

REVIEW_FIELDS = ["reviewer", "label", "change_type", "confidence", "notes", "imagery_source", "imagery_date"]
STRATA = (
    "flagged_vegetation_loss",
    "flagged_built_up",
    "unflagged_near_flagged_or_roads",
    "unflagged_elsewhere",
    "low_coverage",
)


def _area_pixel_m2(crs, transform) -> float:
    """Calculate pixel area in square meters for a projected raster CRS."""
    if crs is None or not crs.is_projected:
        raise ValueError("Validation sampling requires a projected raster CRS so stratum areas are meaningful.")
    determinant = abs(transform.a * transform.e - transform.b * transform.d)
    units_to_meters = float(crs.linear_units_factor[1])
    pixel_area = determinant * units_to_meters**2
    if not math.isfinite(pixel_area) or pixel_area <= 0:
        raise ValueError("The raster transform has a non-positive pixel area.")
    return pixel_area


def _analysis_mask(shape, transform, crs, boundaries_path: Path | None) -> np.ndarray:
    if boundaries_path is None or not Path(boundaries_path).exists():
        return np.ones(shape, dtype=bool)
    boundaries = gpd.read_file(boundaries_path)
    if boundaries.crs is None:
        raise ValueError("The boundary file has no CRS; validation strata cannot be clipped safely.")
    if "name" in boundaries:
        analytical = boundaries.loc[boundaries["name"].astype(str).str.contains("analytical_buffer|official_esz_boundary", case=False, na=False)]
        if not analytical.empty:
            boundaries = analytical
    geometries = [g for g in boundaries.to_crs(crs).geometry if g is not None and not g.is_empty]
    if not geometries:
        raise ValueError("The boundary file contains no usable analysis geometry.")
    return geometry_mask(geometries, out_shape=shape, transform=transform, invert=True)


def _low_coverage_mask(quality_path: Path | None, valid: np.ndarray, transform, crs) -> np.ndarray:
    """Return pixels unknown due to low observations or missing reflectance."""
    low = ~valid.copy()
    if quality_path is None or not Path(quality_path).exists():
        return low
    with rasterio.open(quality_path) as quality:
        if quality.count < 6 or (quality.height, quality.width) != valid.shape:
            raise ValueError("The quality raster must be aligned and contain six date-quality bands.")
        if quality.crs is None:
            raise ValueError("The quality raster has no CRS.")
        if quality.crs != crs or quality.transform != transform:
            raise ValueError("The quality raster is not aligned to the screening raster.")
        descriptions = list(quality.descriptions)
        first_index = descriptions.index("low_coverage_first") + 1 if "low_coverage_first" in descriptions else 2
        second_index = descriptions.index("low_coverage_second") + 1 if "low_coverage_second" in descriptions else 5
        first, second = quality.read(first_index), quality.read(second_index)
        low |= (first > 0.5) | (second > 0.5)
        if quality.nodata is not None:
            low |= (first == quality.nodata) | (second == quality.nodata)
    return low


def _road_proximity(roads_path: Path | None, shape, transform, crs, sampling: tuple[float, float], limit_m: float) -> np.ndarray:
    if roads_path is None or not Path(roads_path).exists():
        return np.zeros(shape, dtype=bool)
    roads = gpd.read_file(roads_path)
    if roads.empty:
        return np.zeros(shape, dtype=bool)
    if roads.crs is None:
        raise ValueError("The road layer has no CRS; proximity strata cannot be built safely.")
    geometries = [g for g in roads.to_crs(crs).geometry if g is not None and not g.is_empty]
    if not geometries:
        return np.zeros(shape, dtype=bool)
    burned = rasterize(((geometry, 1) for geometry in geometries), out_shape=shape, transform=transform, fill=0, dtype="uint8")
    distance = distance_transform_edt(burned == 0, sampling=sampling)
    return distance <= limit_m


def create_validation_sample(
    screening,
    output_directory: Path,
    sample_size: int = 300,
    seed: int = 42,
    *,
    sample_size_per_stratum: int | Mapping[str, int] | None = None,
    roads_path: Path | None = None,
    quality_path: Path | None = None,
    boundaries_path: Path | None = None,
    near_distance_m: float = 500.0,
) -> tuple[Path, Path]:
    """Create stratified GeoJSON/CSV samples and a population-size sidecar.

    Low-coverage pixels are retained as their own exclusive stratum. The
    caller may provide one sample count for every stratum or a per-stratum map.
    ``sample_size`` remains as a backwards-compatible total-size target when
    ``sample_size_per_stratum`` is omitted.
    """
    if sample_size < 1:
        raise ValueError("sample_size must be at least one.")
    if near_distance_m < 0:
        raise ValueError("near_distance_m must be non-negative.")
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    height, width = screening.valid_mask.shape
    shape = (height, width)
    transform, crs = screening.transform, screening.crs
    pixel_area_m2 = _area_pixel_m2(crs, transform)
    inside = _analysis_mask(shape, transform, crs, boundaries_path)
    low = _low_coverage_mask(quality_path, screening.valid_mask, transform, crs) | ~screening.valid_mask
    low &= inside
    vegetation = np.asarray(screening.vegetation_loss_mask, dtype=bool) & screening.valid_mask & inside & ~low
    built = np.asarray(screening.new_built_up_mask, dtype=bool) & screening.valid_mask & inside & ~low & ~vegetation
    flagged = vegetation | built
    unflagged = inside & screening.valid_mask & ~low & ~flagged

    row_spacing = abs(transform.e) or math.sqrt(pixel_area_m2)
    col_spacing = abs(transform.a) or math.sqrt(pixel_area_m2)
    sampling = (row_spacing, col_spacing)
    if flagged.any():
        flagged_near = distance_transform_edt(~flagged, sampling=sampling) <= near_distance_m
    else:
        flagged_near = np.zeros(shape, dtype=bool)
    road_near = _road_proximity(roads_path, shape, transform, crs, sampling, near_distance_m)
    near = unflagged & (flagged_near | road_near)
    elsewhere = unflagged & ~near
    populations = {
        "flagged_vegetation_loss": vegetation,
        "flagged_built_up": built,
        "unflagged_near_flagged_or_roads": near,
        "unflagged_elsewhere": elsewhere,
        "low_coverage": low,
    }
    total_pixels = int(inside.sum())
    partition = np.zeros(shape, dtype="uint8")
    for mask in populations.values():
        partition += mask.astype("uint8")
    if np.any(partition[inside] != 1):
        raise RuntimeError("Validation strata do not partition the study area exactly once.")
    if int(partition.sum()) != total_pixels:
        raise RuntimeError("Validation strata extend outside the analysis area.")

    active_count = max(1, sum(int(mask.sum()) > 0 for mask in populations.values()))
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    stratum_design: dict[str, dict] = {}
    for stratum in STRATA:
        mask = populations[stratum]
        rows, cols = np.where(mask)
        population = int(rows.size)
        area_ha = population * pixel_area_m2 / 10_000.0
        if isinstance(sample_size_per_stratum, Mapping):
            target = int(sample_size_per_stratum.get(stratum, 0))
        elif sample_size_per_stratum is not None:
            target = int(sample_size_per_stratum)
        else:
            target = math.ceil(sample_size / active_count)
        if target < 0:
            raise ValueError(f"Sample size for {stratum} must be non-negative.")
        if population and target == 0:
            raise ValueError(f"Stratum {stratum} has {population} pixels but its requested sample size is zero.")
        chosen = rng.choice(population, min(target, population), replace=False) if population else np.empty(0, dtype=int)
        stratum_design[stratum] = {
            "population_pixels": population,
            "population_area_ha": area_ha,
            "sampled_points": len(chosen),
            "map_class": "unclassified" if stratum == "low_coverage" else ("change" if stratum in {"flagged_vegetation_loss", "flagged_built_up"} else "no_change"),
        }
        for sample_index, selected in enumerate(chosen, start=1):
            row, col = int(rows[selected]), int(cols[selected])
            predicted_label = stratum_design[stratum]["map_class"]
            change_type = "vegetation_loss" if stratum == "flagged_vegetation_loss" else "built_up" if stratum == "flagged_built_up" else "none"
            x, y = transform @ (col + 0.5, row + 0.5)
            records.append({
                "sample_id": f"{stratum}-{sample_index:06d}",
                "stratum": stratum,
                "stratum_population": population,
                "stratum_area_ha": area_ha,
                "predicted_label": predicted_label,
                "predicted_change": 1 if predicted_label == "change" else 0 if predicted_label == "no_change" else -1,
                "predicted_change_type": change_type,
                "reviewer": "",
                "label": "",
                "change_type": "",
                "confidence": "",
                "notes": "",
                "imagery_source": "",
                "imagery_date": "",
                "longitude": None,
                "latitude": None,
                "geometry": Point(x, y),
            })
    frame = gpd.GeoDataFrame(records, geometry="geometry", crs=crs).to_crs("EPSG:4326")
    if not frame.empty:
        frame["longitude"] = frame.geometry.x
        frame["latitude"] = frame.geometry.y
    geojson_path = output_directory / "validation_sample.geojson"
    csv_path = output_directory / "validation_sample.csv"
    design_path = output_directory / "validation_sample_design.json"
    with atomic_path(geojson_path) as temporary:
        frame.to_file(temporary, driver="GeoJSON")
    with atomic_path(csv_path) as temporary:
        frame.drop(columns="geometry").to_csv(temporary, index=False)
    area_ha = total_pixels * pixel_area_m2 / 10_000.0
    if not math.isclose(sum(value["population_area_ha"] for value in stratum_design.values()), area_ha, rel_tol=1e-9, abs_tol=1e-9):
        raise RuntimeError("Validation stratum area weights do not sum to the mapped study area.")
    design = {
        "format_version": 1,
        "sampling_design": "Stratified simple random sampling without replacement within each map stratum.",
        "seed": int(seed),
        "sample_size_per_stratum": sample_size_per_stratum if isinstance(sample_size_per_stratum, int) else dict(sample_size_per_stratum or {}),
        "near_distance_m": float(near_distance_m),
        "low_coverage_policy": "Low-coverage pixels are retained as an exclusive stratum and mapped as unclassified; they are not silently counted as no change.",
        "total_map_pixels": total_pixels,
        "pixel_area_m2": pixel_area_m2,
        "total_map_area_ha": area_ha,
        "strata": stratum_design,
    }
    with atomic_path(design_path) as temporary:
        temporary.write_text(json.dumps(design, indent=2), encoding="utf-8")
    return geojson_path, csv_path
