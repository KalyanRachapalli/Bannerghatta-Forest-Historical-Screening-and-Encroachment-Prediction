"""Local historical vegetation-loss and land-cover-change screening."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape

from atomic_io import atomic_path
from config import (
    DEFAULT_DNDBI_THRESHOLD,
    DEFAULT_DNDVI_THRESHOLD,
    RASTER_NODATA,
    TARGET_CRS,
)
from performance import measure, record_detail, timed

LOGGER = logging.getLogger(__name__)


@dataclass
class ScreeningResult:
    """Local arrays and vector results produced by historical screening."""

    ndvi_past: np.ndarray
    ndvi_present: np.ndarray
    ndbi_past: np.ndarray
    ndbi_present: np.ndarray
    dndvi: np.ndarray
    dndbi: np.ndarray
    vegetation_loss_mask: np.ndarray
    new_built_up_mask: np.ndarray
    valid_mask: np.ndarray
    transform: rasterio.Affine
    crs: rasterio.crs.CRS
    vegetation_loss: gpd.GeoDataFrame
    new_built_up: gpd.GeoDataFrame
    effective_dndvi_threshold: float = DEFAULT_DNDVI_THRESHOLD
    effective_dndbi_threshold: float = DEFAULT_DNDBI_THRESHOLD
    threshold_mode: str = "fixed"


def save_screening_artifacts(result: ScreeningResult, directory: Path) -> Path:
    """Persist screening arrays needed by artifact-only dashboard rendering."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / "screening_arrays.npz"
    arrays = {
        "ndvi_past": result.ndvi_past,
        "ndvi_present": result.ndvi_present,
        "ndbi_past": result.ndbi_past,
        "ndbi_present": result.ndbi_present,
        "dndvi": result.dndvi,
        "dndbi": result.dndbi,
        "vegetation_loss_mask": result.vegetation_loss_mask,
        "new_built_up_mask": result.new_built_up_mask,
        "valid_mask": result.valid_mask,
        "effective_dndvi_threshold": np.asarray(result.effective_dndvi_threshold),
        "effective_dndbi_threshold": np.asarray(result.effective_dndbi_threshold),
        "threshold_mode": np.asarray(result.threshold_mode),
    }
    with atomic_path(output_path) as temporary, temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    return output_path


def load_screening_artifacts(stack_path: Path, directory: Path) -> ScreeningResult:
    """Rehydrate screening values from files produced by the core pipeline."""
    directory = Path(directory)
    arrays_path = directory / "screening_arrays.npz"
    loss_path, built_path = directory / "vegetation_loss.geojson", directory / "new_built_up.geojson"
    missing = [path.name for path in (arrays_path, loss_path, built_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing core screening artifacts: " + ", ".join(missing))
    with rasterio.open(Path(stack_path)) as dataset:
        if dataset.crs is None:
            raise ValueError("aoi_stack.tif has no CRS; cached screening cannot be loaded safely.")
        transform, crs, shape_ = dataset.transform, dataset.crs, (dataset.height, dataset.width)
    with np.load(arrays_path, allow_pickle=False) as saved:
        expected = ("ndvi_past", "ndvi_present", "ndbi_past", "ndbi_present", "dndvi", "dndbi",
                    "vegetation_loss_mask", "new_built_up_mask", "valid_mask")
        if any(name not in saved for name in expected):
            raise ValueError(f"Cached screening arrays are missing one of: {', '.join(expected)}.")
        values = {name: saved[name] for name in expected}
        if any(value.shape != shape_ for value in values.values()):
            raise ValueError("Cached screening arrays do not match the input raster grid.")
        dndvi_threshold = float(saved["effective_dndvi_threshold"])
        dndbi_threshold = float(saved["effective_dndbi_threshold"])
        threshold_mode = str(saved["threshold_mode"])
    loss = gpd.read_file(loss_path)
    built = gpd.read_file(built_path)
    if loss.crs is None or built.crs is None:
        raise ValueError("Cached screening GeoJSON artifacts must include a CRS.")
    return ScreeningResult(
        ndvi_past=values["ndvi_past"], ndvi_present=values["ndvi_present"],
        ndbi_past=values["ndbi_past"], ndbi_present=values["ndbi_present"],
        dndvi=values["dndvi"], dndbi=values["dndbi"],
        vegetation_loss_mask=values["vegetation_loss_mask"].astype(bool),
        new_built_up_mask=values["new_built_up_mask"].astype(bool),
        valid_mask=values["valid_mask"].astype(bool), transform=transform, crs=crs,
        vegetation_loss=loss.to_crs(crs), new_built_up=built.to_crs(crs),
        effective_dndvi_threshold=dndvi_threshold, effective_dndbi_threshold=dndbi_threshold,
        threshold_mode=threshold_mode,
    )


@dataclass
class PersistenceResult:
    """Retrospective persistence masks and diagnostics from annual composites."""

    loss_mask: np.ndarray
    built_mask: np.ndarray
    summary: dict[str, object]


def mad_threshold_sweep(dndvi: np.ndarray, dndbi: np.ndarray, valid: np.ndarray,
                        multipliers: tuple[float, ...] = (2.0, 2.5, 3.0)) -> dict[str, object]:
    """Return robust median/MAD cutoffs and counts without replacing configured defaults.

    Thresholds are exploratory sensitivity diagnostics over valid pixels. MAD is
    scaled by 1.4826 to estimate a normal-distribution standard deviation.
    """
    stable = valid & np.isfinite(dndvi) & np.isfinite(dndbi) & (np.abs(dndvi) <= 0.05)
    if int(stable.sum()) < 100:
        stable = valid & np.isfinite(dndvi) & np.isfinite(dndbi)
        stable_source = "all_valid_fallback_small_stable_sample"
    else:
        stable_source = "stable_pixels_abs_dndvi_le_0.05"
    vegetation = np.asarray(dndvi)[stable]
    built = np.asarray(dndbi)[stable]
    if vegetation.size == 0 or built.size == 0:
        return {"status": "unavailable", "reason": "No finite valid index differences."}
    median_v, median_b = float(np.median(vegetation)), float(np.median(built))
    mad_v = float(np.median(np.abs(vegetation - median_v)))
    mad_b = float(np.median(np.abs(built - median_b)))
    scale_v, scale_b = 1.4826 * mad_v, 1.4826 * mad_b
    sweep = []
    for multiplier in multipliers:
        loss_cutoff = median_v - multiplier * scale_v
        built_cutoff = median_b + multiplier * scale_b
        loss = valid & (dndvi <= loss_cutoff)
        new_built = valid & (dndbi >= built_cutoff) & (dndvi <= -0.10)
        sweep.append({"mad_multiplier": multiplier, "dndvi_loss_cutoff": loss_cutoff,
                      "dndbi_built_cutoff": built_cutoff,
                      "vegetation_loss_pixels": int(loss.sum()), "new_built_pixels": int(new_built.sum())})
    return {"status": "exploratory", "method": "median +/- multiplier * 1.4826 * MAD",
            "valid_pixels": int(valid.sum()), "stable_reference_pixels": int(stable.sum()),
            "stable_reference_selection": stable_source, "dndvi_median": median_v, "dndvi_mad": mad_v,
            "dndbi_median": median_b, "dndbi_mad": mad_b, "sensitivity_sweep": sweep,
            "configured_thresholds_unchanged": True}


def annual_persistence_filter(annual_directory: Path, baseline_year: int, comparison_year: int,
                              dndvi_threshold: float = DEFAULT_DNDVI_THRESHOLD,
                              dndbi_threshold: float = DEFAULT_DNDBI_THRESHOLD,
                              minimum_observations: int = 2,
                              min_patch_pixels: int = 1,
                              candidate_loss_mask: np.ndarray | None = None,
                              candidate_built_mask: np.ndarray | None = None) -> PersistenceResult:
    """Keep endpoint changes repeated in enough annual composites.

    This is retrospective persistence: the last available year must show the
    signal and at least ``minimum_observations`` years from baseline+1 through
    the endpoint must show it. It is not confirmation by post-event imagery.
    """
    annual_directory = Path(annual_directory)
    years = list(range(baseline_year + 1, comparison_year + 1))
    if not years or minimum_observations < 1 or minimum_observations > len(years):
        raise ValueError("Persistence requires at least one comparison year and a feasible observation count.")
    paths = [annual_directory / f"annual_{year}.tif" for year in [baseline_year, *years]]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        return PersistenceResult(np.zeros((0, 0), bool), np.zeros((0, 0), bool),
                                 {"status": "unavailable", "missing_annual_rasters": missing})
    with rasterio.open(paths[0]) as src:
        base = src.read()
        transform, crs, nodata = src.transform, src.crs, float(src.nodata if src.nodata is not None else RASTER_NODATA)
        shape_ = (src.height, src.width)
    base_valid = np.all(np.isfinite(base[:3]) & (base[:3] != nodata), axis=0)
    ndvi0 = normalized_difference(base[1], base[0], base_valid)
    ndbi0 = normalized_difference(base[2], base[1], base_valid)
    loss_votes = np.zeros(shape_, dtype="uint8")
    built_votes = np.zeros(shape_, dtype="uint8")
    endpoint_loss = np.zeros(shape_, bool)
    endpoint_built = np.zeros(shape_, bool)
    valid_all = base_valid.copy()
    for year in years:
        with rasterio.open(annual_directory / f"annual_{year}.tif") as src:
            annual = src.read()
            if (src.height, src.width) != shape_ or src.transform != transform or src.crs != crs:
                raise ValueError(f"Annual composite {year} is not aligned to the baseline grid.")
            annual_nodata = float(src.nodata if src.nodata is not None else nodata)
        year_valid = np.all(np.isfinite(annual[:3]) & (annual[:3] != annual_nodata), axis=0)
        valid_all &= year_valid
        ndvi = normalized_difference(annual[1], annual[0], year_valid)
        ndbi = normalized_difference(annual[2], annual[1], year_valid)
        dndvi, dndbi = ndvi - ndvi0, ndbi - ndbi0
        loss_vote = year_valid & (ndvi0 >= 0.4) & (dndvi <= dndvi_threshold)
        built_vote = year_valid & (dndbi >= dndbi_threshold) & (dndvi <= -0.10)
        loss_votes += loss_vote.astype("uint8")
        built_votes += built_vote.astype("uint8")
        if year == comparison_year:
            endpoint_loss, endpoint_built = loss_vote, built_vote
    original_loss = valid_all & (candidate_loss_mask if candidate_loss_mask is not None else endpoint_loss)
    original_built = valid_all & (candidate_built_mask if candidate_built_mask is not None else endpoint_built)
    endpoint_matches_loss = original_loss & endpoint_loss
    endpoint_matches_built = original_built & endpoint_built
    persistent_loss = endpoint_matches_loss & (loss_votes >= minimum_observations)
    persistent_built = endpoint_matches_built & (built_votes >= minimum_observations)
    if min_patch_pixels > 1:
        persistent_loss = clean_binary_mask(persistent_loss, min_patch_pixels)
        persistent_built = clean_binary_mask(persistent_built, min_patch_pixels)
    summary = {
        "status": "available", "method": "retrospective_annual_persistence",
        "baseline_year": baseline_year, "comparison_year": comparison_year,
        "annual_vote_years": years, "minimum_positive_years": minimum_observations,
        "strict_post_event_confirmation": False,
        "warning": "The annual series ends at the comparison year; repeated pre/end-period signals are retrospective persistence, not post-event confirmation.",
        "valid_pixels": int(valid_all.sum()),
        "vegetation_loss": {"original_pixels": int(original_loss.sum()),
                             "annual_endpoint_matches": int(endpoint_matches_loss.sum()),
                             "persistent_pixels": int(persistent_loss.sum()),
                             "disappeared_pixels": int(original_loss.sum() - persistent_loss.sum())},
        "new_built_up": {"original_pixels": int(original_built.sum()),
                          "annual_endpoint_matches": int(endpoint_matches_built.sum()),
                          "persistent_pixels": int(persistent_built.sum()),
                          "disappeared_pixels": int(original_built.sum() - persistent_built.sum())},
    }
    return PersistenceResult(persistent_loss, persistent_built, summary)


def export_persistence_diagnostics(result: ScreeningResult, annual_directory: Path,
                                   output_directory: Path, baseline_year: int,
                                   comparison_year: int, minimum_observations: int = 2,
                                   min_patch_pixels: int = 1,
                                   dndvi_threshold: float = DEFAULT_DNDVI_THRESHOLD,
                                   dndbi_threshold: float = DEFAULT_DNDBI_THRESHOLD,
                                   rainfall_path: Path | None = None) -> dict[str, Path]:
    """Write persistence GeoJSON and MAD sensitivity sidecars beside outputs."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    persistence = annual_persistence_filter(
        annual_directory, baseline_year, comparison_year,
        dndvi_threshold=dndvi_threshold, dndbi_threshold=dndbi_threshold,
        minimum_observations=minimum_observations, min_patch_pixels=min_patch_pixels,
        candidate_loss_mask=result.vegetation_loss_mask,
        candidate_built_mask=result.new_built_up_mask,
    )
    if persistence.summary.get("status") == "available":
        for key, mask in (("vegetation_loss", persistence.loss_mask), ("new_built_up", persistence.built_mask)):
            pixel_area_ha = abs(result.transform.a * result.transform.e) / 10_000.0
            persistence.summary[key]["persistent_area_ha"] = float(mask.sum() * pixel_area_ha)
            persistence.summary[key]["original_area_ha"] = float(persistence.summary[key]["original_pixels"] * pixel_area_ha)
            persistence.summary[key]["disappeared_area_ha"] = float(persistence.summary[key]["disappeared_pixels"] * pixel_area_ha)
            vector = polygons_from_mask(mask, result.transform, result.crs)
            vector["persistence_rule"] = f"endpoint plus >= {minimum_observations} annual detections"
            output = output_directory / f"{key}_persistent.geojson"
            with atomic_path(output) as temporary:
                vector.to_crs("EPSG:4326").to_file(temporary, driver="GeoJSON")
            # Enrich the original candidate polygons with persistence fraction
            # and conservative, explicitly low-confidence cause candidates.
            original_name = "vegetation_loss.geojson" if key == "vegetation_loss" else "new_built_up.geojson"
            original_path = output_directory / original_name
            if original_path.is_file():
                import geopandas as gpd
                from rasterio.features import geometry_mask
                candidates = gpd.read_file(original_path).to_crs(result.crs)
                rain_change = None
                if rainfall_path is not None and Path(rainfall_path).is_file():
                    try:
                        rain_change = float(json.loads(Path(rainfall_path).read_text(encoding="utf-8"))["percent_difference"])
                    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                        rain_change = None
                shares = []
                for geometry in candidates.geometry:
                    inside = geometry_mask([geometry], out_shape=result.valid_mask.shape,
                                           transform=result.transform, invert=True)
                    base_count = int((inside & (result.vegetation_loss_mask if key == "vegetation_loss" else result.new_built_up_mask)).sum())
                    persistent_count = int((inside & mask).sum())
                    shares.append(persistent_count / base_count if base_count else 0.0)
                candidates["persistent_fraction"] = shares
                candidates["persistence_confirmed"] = [value >= 0.5 for value in shares]
                candidates["rainfall_difference_percent"] = rain_change
                if key == "vegetation_loss":
                    candidates["probable_cause"] = [
                        "Drought/seasonal stress is plausible; disturbance cause unresolved" if rain_change is not None and rain_change <= -20 and share < 0.5
                        else "Persistent vegetation disturbance candidate; fire/clearing cause unresolved" if share >= 0.5
                        else "Undetermined vegetation disturbance candidate"
                        for share in shares
                    ]
                    candidates["cause_evidence"] = "Persistence fraction and rainfall context only; no FIRMS fire join, dNBR/B12, or independent imagery causality check."
                else:
                    candidates["probable_cause"] = "Construction or quarry spectral candidate; cause unresolved"
                    candidates["cause_evidence"] = "NDVI/NDBI and persistence only; no B12 quarry index or independent imagery/field confirmation."
                candidates["cause_confidence"] = "low"
                with atomic_path(original_path) as temporary:
                    candidates.to_crs("EPSG:4326").to_file(temporary, driver="GeoJSON")
    persistence_path = output_directory / "persistence_summary.json"
    with atomic_path(persistence_path) as temporary:
        temporary.write_text(json.dumps(persistence.summary, indent=2, allow_nan=False), encoding="utf-8")
    mad_path = output_directory / "threshold_sensitivity.json"
    with atomic_path(mad_path) as temporary:
        temporary.write_text(json.dumps(mad_threshold_sweep(result.dndvi, result.dndbi, result.valid_mask), indent=2, allow_nan=False), encoding="utf-8")
    return {"persistence_summary": persistence_path, "threshold_sensitivity": mad_path}


@timed('Hansen comparison')
def compare_hansen_reference(screening: ScreeningResult, hansen_path: Path,
                             output_path: Path | None = None) -> dict[str, object]:
    """Compare flagged vegetation-loss pixels with the 2023–24 Hansen layer.

    This is a dataset-to-dataset agreement check only. Hansen is not treated as
    independent ground truth and its tree-cover-loss definition differs from
    spectral change screening.
    """
    from rasterio.warp import Resampling, reproject
    hansen_path = Path(hansen_path)
    if not hansen_path.is_file():
        return {"status": "unavailable", "reason": "Hansen 2023–2024 sidecar is not present.",
                "interpretation": "No independent validation labels were supplied."}
    with rasterio.open(hansen_path) as source:
        source_values = source.read(1).astype("float32")
        source_nodata = source.nodata if source.nodata is not None else RASTER_NODATA
        aligned = np.full(screening.valid_mask.shape, RASTER_NODATA, dtype="float32")
        reproject(source_values, aligned, src_transform=source.transform, src_crs=source.crs,
                  src_nodata=source_nodata, dst_transform=screening.transform, dst_crs=screening.crs,
                  dst_nodata=RASTER_NODATA, resampling=Resampling.nearest)
    valid = screening.valid_mask & np.isfinite(aligned) & (aligned != RASTER_NODATA)
    coverage = float(valid.sum() / max(int(screening.valid_mask.sum()), 1))
    if coverage < 0.50:
        summary = {
            "status": "insufficient_reference_coverage",
            "reference": "UMD/Hansen global forest change 2025 v1.13 loss-year codes 23–24",
            "reference_period": [2023, 2024],
            "valid_comparison_pixels": int(valid.sum()),
            "screening_valid_pixels": int(screening.valid_mask.sum()),
            "reference_coverage_fraction": coverage,
            "minimum_coverage_fraction": 0.50,
            "interpretation": "Comparison omitted because the Hansen sidecar covers too little of the valid study raster; no precision/recall is reported. Hansen is not field truth.",
        }
        if output_path is not None:
            with atomic_path(Path(output_path)) as temporary:
                temporary.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
        return summary
    observed = aligned > 0
    flagged = screening.vegetation_loss_mask & valid
    tp = int((flagged & observed).sum())
    fp = int((flagged & ~observed & valid).sum())
    fn = int((~flagged & observed & valid).sum())
    tn = int((~flagged & ~observed & valid).sum())
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    summary: dict[str, object] = {
        "status": "available", "reference": "UMD/Hansen global forest change 2025 v1.13 loss-year codes 23–24",
        "reference_period": [2023, 2024], "valid_comparison_pixels": int(valid.sum()),
        "screening_valid_pixels": int(screening.valid_mask.sum()), "reference_coverage_fraction": coverage,
        "confusion_matrix_screening_vs_hansen": [[tn, fp], [fn, tp]],
        "agreement": (tp + tn) / int(valid.sum()) if valid.any() else None,
        "precision_vs_hansen": precision, "recall_vs_hansen": recall,
        "interpretation": "Dataset agreement only; Hansen is not field truth and does not validate all spectral change types.",
    }
    if output_path is not None:
        with atomic_path(Path(output_path)) as temporary:
            temporary.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def normalized_difference(high: np.ndarray, low: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Calculate ``(high-low)/(high+low)`` while preserving invalid values as NaN."""
    high = np.asarray(high, dtype="float32")
    low = np.asarray(low, dtype="float32")
    denominator = high + low
    valid = np.isfinite(high) & np.isfinite(low) & (np.abs(denominator) > 1e-8)
    if valid_mask is not None:
        valid &= valid_mask
    output = np.full(high.shape, np.nan, dtype="float32")
    np.divide(high - low, denominator, out=output, where=valid)
    return output


def calculate_indices(stack: np.ndarray, nodata: float = RASTER_NODATA) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return local NDVI/NDBI arrays, their differences, and the valid-pixel mask."""
    if stack.shape[0] < 6:
        raise ValueError("The input stack must have at least six reflectance bands.")
    required = stack[:6]
    valid = np.all(np.isfinite(required) & (required != nodata), axis=0)
    ndvi_past = normalized_difference(stack[1], stack[0], valid)
    ndbi_past = normalized_difference(stack[2], stack[1], valid)
    ndvi_present = normalized_difference(stack[4], stack[3], valid)
    ndbi_present = normalized_difference(stack[5], stack[4], valid)
    dndvi = np.where(valid, ndvi_present - ndvi_past, np.nan).astype("float32")
    dndbi = np.where(valid, ndbi_present - ndbi_past, np.nan).astype("float32")
    return ndvi_past, ndvi_present, ndbi_past, ndbi_present, dndvi, dndbi, valid


def dynamic_min_patch_pixels(transform: rasterio.Affine, target_area_square_meters: float = 2_500.0) -> int:
    """Convert the 0.25 ha screening minimum to pixels for a raster grid."""
    pixel_area = abs(transform.a * transform.e)
    if pixel_area <= 0:
        raise ValueError("Raster transform has a non-positive pixel area.")
    return max(1, int(np.ceil(target_area_square_meters / pixel_area)))


def clean_binary_mask(mask: np.ndarray, min_patch_pixels: int, kernel_size: int = 3) -> np.ndarray:
    """Open a binary mask and remove connected components below the area threshold."""
    if min_patch_pixels < 1:
        raise ValueError("min_patch_pixels must be at least one.")
    source = np.asarray(mask, dtype="uint8")
    kernel = np.ones((kernel_size, kernel_size), dtype="uint8")
    opened = cv2.morphologyEx(source, cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    cleaned = np.zeros_like(source, dtype="uint8")
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_patch_pixels:
            cleaned[labels == label] = 1
    return cleaned.astype(bool)


def polygons_from_mask(mask: np.ndarray, transform: rasterio.Affine, crs: rasterio.crs.CRS) -> gpd.GeoDataFrame:
    """Vectorize a binary grid and calculate hectares strictly in EPSG:32643."""
    if crs is None:
        raise ValueError("The source raster has no CRS; vector areas cannot be calculated safely.")
    records = [{"geometry": shape(geometry)} for geometry, value in shapes(mask.astype("uint8"), mask=mask, transform=transform) if value == 1]
    if not records:
        return gpd.GeoDataFrame({"area_ha": []}, geometry=[], crs=TARGET_CRS)
    frame = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
    projected = frame.to_crs(TARGET_CRS)
    projected["area_ha"] = projected.geometry.area / 10_000.0
    return projected


def run_screening(
    stack_path: Path,
    dndvi_threshold: float = DEFAULT_DNDVI_THRESHOLD,
    dndbi_threshold: float = DEFAULT_DNDBI_THRESHOLD,
    min_patch_pixels: int | None = None,
    robust_mad: bool = False,
    mad_multiplier: float = 2.5,
) -> ScreeningResult:
    """Screen an aligned artifact stack for vegetation loss and new built-up land."""
    with measure("load screening raster"), rasterio.open(Path(stack_path)) as dataset:
        if dataset.crs is None:
            raise ValueError("aoi_stack.tif has no CRS.")
        stack = dataset.read().astype("float32")
        transform, crs, nodata = dataset.transform, dataset.crs, float(dataset.nodata if dataset.nodata is not None else RASTER_NODATA)
    record_detail(kind="screening_raster", shape=list(stack.shape))
    ndvi_past, ndvi_present, ndbi_past, ndbi_present, dndvi, dndbi, valid = calculate_indices(stack, nodata)
    effective_dndvi, effective_dndbi = dndvi_threshold, dndbi_threshold
    if robust_mad:
        mad = mad_threshold_sweep(dndvi, dndbi, valid, (mad_multiplier,))
        if mad.get("status") == "exploratory":
            thresholds = mad["sensitivity_sweep"][0]
            effective_dndvi = float(thresholds["dndvi_loss_cutoff"])
            effective_dndbi = float(thresholds["dndbi_built_cutoff"])
        else:
            LOGGER.warning("MAD thresholds unavailable; retaining fixed cutoffs.")
    raw_loss = valid & (ndvi_past >= 0.4) & (dndvi <= effective_dndvi)
    raw_built = valid & (dndbi >= effective_dndbi) & (dndvi <= -0.10)
    threshold = min_patch_pixels if min_patch_pixels is not None else dynamic_min_patch_pixels(transform)
    loss = clean_binary_mask(raw_loss, threshold)
    built = clean_binary_mask(raw_built, threshold)
    result = ScreeningResult(
        ndvi_past=ndvi_past, ndvi_present=ndvi_present, ndbi_past=ndbi_past, ndbi_present=ndbi_present,
        dndvi=dndvi, dndbi=dndbi, vegetation_loss_mask=loss, new_built_up_mask=built, valid_mask=valid,
        transform=transform, crs=crs, vegetation_loss=polygons_from_mask(loss, transform, crs),
        new_built_up=polygons_from_mask(built, transform, crs),
        effective_dndvi_threshold=effective_dndvi, effective_dndbi_threshold=effective_dndbi,
        threshold_mode="robust_mad" if robust_mad else "fixed",
    )
    LOGGER.info("Screening found %d vegetation-loss and %d new-built-up pixels.", int(loss.sum()), int(built.sum()))
    return result


@timed('exports')
def export_screening_vectors(result: ScreeningResult, directory: Path) -> tuple[Path, Path]:
    """Export screening polygons in WGS84 for dashboard and GIS use."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    loss_path, built_path = directory / "vegetation_loss.geojson", directory / "new_built_up.geojson"
    loss = result.vegetation_loss.copy()
    loss["probable_cause"] = "Undetermined vegetation disturbance"
    loss["cause_confidence"] = "low"
    loss["cause_evidence"] = "NDVI threshold only; no per-patch fire or causal reference evidence."
    built = result.new_built_up.copy()
    built["probable_cause"] = "Built-up or quarry spectral candidate"
    built["cause_confidence"] = "low"
    built["cause_evidence"] = "NDBI and NDVI thresholds only; requires imagery or field confirmation."
    with atomic_path(loss_path) as temporary:
        loss.to_crs("EPSG:4326").to_file(temporary, driver="GeoJSON")
    with atomic_path(built_path) as temporary:
        built.to_crs("EPSG:4326").to_file(temporary, driver="GeoJSON")
    return loss_path, built_path
