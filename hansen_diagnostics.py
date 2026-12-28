"""Controlled Hansen precision/recall diagnostics from saved local rasters."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy.ndimage import binary_dilation

from atomic_io import atomic_path


def _burn(path: Path, shape: tuple[int, int], transform: Any, crs: Any) -> np.ndarray:
    frame = gpd.read_file(path).to_crs(crs)
    return rasterize(((geometry, 1) for geometry in frame.geometry if geometry is not None and not geometry.is_empty),
                     out_shape=shape, transform=transform, fill=0, dtype="uint8").astype(bool)


def _metrics(predicted: np.ndarray, reference: np.ndarray, valid: np.ndarray,
             *, tolerance_pixels: int = 0) -> dict[str, Any]:
    predicted, reference = predicted & valid, reference & valid
    if tolerance_pixels:
        predicted_near_reference = binary_dilation(reference, iterations=tolerance_pixels) & valid
        reference_near_prediction = binary_dilation(predicted, iterations=tolerance_pixels) & valid
        tp_precision = int((predicted & predicted_near_reference).sum())
        tp_recall = int((reference & reference_near_prediction).sum())
    else:
        tp_precision = tp_recall = int((predicted & reference).sum())
    predicted_count, reference_count = int(predicted.sum()), int(reference.sum())
    return {
        "precision": tp_precision / predicted_count if predicted_count else None,
        "recall": tp_recall / reference_count if reference_count else None,
        "predicted_pixels": predicted_count, "hansen_loss_pixels": reference_count,
        "matched_prediction_pixels": tp_precision, "matched_hansen_pixels": tp_recall,
        "tolerance_pixels": tolerance_pixels,
    }


def calculate_hansen_diagnostics(input_directory: Path) -> dict[str, Any]:
    """Evaluate cached vegetation-loss vectors against Hansen under controlled rules."""
    root = Path(input_directory)
    bundle = root / "input" if (root / "input" / "aoi_stack.tif").is_file() else root
    screening_directory = root / "screening"
    with rasterio.open(bundle / "aoi_stack.tif") as stack:
        image = stack.read(1, out_dtype="float32") if stack.count >= 6 else None
        if image is None:
            raise ValueError("The saved aoi_stack.tif does not contain the required optical bands.")
        image = stack.read((1, 2, 3, 4, 5, 6), out_dtype="float32")
        transform, crs = stack.transform, stack.crs
        shape = (stack.height, stack.width)
        nodata = float(stack.nodata if stack.nodata is not None else -9999)
    valid = np.all(np.isfinite(image) & (image != nodata), axis=0)
    denominator = image[0] + image[1]
    baseline_ndvi = np.divide(image[1] - image[0], denominator,
                              out=np.full(shape, np.nan, dtype="float32"), where=np.abs(denominator) > 1e-6)
    baseline_forest = valid & (baseline_ndvi >= 0.4)
    predicted = _burn(screening_directory / "vegetation_loss.geojson", shape, transform, crs)
    persistent = _burn(screening_directory / "vegetation_loss_persistent.geojson", shape, transform, crs)
    with rasterio.open(bundle / "hansen_loss_2023_24.tif") as source:
        hansen = np.zeros(shape, dtype="uint8")
        source_values = source.read(1)
        reproject(source_values, hansen, src_transform=source.transform, src_crs=source.crs,
                  dst_transform=transform, dst_crs=crs, src_nodata=source.nodata,
                  dst_nodata=0, resampling=Resampling.nearest)
    reference = valid & (hansen > 0)
    scenarios = [
        {"scenario": "baseline_all_valid_exact", "domain": "all valid optical pixels",
         "screening_filter": "raw screening candidates", **_metrics(predicted, reference, valid)},
        {"scenario": "baseline_forest_domain_exact", "domain": "baseline NDVI >= 0.4",
         "screening_filter": "raw screening candidates", **_metrics(predicted, reference, baseline_forest)},
        {"scenario": "persistence_filter_exact", "domain": "all valid optical pixels",
         "screening_filter": "retrospective annual persistence subset", **_metrics(persistent, reference, valid)},
        {"scenario": "one_pixel_tolerance", "domain": "all valid optical pixels",
         "screening_filter": "raw screening candidates", **_metrics(predicted, reference, valid, tolerance_pixels=1)},
    ]
    baseline = scenarios[0]
    for scenario in scenarios[1:]:
        scenario["precision_change_vs_baseline"] = (
            scenario["precision"] - baseline["precision"]
            if scenario["precision"] is not None and baseline["precision"] is not None else None
        )
        scenario["recall_change_vs_baseline"] = (
            scenario["recall"] - baseline["recall"]
            if scenario["recall"] is not None and baseline["recall"] is not None else None
        )
    return {
        "status": "available", "provenance": "real saved live raster/vector bundle",
        "reference": "Hansen 2023–2024 loss-year codes compared with screening vegetation-loss candidates",
        "source_directory": str(root.resolve()), "reference_positive_pixels": int(reference.sum()),
        "valid_comparison_pixels": int(valid.sum()),
        "baseline_reproduction": {
            "precision": baseline["precision"], "recall": baseline["recall"],
            "expected_precision": 0.01774695726011888, "expected_recall": 0.5747021081576535,
            "matches_saved_summary": bool(
                np.isclose(baseline["precision"], 0.01774695726011888, atol=1e-6)
                and np.isclose(baseline["recall"], 0.5747021081576535, atol=1e-6)
            ),
        },
        "scenarios": scenarios,
        "definitions": {
            "baseline_forest_domain_exact": "Pixels with past-stack NDVI >= 0.4; no canopy-cover layer is substituted.",
            "persistence_filter_exact": "Intersects the saved 2023–2026 retrospective persistence candidate vector with Hansen; this is not independent confirmation.",
            "one_pixel_tolerance": "A predicted pixel is a precision match if it lies within one 8-neighbour pixel of any Hansen loss pixel; a Hansen pixel is a recall match if it lies within one pixel of any predicted pixel. Counts are pixel-based and can be many-to-one.",
        },
        "limitations": [
            "Hansen and spectral screening differ in definitions and date windows; their effects cannot be isolated with these data.",
            "Hansen is a comparison dataset, not field truth; no overall agreement is headlined.",
            "Baseline forest is approximated by past-composite NDVI >= 0.4, not an independent forest map.",
            "Persistence is retrospective and shares the annual imagery used by the screening pipeline.",
        ],
    }


def write_hansen_diagnostics(input_directory: Path, output_directory: Path) -> tuple[Path, Path]:
    """Write JSON and CSV diagnostics without modifying the saved input run."""
    report = calculate_hansen_diagnostics(input_directory)
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    json_path, csv_path = output / "hansen_diagnostics.json", output / "hansen_diagnostics.csv"
    with atomic_path(json_path) as temporary:
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    fields = ["scenario", "domain", "screening_filter", "precision", "recall",
              "precision_change_vs_baseline", "recall_change_vs_baseline", "predicted_pixels",
              "hansen_loss_pixels", "matched_prediction_pixels", "matched_hansen_pixels", "tolerance_pixels"]
    with atomic_path(csv_path) as temporary, temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report["scenarios"])
    return json_path, csv_path
