"""Stratified, area-adjusted reporting for completed independent review labels."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from atomic_io import atomic_path

REFERENCE_CLASSES = ("change", "no_change")
MAP_CLASSES = ("change", "no_change", "unclassified")
VALID_LABELS = {*REFERENCE_CLASSES, "unsure"}
EXPECTED_STRATA = (
    "flagged_vegetation_loss",
    "flagged_built_up",
    "unflagged_near_flagged_or_roads",
    "unflagged_elsewhere",
    "low_coverage",
)


def _read_labels(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".geojson", ".json", ".shp", ".gpkg"}:
        return gpd.read_file(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, comment="#", keep_default_na=False)
    raise ValueError("Labels must be a reviewer CSV or GeoJSON file.")


def _variance(area: dict[str, float], population: dict[str, int], values: dict[str, np.ndarray]) -> float | None:
    """Design variance for a stratified SRSWOR area proportion."""
    total = 0.0
    for stratum, observations in values.items():
        n, N = len(observations), int(population[stratum])
        if n == 0:
            return None
        if n == 1:
            if N > 1:
                return None
            continue
        p = float(np.mean(observations))
        sample_variance = n * p * (1.0 - p) / (n - 1)
        total += area[stratum] ** 2 * max(0.0, 1.0 - n / max(1, N)) * sample_variance / n
    return total


def _normal_ci(estimate: float, variance: float | None, low: float, high: float) -> dict[str, Any]:
    if variance is None:
        return {"estimate": float(estimate), "ci95": None, "ci_note": "Not estimable: a stratum has one reviewed sample but more than one population pixel."}
    margin = 1.96 * float(np.sqrt(max(variance, 0.0)))
    return {"estimate": float(estimate), "ci95": [max(low, estimate - margin), min(high, estimate + margin)]}


def _matrix(samples: dict[str, pd.DataFrame], areas: dict[str, float]) -> np.ndarray:
    """Rows are map classes, columns are reviewer reference classes."""
    matrix = np.zeros((len(MAP_CLASSES), len(REFERENCE_CLASSES)), dtype="float64")
    for stratum, frame in samples.items():
        if frame.empty:
            raise ValueError(f"No usable reviewer labels remain in stratum '{stratum}'.")
        for i, predicted in enumerate(MAP_CLASSES):
            for j, reference in enumerate(REFERENCE_CLASSES):
                count = int(((frame.predicted_label == predicted) & (frame.label == reference)).sum())
                matrix[i, j] += areas[stratum] * count / len(frame)
    return matrix


def _point_metrics(matrix: np.ndarray) -> tuple[dict[str, dict[str, float | None]], float]:
    metrics: dict[str, dict[str, float | None]] = {}
    for i, label in enumerate(REFERENCE_CLASSES):
        correct = float(matrix[i, i])
        user = correct / float(matrix[i, :].sum()) if matrix[i, :].sum() else None
        producer = correct / float(matrix[:, i].sum()) if matrix[:, i].sum() else None
        f1 = (2 * user * producer / (user + producer)) if user is not None and producer is not None and user + producer else None
        metrics[label] = {"precision_user_accuracy": user, "recall_producer_accuracy": producer, "f1": f1}
    overall = float(matrix[0, 0] + matrix[1, 1]) / float(matrix.sum())
    return metrics, overall


def _prepare_scenario(samples: dict[str, pd.DataFrame], mode: str) -> dict[str, pd.DataFrame]:
    result = {}
    for name, source in samples.items():
        frame = source.copy()
        if mode == "exclude":
            frame = frame.loc[frame.label.isin(REFERENCE_CLASSES)].copy()
        elif mode == "change":
            frame.loc[frame.label == "unsure", "label"] = "change"
        else:
            frame.loc[frame.label == "unsure", "label"] = "no_change"
        result[name] = frame
    return result


def _bootstrap_ci(samples: dict[str, pd.DataFrame], areas: dict[str, float], mode: str, repeats: int, seed: int) -> dict[str, list[float] | None]:
    rng = np.random.default_rng(seed)
    keys = ["overall_accuracy"] + [f"{c}.{m}" for c in REFERENCE_CLASSES for m in ("precision_user_accuracy", "recall_producer_accuracy", "f1")]
    values = {key: [] for key in keys}
    for _ in range(repeats):
        drawn: dict[str, pd.DataFrame] = {}
        for name, original in samples.items():
            frame = original.loc[original.label.isin(REFERENCE_CLASSES)].copy() if mode == "exclude" else original.copy()
            if frame.empty:
                drawn[name] = frame
            else:
                drawn[name] = frame.iloc[rng.integers(0, len(frame), size=len(frame))].copy()
        try:
            matrix = _matrix(drawn, areas)
        except ValueError:
            continue
        metrics, overall = _point_metrics(matrix)
        values["overall_accuracy"].append(overall)
        for cls, result in metrics.items():
            for key, value in result.items():
                if value is not None:
                    values[f"{cls}.{key}"].append(value)
    return {key: ([float(v) for v in np.percentile(items, [2.5, 97.5])] if items else None) for key, items in values.items()}


def _scenario(samples: dict[str, pd.DataFrame], design: dict[str, Any], mode: str, repeats: int, seed: int) -> dict[str, Any]:
    strata = design["strata"]
    areas = {name: float(info["population_area_ha"]) for name, info in strata.items() if int(info["population_pixels"]) > 0}
    population = {name: int(strata[name]["population_pixels"]) for name in areas}
    used = _prepare_scenario({name: samples[name] for name in areas}, mode)
    empty = [name for name, frame in used.items() if frame.empty]
    if empty:
        raise ValueError("No usable labels remain in positive-area strata: " + ", ".join(empty))
    matrix = _matrix(used, areas)
    metrics, overall = _point_metrics(matrix)
    area_estimates: dict[str, Any] = {}
    for col, label in enumerate(REFERENCE_CLASSES):
        indicator = {name: (frame.label.to_numpy() == label).astype("float64") for name, frame in used.items()}
        estimate = float(matrix[:, col].sum())
        variance = _variance(areas, population, indicator)
        area_estimates[label] = _normal_ci(estimate, variance, 0.0, float(design["total_map_area_ha"]))
    correct = {
        name: np.array([(row.predicted_label == row.label and row.predicted_label in REFERENCE_CLASSES) for row in frame.itertuples()], dtype="float64")
        for name, frame in used.items()
    }
    overall_ci = _normal_ci(overall, _variance(areas, population, correct), 0.0, 1.0)
    bootstrap = _bootstrap_ci(samples, areas, mode, repeats, seed)
    for cls in REFERENCE_CLASSES:
        for metric, value in metrics[cls].items():
            metrics[cls][metric] = {
                "estimate": value,
                "ci95": bootstrap[f"{cls}.{metric}"],
                "ci_method": "Stratified percentile bootstrap within design strata.",
            }
    return {
        "reviewed_samples_used": int(sum(map(len, used.values()))),
        "stratified_confusion_area_ha": {
            "map_classes_rows": list(MAP_CLASSES),
            "reference_classes_columns": list(REFERENCE_CLASSES),
            "values": matrix.tolist(),
            "area_weight_sum_ha": float(matrix.sum()),
        },
        "overall_accuracy": {**overall_ci, "ci_method": "Stratified design variance with finite-population correction; normal 95% interval."},
        "class_metrics": metrics,
        "estimated_reference_area_ha": area_estimates,
        "unclassified_map_area_ha": float(areas.get("low_coverage", 0.0)),
        "bootstrap_replicates": int(repeats),
    }


def summarize_validation(
    labels_path: Path,
    output_path: Path | None = None,
    design_path: Path | None = None,
    bootstrap_replicates: int = 1_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate reviewer labels and compute Olofsson-style area-adjusted estimates."""
    labels_path = Path(labels_path)
    design_path = Path(design_path) if design_path else labels_path.parent / "validation_sample_design.json"
    if not design_path.exists():
        raise ValueError("Sampling design sidecar is missing. Upload validation_sample_design.json with the completed labels.")
    if bootstrap_replicates < 100:
        raise ValueError("Use at least 100 bootstrap replicates for reported confidence intervals.")
    try:
        design = json.loads(design_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read the sampling design sidecar: {exc}") from exc
    if not isinstance(design.get("strata"), dict) or not design["strata"]:
        raise ValueError("Sampling design sidecar has no stratum population counts.")
    if set(design["strata"]) != set(EXPECTED_STRATA):
        missing_strata = sorted(set(EXPECTED_STRATA) - set(design["strata"]))
        unexpected_strata = sorted(set(design["strata"]) - set(EXPECTED_STRATA))
        raise ValueError(f"Sampling design has inconsistent strata; missing={missing_strata}, unexpected={unexpected_strata}.")
    labels = _read_labels(labels_path)
    required = {"sample_id", "stratum", "label", "reviewer", "predicted_label"}
    missing = sorted(required - set(labels.columns))
    if missing:
        raise ValueError("Review file is missing required fields: " + ", ".join(missing))
    if labels.empty:
        raise ValueError("Review file has no samples.")
    labels["label"] = labels.label.astype(str).str.strip().str.lower()
    invalid = sorted(set(labels.label) - VALID_LABELS)
    if invalid:
        raise ValueError("Every row must be labeled change, no_change, or unsure; invalid/missing labels: " + ", ".join(invalid[:8]))
    labels["stratum"] = labels.stratum.astype(str).str.strip()
    labels["predicted_label"] = labels.predicted_label.astype(str).str.strip().str.lower()
    invalid_predictions = sorted(set(labels.predicted_label) - set(MAP_CLASSES))
    if invalid_predictions:
        raise ValueError("Invalid predicted_label values: " + ", ".join(invalid_predictions))
    if labels.sample_id.astype(str).duplicated().any():
        raise ValueError("Duplicate sample_id values were found; each sampled point must appear once.")
    if labels.sample_id.astype(str).str.strip().eq("").any():
        raise ValueError("Every sampled row needs its original sample_id.")
    unexpected = sorted(set(labels.stratum) - set(design["strata"]))
    if unexpected:
        raise ValueError("Review file contains strata absent from its design sidecar: " + ", ".join(unexpected))
    samples: dict[str, pd.DataFrame] = {}
    for stratum, detail in design["strata"].items():
        group = labels.loc[labels.stratum == stratum].copy()
        population = int(detail.get("population_pixels", -1))
        expected = int(detail.get("sampled_points", -1))
        if population < 0 or expected < 0:
            raise ValueError(f"Stratum '{stratum}' has missing or invalid population/sample counts.")
        if population > 0 and expected == 0:
            raise ValueError(f"Positive-area stratum '{stratum}' has no sampled points.")
        if len(group) != expected:
            raise ValueError(f"Stratum '{stratum}' expected {expected} sample rows but found {len(group)}.")
        if len(group) > population:
            raise ValueError(f"Stratum '{stratum}' has more sample rows than population pixels.")
        area = float(detail.get("population_area_ha", -1))
        if not np.isfinite(area) or area < 0:
            raise ValueError(f"Stratum '{stratum}' has invalid population area.")
        expected_area = population * float(design.get("pixel_area_m2", 0)) / 10_000.0
        if expected_area > 0 and not np.isclose(area, expected_area, rtol=1e-8, atol=1e-8):
            raise ValueError(f"Population area for stratum '{stratum}' is inconsistent with its pixel count and pixel area.")
        if "stratum_population" in group and not group.empty:
            actual = pd.to_numeric(group.stratum_population, errors="coerce")
            if not (actual == population).all():
                raise ValueError(f"Population count disagrees with the sidecar for stratum '{stratum}'.")
        if "stratum_area_ha" in group and not group.empty:
            actual_area = pd.to_numeric(group.stratum_area_ha, errors="coerce")
            if not np.allclose(actual_area, area, rtol=1e-8, atol=1e-8):
                raise ValueError(f"Population area disagrees with the sidecar for stratum '{stratum}'.")
        expected_map_class = str(detail.get("map_class", ""))
        if not group.empty and (not expected_map_class or not group.predicted_label.eq(expected_map_class).all()):
            raise ValueError(f"Predicted map class disagrees with the sidecar for stratum '{stratum}'.")
        samples[stratum] = group
    total_area = float(design.get("total_map_area_ha", 0))
    area_sum = sum(float(info["population_area_ha"]) for info in design["strata"].values())
    if total_area <= 0 or not np.isclose(area_sum, total_area, rtol=1e-8, atol=1e-8):
        raise ValueError(f"Stratum area weights sum to {area_sum:.8f} ha but total mapped area is {total_area:.8f} ha.")
    total_pixels = int(design.get("total_map_pixels", -1))
    population_sum = sum(int(info["population_pixels"]) for info in design["strata"].values())
    if total_pixels < 0 or total_pixels != population_sum:
        raise ValueError(f"Stratum population counts sum to {population_sum} pixels but the design reports {total_pixels} map pixels.")
    if labels.reviewer.astype(str).str.strip().eq("").any():
        raise ValueError("Every reviewed sample needs a reviewer name or reviewer ID.")
    scenarios = {
        "unsure_excluded": _scenario(samples, design, "exclude", bootstrap_replicates, seed),
        "unsure_as_change": _scenario(samples, design, "change", bootstrap_replicates, seed + 1),
        "unsure_as_no_change": _scenario(samples, design, "no_change", bootstrap_replicates, seed + 2),
    }
    result = {
        "status": "reference_labels_reported",
        "records": len(labels),
        "reviewer_count": int(labels.reviewer.astype(str).str.strip().nunique()),
        "unsure_count": int((labels.label == "unsure").sum()),
        "total_map_area_ha": total_area,
        "low_coverage_policy": design.get("low_coverage_policy"),
        "estimation_method": "Stratified area-adjusted error matrix following Olofsson et al. (2014); area and overall-accuracy confidence intervals use design variance with finite-population correction, while class-metric intervals use stratified bootstrap.",
        "unsure_scenarios": scenarios,
        "interpretation": "Estimates depend on the sampling design and reviewer labels. They do not establish legal encroachment or validate future forecasts.",
    }
    if output_path:
        with atomic_path(Path(output_path)) as temporary:
            temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result
