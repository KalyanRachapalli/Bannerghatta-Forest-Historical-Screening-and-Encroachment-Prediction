"""Descriptive model metrics stratified by annual TOA fallback share."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

from atomic_io import atomic_path


def fallback_share_bin(share: float) -> str:
    """Return a stable stratum name for a fallback fraction in [0, 1]."""
    if share <= 0:
        return "0%"
    if share <= 0.01:
        return "0-1%"
    return ">1%"


def sampled_fallback_shares(annual_directory: Path, rows: np.ndarray, cols: np.ndarray) -> np.ndarray | None:
    """Mean annual fallback share at sampled pixels; unavailable if no rasters exist."""
    samples = np.zeros(rows.size, dtype="float64")
    observed = np.zeros(rows.size, dtype="uint16")
    for path in sorted(Path(annual_directory).glob("annual_*.tif")):
        with rasterio.open(path) as src:
            if src.count < 5 or rows.size == 0:
                continue
            band = src.read(5, masked=True)
            vals = np.ma.filled(band[rows, cols], np.nan)
            valid = np.isfinite(vals)
            samples[valid] += (vals[valid] > 0.5)
            observed[valid] += 1
    if not observed.any():
        return None
    return np.divide(samples, observed, out=np.zeros_like(samples), where=observed > 0)


def period_fallback_share(annual_directory: Path, start_year: int, end_year: int) -> float | None:
    """Area-weighted fallback share over annual composites in a transition window."""
    fallback = valid = 0
    found = False
    for year in range(start_year, end_year + 1):
        path = Path(annual_directory) / f"annual_{year}.tif"
        if not path.is_file():
            continue
        with rasterio.open(path) as src:
            if src.count < 5:
                continue
            values = src.read(5, masked=True)
            data = np.ma.filled(values, np.nan)
            mask = np.isfinite(data)
            fallback += int(np.count_nonzero((data > 0.5) & mask))
            valid += int(np.count_nonzero(mask))
            found = True
    return fallback / valid if found and valid else None


def score_by_stratum(y_true: np.ndarray, probabilities: np.ndarray, shares: np.ndarray,
                     *, grouping: np.ndarray | None = None) -> list[dict[str, Any]]:
    """Pool predictions within fallback bins, optionally assigning bins by group share."""
    strata_share = shares.copy()
    if grouping is not None:
        for group in np.unique(grouping):
            members = grouping == group
            strata_share[members] = float(np.mean(shares[members]))
    rows: list[dict[str, Any]] = []
    for name in ("0%", "0-1%", ">1%"):
        mask = np.array([fallback_share_bin(float(value)) == name for value in strata_share])
        if not mask.any():
            rows.append({"fallback_share_bin": name, "samples": 0, "accuracy": None,
                         "precision": None, "recall": None, "roc_auc": None})
            continue
        truth, probability = y_true[mask], probabilities[mask]
        rows.append({
            "fallback_share_bin": name, "samples": int(mask.sum()),
            "accuracy": float(accuracy_score(truth, probability >= 0.5)),
            "precision": float(precision_score(truth, probability >= 0.5, zero_division=0)),
            "recall": float(recall_score(truth, probability >= 0.5, zero_division=0)),
            "roc_auc": float(roc_auc_score(truth, probability)) if np.unique(truth).size == 2 else None,
        })
    return rows


def write_stratification(output_directory: Path, report: dict[str, Any]) -> tuple[Path, Path]:
    """Atomically persist the same strata in JSON and a flattened CSV."""
    output_directory = Path(output_directory)
    json_path = output_directory / "toa_fallback_stratification.json"
    csv_path = output_directory / "toa_fallback_stratification.csv"
    with atomic_path(json_path) as temporary:
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    rows = []
    for family in ("spatial_cv", "temporal"):
        for row in report.get(family, []):
            rows.append({"metric_family": family, **row})
    fields = ["metric_family", "model", "transition_pair", "fallback_share", "fallback_share_bin",
              "samples", "accuracy", "precision", "recall", "roc_auc", "status"]
    with atomic_path(csv_path) as temporary, temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return json_path, csv_path
