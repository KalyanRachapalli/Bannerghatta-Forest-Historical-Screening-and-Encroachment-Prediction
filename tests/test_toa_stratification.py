"""Focused checks for descriptive TOA fallback strata."""
from __future__ import annotations

import csv

import numpy as np
import rasterio
from rasterio.transform import from_origin

from toa_stratification import (
    fallback_share_bin,
    period_fallback_share,
    sampled_fallback_shares,
    score_by_stratum,
    write_stratification,
)


def _write_annual(path, fallback: np.ndarray) -> None:
    data = np.zeros((5, *fallback.shape), dtype="float32")
    data[4] = fallback
    with rasterio.open(path, "w", driver="GTiff", height=fallback.shape[0], width=fallback.shape[1],
                       count=5, dtype="float32", crs="EPSG:32643", transform=from_origin(0, 60, 30, 30),
                       nodata=-9999) as dst:
        dst.write(data)


def test_fallback_strata_from_small_annual_fixture(tmp_path) -> None:
    annual = tmp_path / "annual"
    annual.mkdir()
    _write_annual(annual / "annual_2020.tif", np.array([[0, 1], [0, 0]], dtype="float32"))
    _write_annual(annual / "annual_2021.tif", np.array([[1, 1], [0, 0]], dtype="float32"))

    shares = sampled_fallback_shares(annual, np.array([0, 0]), np.array([0, 1]))
    assert shares is not None
    assert shares.tolist() == [0.5, 1.0]
    assert fallback_share_bin(0.0) == "0%"
    assert fallback_share_bin(0.01) == "0-1%"
    assert fallback_share_bin(0.01001) == ">1%"
    assert period_fallback_share(annual, 2020, 2021) == 3 / 8

    rows = score_by_stratum(np.array([0, 1]), np.array([0.1, 0.9]), shares)
    assert rows[0]["samples"] == 0
    assert rows[1]["samples"] == 0
    assert rows[2]["samples"] == 2
    assert rows[2]["roc_auc"] == 1.0
    json_path, csv_path = write_stratification(tmp_path, {"spatial_cv": rows, "temporal": []})
    assert json_path.is_file()
    with csv_path.open(encoding="utf-8", newline="") as stream:
        assert next(csv.DictReader(stream))["metric_family"] == "spatial_cv"
