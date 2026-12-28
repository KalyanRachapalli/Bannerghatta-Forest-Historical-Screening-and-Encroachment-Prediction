"""Offline unit tests for index, threshold, area, and SCL logic."""
from __future__ import annotations

import numpy as np
from rasterio.transform import from_origin

from gee_pipeline import scl_valid_mask_values
from screening import calculate_indices, clean_binary_mask, polygons_from_mask


def test_index_math_and_nodata_preservation() -> None:
    """NDVI/NDBI formulae retain correct values and discard nodata pixels."""
    stack = np.array([
        [[0.2, -9999.0]], [[0.6, 0.8]], [[0.4, 0.3]],
        [[0.2, -9999.0]], [[0.4, 0.8]], [[0.5, 0.3]],
    ], dtype="float32")
    ndvi_past, _, ndbi_past, _, dndvi, dndbi, valid = calculate_indices(stack)
    assert valid.tolist() == [[True, False]]
    assert np.isclose(ndvi_past[0, 0], 0.5)
    assert np.isclose(ndbi_past[0, 0], -0.2)
    assert np.isclose(dndvi[0, 0], (0.4 - 0.2) / (0.4 + 0.2) - 0.5)
    assert np.isclose(dndbi[0, 0], (0.5 - 0.4) / (0.5 + 0.4) - (-0.2))
    assert np.isnan(ndvi_past[0, 1])


def test_threshold_cleanup_removes_small_components() -> None:
    """Morphological cleaning preserves a substantial patch but removes a speck."""
    mask = np.zeros((12, 12), dtype=bool)
    mask[3:9, 3:9] = True
    mask[0, 0] = True
    cleaned = clean_binary_mask(mask, min_patch_pixels=16)
    assert cleaned[5, 5]
    assert not cleaned[0, 0]


def test_epsg_32643_area_is_hectares() -> None:
    """A 100 m square on the projected grid is exactly one hectare."""
    mask = np.ones((10, 10), dtype=bool)
    areas = polygons_from_mask(mask, from_origin(700_000, 1_400_000, 10, 10), "EPSG:32643")
    assert len(areas) == 1
    assert np.isclose(areas.iloc[0].area_ha, 1.0)


def test_scl_mask_logic() -> None:
    """Required Sentinel-2 invalid SCL classes are excluded without QA60."""
    values = np.arange(12)
    actual = scl_valid_mask_values(values)
    expected = np.array([False, False, True, False, True, True, True, False, False, False, False, False])
    assert np.array_equal(actual, expected)
