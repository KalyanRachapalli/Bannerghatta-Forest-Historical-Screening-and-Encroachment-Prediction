"""Independent expected answers for the historical screening rule."""

import numpy as np
import rasterio
from rasterio.transform import from_origin

from screening import clean_binary_mask, dynamic_min_patch_pixels, run_screening


def test_screening_toy_known_ndvi_ndbi_and_area(tmp_path):
    grid = np.broadcast_to(
        np.array([.1, .5, .2, .1, .5, .2], dtype="float32")[:, None, None],
        (6, 30, 30),
    ).copy()
    grid[3:, 3:12, 3:12] = np.array([.25, .3, .11])[:, None, None]
    grid[3:, 17:26, 17:26] = np.array([.25, .3, .4])[:, None, None]
    transform = from_origin(762550, 1426220, 20, 20)
    source = tmp_path / "input.tif"
    with rasterio.open(source, "w", driver="GTiff", height=30, width=30,
                       count=6, dtype="float32", crs="EPSG:32643",
                       transform=transform, nodata=-9999) as out:
        out.write(grid)
    result = run_screening(source)
    assert dynamic_min_patch_pixels(transform) == 7
    assert result.vegetation_loss_mask.sum() == 162
    assert result.new_built_up_mask.sum() == 81
    assert len(result.vegetation_loss) == 2
    assert len(result.new_built_up) == 1
    assert np.isclose(result.vegetation_loss.area_ha.sum(), 162 * .04)
    assert np.isclose(result.new_built_up.area_ha.sum(), 81 * .04)


def test_screening_diagonal_component_policy():
    grid = np.zeros((12, 12), dtype=bool)
    grid[1:4, 1:4] = True
    grid[4:7, 4:7] = True
    assert clean_binary_mask(grid, min_patch_pixels=15).sum() == 18
