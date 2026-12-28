from pathlib import Path

import numpy as np

from forecast_chips import (
    AnnualChipDataset,
    ChipRow,
    assert_chip_dates,
    chip_purge_distance,
    chip_years,
    normalization_stats,
    purge_spatial_folds,
)
from forecast_data import generate_demo


def test_chip_builder_never_reads_after_anchor_and_handles_2016_gap():
    assert chip_years(2016) == (None, None, None, None, 2016)
    assert chip_years(2019) == (None, 2016, 2017, 2018, 2019)
    years = chip_years(2020)
    assert years == (2016, 2017, 2018, 2019, 2020)
    assert_chip_dates(2020, years)
    try:
        assert_chip_dates(2020, (2017, 2018, 2019, 2020, 2021))
    except ValueError:
        pass
    else:
        raise AssertionError("post-anchor image year must be rejected")


def test_chip_windows_are_lazy_shaped_and_edge_padded(tmp_path: Path):
    inputs = tmp_path / "inputs"
    generate_demo(inputs)
    dataset = AnnualChipDataset(inputs, [ChipRow(2016, 0, 0, 1)], chip_size=17)
    first = dataset[0]
    second = dataset[0]
    assert first["image"].shape == (5, 26, 17, 17)
    assert first["valid"].shape == (5, 1, 17, 17)
    assert first["horizon_years"] == 3
    assert first["label"] == 1
    assert np.array_equal(first["image"], second["image"])
    assert np.all(first["image"][:4] == 0)  # missing 2016 history is explicit
    assert not first["valid"][-1, :, :8, :].any()  # outside the raster
    dataset.close()


def test_normalization_uses_only_the_supplied_train_rows(tmp_path: Path):
    inputs = tmp_path / "inputs"
    generate_demo(inputs)
    dataset = AnnualChipDataset(inputs, [ChipRow(2016, 70, 70, 0), ChipRow(2016, 71, 71, 1)], chip_size=17)
    stats = normalization_stats(dataset, np.array([0]))
    train_values = dataset[0]["image"][:, :-1]
    valid = dataset[0]["valid"][:, 0] > 0
    assert np.array_equal(stats["train_indices"], [0])
    assert np.isfinite(stats["mean"]).all() and np.all(stats["std"] > 0)
    assert np.isclose(stats["mean"][0], train_values[:, 0][valid].mean())
    dataset.close()


def test_chip_purge_includes_chip_radius_and_prevents_overlap():
    minimum = chip_purge_distance(500, 33, 10)
    assert minimum == 410
    xy = np.array([[0., 0.], [405., 0.], [420., 0.], [1000., 0.]])
    folds = [(np.array([1, 2, 3]), np.array([0]))]
    train, valid = purge_spatial_folds(folds, xy, minimum)[0]
    assert np.array_equal(train, [2, 3])
    assert np.all(np.linalg.norm(xy[train, None] - xy[valid], axis=2) >= minimum)
