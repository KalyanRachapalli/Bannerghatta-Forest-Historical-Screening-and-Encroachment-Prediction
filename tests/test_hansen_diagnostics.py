"""Hand-checked confusion metrics for the controlled Hansen tolerance rule."""
from __future__ import annotations

import numpy as np

from hansen_diagnostics import _metrics


def test_one_pixel_tolerance_matches_diagonal_hansen_neighbor() -> None:
    predicted = np.array([[True, False], [False, False]])
    hansen = np.array([[False, True], [False, False]])
    valid = np.ones((2, 2), dtype=bool)

    exact = _metrics(predicted, hansen, valid)
    tolerant = _metrics(predicted, hansen, valid, tolerance_pixels=1)

    assert exact["precision"] == 0.0
    assert exact["recall"] == 0.0
    assert tolerant["precision"] == 1.0
    assert tolerant["recall"] == 1.0
    assert tolerant["tolerance_pixels"] == 1
