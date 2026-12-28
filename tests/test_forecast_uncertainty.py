import numpy as np

from forecast_model import model_metrics
from forecast_uncertainty import _draw_metrics, paired_intervals, pooled_intervals


def test_weighted_bootstrap_metrics_match_point_estimator_with_tied_probabilities():
    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([.8, .8, .6, .2, .1, .1])
    weights = np.array([2., 1., 0., 1., 2., 1.])
    actual = _draw_metrics(y, (y - p) ** 2, weights, np.array([1, 2, 3, 5]))
    keep = weights > 0
    expected = model_metrics(y[keep], p[keep], weights=weights[keep])
    for name in ("roc_auc", "pr_auc", "brier_score"):
        np.testing.assert_allclose(actual[name], expected[name])
    for name in ("precision", "capture", "lift"):
        np.testing.assert_allclose(actual[f"{name}_top_10"], expected["top_area"]["10"][name])


def test_paired_bootstrap_reuses_geography_between_models_and_periods():
    xy = np.repeat(np.array([[1, 1], [5, 5], [12, 12]]), 2, axis=0)
    y = np.tile([0, 1], 3)
    p = np.array([.4, .6, .7, .3, .2, .8])
    result, draws = pooled_intervals(y, xy, {"a": p, "b": p}, 4)
    assert result["blocks"] == 3
    assert result["valid_draws"] == 200
    for metric in ("pr_auc", "capture_top_10"):
        assert paired_intervals(draws, "a", "b")[metric] == {"ci95": [0., 0.], "excludes_zero": False}
