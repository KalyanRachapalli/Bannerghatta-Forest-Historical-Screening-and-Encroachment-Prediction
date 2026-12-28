"""Spatial uncertainty for frozen TEST predictions."""
import numpy as np

from forecast_model import SEED, TOP_FRACTIONS, block_ids


def interval(draws):
    return np.quantile(draws, [.025, .975]).tolist()


def _draw_metrics(y, residual_squared, weights, ties):
    area = np.cumsum(weights)
    events = np.cumsum(weights * y)
    total, positives = area[-1], events[-1]
    at_ties = events[ties]
    tie_area = area[ties]
    increments = np.diff(at_ties, prepend=0.)
    precision = np.divide(at_ties, tie_area, out=np.zeros_like(at_ties), where=tie_area > 0)
    negatives = tie_area - at_ties
    result = {
        "pr_auc": float((increments * precision).sum() / positives),
        "roc_auc": float(((2 * at_ties - increments) * np.diff(negatives, prepend=0.)).sum()
                         / (2 * positives * (total - positives))),
        "brier_score": float((weights * residual_squared).sum() / total),
    }
    for fraction in TOP_FRACTIONS:
        k = min(total, np.ceil(fraction * total))
        index = int(np.searchsorted(area, k))
        found = events[index] - (area[index] - k) * y[index]
        suffix = f"top_{int(fraction * 100)}"
        result.update({f"precision_{suffix}": found / k, f"capture_{suffix}": found / positives,
                       f"lift_{suffix}": (found / k) / (positives / total)})
    return result


def pooled_intervals(y, xy, predictions, block_size, weights=None, *, draws=200):
    """Draw physical blocks jointly across TEST periods and all estimators."""
    groups = block_ids(xy, block_size)
    n_blocks = int(groups.max()) + 1 if len(groups) else 0
    metadata = {"method": "paired_percentile_spatial_block_bootstrap", "block_m": block_size,
                "blocks": n_blocks, "requested_draws": draws, "seed": SEED}
    if n_blocks < 2:
        return {**metadata, "status": "insufficient_blocks", "valid_draws": 0, "models": {}}, {}
    weights = np.ones(len(y)) if weights is None else weights
    block_area = np.bincount(groups, weights=weights)
    block_events = np.bincount(groups, weights=weights * y)
    rng = np.random.default_rng(SEED)
    multiplicities = rng.multinomial(n_blocks, np.full(n_blocks, 1 / n_blocks), size=draws)
    event_counts = multiplicities @ block_events
    area_counts = multiplicities @ block_area
    valid = multiplicities[(event_counts > 0) & (event_counts < area_counts)]
    if len(valid) < 2:
        return {**metadata, "status": "insufficient_two_class_draws", "valid_draws": len(valid), "models": {}}, {}
    distributions, summaries = {}, {}
    for name, score in predictions.items():
        order = np.argsort(-score, kind="stable")
        ordered_y, sorted_score, ordered_weight = y[order], score[order], weights[order]
        residual_squared = (ordered_y - sorted_score.astype("float64")) ** 2
        ordered_group = groups[order]
        ties = np.r_[np.flatnonzero(np.diff(sorted_score)), len(y) - 1]
        rows = [_draw_metrics(ordered_y, residual_squared, ordered_weight * count[ordered_group], ties)
                for count in valid]
        distributions[name] = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
        summaries[name] = {key: interval(values) for key, values in distributions[name].items()}
    return {**metadata, "status": "ok", "valid_draws": len(valid), "models": summaries}, distributions



def paired_intervals(draws, left, right):
    if left not in draws or right not in draws:
        return {"status": "unavailable"}
    result = {"status": "ok"}
    for metric in ("pr_auc", "capture_top_10"):
        low, high = interval(draws[left][metric] - draws[right][metric])
        result[metric] = {"ci95": [low, high], "excludes_zero": low > 0 or high < 0}
    return result
