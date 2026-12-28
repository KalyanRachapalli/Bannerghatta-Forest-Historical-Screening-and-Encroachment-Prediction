"""Buffered spatial model selection, calibration and metrics for Part 2."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from scipy.spatial import cKDTree
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
CANDIDATES = (
    {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 4, "max_features": "sqrt", "class_weight": None},
    {"n_estimators": 300, "max_depth": 18, "min_samples_leaf": 8, "max_features": 0.7, "class_weight": "balanced_subsample"},
    {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 12, "max_features": "sqrt", "class_weight": "balanced"},
    {"n_estimators": 500, "max_depth": 10, "min_samples_leaf": 16, "max_features": 0.8, "class_weight": None},
)
WIDE_CANDIDATES = CANDIDATES + (
    {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 4, "max_features": .5, "class_weight": None, "max_samples": .7},
    {"n_estimators": 250, "max_depth": 8, "min_samples_leaf": 6, "max_features": .8, "class_weight": "balanced", "max_samples": .7},
    {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 6, "max_features": "sqrt", "class_weight": None, "max_samples": .8},
    {"n_estimators": 300, "max_depth": 16, "min_samples_leaf": 14, "max_features": .5, "class_weight": "balanced_subsample", "max_samples": .8},
    {"n_estimators": 350, "max_depth": None, "min_samples_leaf": 6, "max_features": .7, "class_weight": "balanced", "max_samples": .9},
    {"n_estimators": 400, "max_depth": 12, "min_samples_leaf": 20, "max_features": 1., "class_weight": None, "max_samples": .7},
    {"n_estimators": 450, "max_depth": 18, "min_samples_leaf": 4, "max_features": .8, "class_weight": None, "max_samples": .9},
    {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 20, "max_features": .7, "class_weight": "balanced_subsample", "max_samples": .8},
)
TOP_FRACTIONS = (.05, .10, .20)


@dataclass
class Samples:
    x: np.ndarray
    y: np.ndarray
    xy: np.ndarray
    horizon: np.ndarray
    anchor: np.ndarray | None = None
    toa: np.ndarray | None = None

    def subset(self, mask):
        return Samples(self.x[mask], self.y[mask], self.xy[mask], self.horizon[mask],
                       None if self.anchor is None else self.anchor[mask],
                       None if self.toa is None else self.toa[mask])


def model_metrics(y, p, *, curves=False, weights=None):
    """Score equal-area pixels or a sample with inverse-inclusion weights."""
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    if n == 0:
        return {"status": "no_observed_pixels", "pixels": 0, "positives": 0}
    order = np.argsort(-p, kind="stable")
    ordered_weights = None if weights is None else weights[order]
    if ordered_weights is None:
        pixels = n
        positives = int(y.sum())
        counts = np.cumsum(y[order], dtype="int64")
    else:
        pixels = round(float(weights.sum()))
        positives = round(float(np.dot(weights, y)))
        counts = np.cumsum(y[order] * ordered_weights)
        coverage = np.cumsum(ordered_weights)
        coverage[-1] = pixels  # Exact population count, without cumsum roundoff.
    base = positives / pixels
    result = {"status": "ok" if 0 < positives < pixels else "one_class", "pixels": pixels, "positives": positives,
              "area_ha": pixels * .01, "event_rate": base,
              "pr_auc": float(average_precision_score(y, p, sample_weight=weights)) if positives else None,
              "roc_auc": float(roc_auc_score(y, p, sample_weight=weights)) if 0 < positives < pixels else None,
              "brier_score": float(brier_score_loss(y, p, sample_weight=weights)), "top_area": {}}
    if weights is not None:
        result["evaluated_samples"] = n

    def at_fraction(fraction):
        k = min(pixels, max(1, int(np.ceil(fraction * pixels))))
        if ordered_weights is None:
            events = counts[k - 1]
        else:
            # Use the fractional area of the boundary sample's represented pixels.
            index = int(np.searchsorted(coverage, k))
            events = counts[index] - (coverage[index] - k) * y[order[index]]
        precision = float(events / k)
        return {"fraction": fraction, "selected_pixels": k, "precision": precision,
                "capture": float(events / positives) if positives else None,
                "lift": precision / base if base else None}

    for fraction in TOP_FRACTIONS:
        result["top_area"][str(int(fraction * 100))] = at_fraction(fraction)
    if curves:
        result["gain_lift"] = [at_fraction(float(f)) for f in np.arange(1, 21) / 20]
        bins = np.minimum((p * 10).astype(int), 9)
        rows = []
        for index in range(10):
            mask = bins == index
            if not mask.any():
                continue
            w = None if weights is None else weights[mask]
            rows.append({"bin": index, "pixels": int(mask.sum()) if w is None else round(float(w.sum())),
                         "mean_probability": float(np.average(p[mask], weights=w)),
                         "observed_fraction": float(np.average(y[mask], weights=w))})
        result["reliability"] = rows
    return result


def evaluation_sample(y, fallback, fraction, seed):
    """Keep all events and sample negatives separately by reflectance source."""
    if fraction == 1:
        return slice(None), None
    rng = np.random.default_rng(seed)
    weights = np.zeros(len(y))
    weights[y == 1] = 1
    for flag in (False, True):
        negatives = np.flatnonzero((y == 0) & (fallback == flag))
        if len(negatives):
            count = int(np.ceil(len(negatives) * fraction))
            chosen = rng.choice(negatives, count, replace=False)
            weights[chosen] = len(negatives) / count
    selected = weights > 0
    return selected, weights[selected]


def block_ids(xy, size):
    coords = np.floor(xy / size).astype("int64")
    _, groups = np.unique(coords, axis=0, return_inverse=True)
    return groups


def buffered_folds(data, block_size, repeats=2):
    """Repeated GroupKFold on entire blocks plus a half-block distance purge."""
    groups = block_ids(data.xy, block_size)
    unique = np.unique(groups)
    fold_count = min(3, len(unique))
    if fold_count < 2:
        return []
    folds = []
    for repeat in range(repeats):
        order = np.random.default_rng(SEED + repeat).permutation(unique)
        for _, selected in GroupKFold(n_splits=fold_count).split(order, groups=np.arange(len(order))):
            valid_mask = np.isin(groups, order[selected])
            train, valid = np.flatnonzero(~valid_mask), np.flatnonzero(valid_mask)
            gap = cKDTree(data.xy[valid]).query(data.xy[train], k=1)[0]
            train = train[gap >= block_size / 2]
            if np.unique(data.y[train]).size == 2 and np.unique(data.y[valid]).size == 2:
                folds.append((train, valid))
    return folds


def residual_block_size(data):
    """Estimate a training-only residual semivariogram from a spatial pilot."""
    rng = np.random.default_rng(SEED)
    folds = buffered_folds(data, 500, repeats=1)
    if not folds:
        return 500, {"status": "insufficient_pilot_blocks", "lags": []}
    train, valid = folds[0]
    pilot = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400)).fit(data.x[train], data.y[train])
    chosen = rng.choice(valid, min(len(valid), 1600), replace=False)
    residual = data.y[chosen] - pilot.predict_proba(data.x[chosen])[:, 1]
    left, right = np.triu_indices(len(chosen), k=1)
    distance = np.linalg.norm(data.xy[chosen[left]] - data.xy[chosen[right]], axis=1)
    gamma = (residual[left] - residual[right]) ** 2 / 2
    sill = float(np.var(residual))
    bins = []
    selected = None
    for lag in (250, 500, 1000, 2000, 3000, 5000):
        covered = (distance >= lag * .7) & (distance < lag * 1.3)
        if covered.sum() < 30:
            continue
        mean = float(gamma[covered].mean())
        bins.append({"lag_m": lag, "pairs": int(covered.sum()), "semivariance": mean})
        if selected is None and sill > 0 and mean >= .95 * sill:
            selected = max(500, lag)
    # Report when the spatial extent cannot support the estimated correlation range.
    estimated = selected
    selected = next((size for size in (selected or 1000, 1000, 500, 250)
                     if len(buffered_folds(data, size, repeats=1)) >= 2), 250)
    return selected, {"status": "estimated" if selected == estimated else "feasible_fallback",
                      "estimated_range_m": estimated, "sill": sill, "lags": bins}


def shared_block_size(main, three, preferred):
    """Preserve the original block size when both training datasets can use it."""
    counts = {}
    for size in dict.fromkeys((preferred, 1000, 500, 250)):
        counts[size] = (len(buffered_folds(main, size)), len(buffered_folds(three, size)))
        if min(counts[size]) >= 2:
            return size, counts
    raise ValueError(f"MAIN and THREE each require two usable buffered folds. "
                     f"Fold counts by block size in metres (MAIN, THREE): {counts}")


def forest(params, *, n_jobs=2):
    return RandomForestClassifier(**params, random_state=SEED, n_jobs=n_jobs)


def _fold_predict(estimator, x, y, train, valid, serial_trees=False, weights=None):
    fitted = clone(estimator)
    if serial_trees and isinstance(fitted, RandomForestClassifier):
        fitted.set_params(n_jobs=1)
    fit_options = {} if weights is None else {"sample_weight": weights[train]}
    fitted.fit(x[train], y[train], **fit_options)
    return fitted.predict_proba(x[valid])[:, 1]


def _fold_scores(y, folds, probabilities):
    votes, counts = np.zeros(len(y)), np.zeros(len(y), dtype=int)
    scores = []
    for (train, valid), p in zip(folds, probabilities, strict=True):
        votes[valid] += p
        counts[valid] += 1
        metrics = model_metrics(y[valid], p)
        scores.append({"training": len(train), "validation": len(valid),
                       "pr_auc": metrics["pr_auc"], "top_10_capture": metrics["top_area"]["10"]["capture"]})
    keep = counts > 0
    return keep, votes[keep] / counts[keep], scores


def _candidate_predictions(estimators, data, folds, *, fold_jobs, weights=None):
    if fold_jobs == 1:
        return [_fold_predict(model, data.x, data.y, train, valid, weights=weights)
                for model in estimators for train, valid in folds]
    # Keep tree and native-library work serial inside each independent fit.
    with threadpool_limits(limits=1):
        return Parallel(n_jobs=fold_jobs, prefer="threads", batch_size=1)(
            delayed(_fold_predict)(model, data.x, data.y, train, valid, serial_trees=True, weights=weights)
            for model in estimators for train, valid in folds
        )


def crossfit(estimator, data, folds, columns=None, *, fold_jobs=1, weights=None):
    """Return training scores in fold order, regardless of completion order."""
    subset = data if columns is None else Samples(data.x[:, columns], data.y, data.xy, data.horizon)
    probabilities = _candidate_predictions([estimator], subset, folds, fold_jobs=fold_jobs, weights=weights)
    return _fold_scores(data.y, folds, probabilities)


def _subsample_folds(y, folds, fraction):
    if fraction == 1:
        return folds
    rng = np.random.default_rng(SEED)
    subsets = []
    for train, valid in folds:
        pieces = []
        for label in (0, 1):
            group = train[y[train] == label]
            size = int(np.ceil(len(group) * fraction))
            pieces.append(rng.choice(group, size, replace=False))
        subsets.append((np.sort(np.concatenate(pieces)), valid))
    return subsets


def objective_summary(folds):
    pr = [row["pr_auc"] for row in folds]
    capture = [row["top_10_capture"] for row in folds]
    objectives = (np.asarray(pr) + capture) / 2
    return {"pr_auc": float(np.mean(pr)), "top_10_capture": float(np.mean(capture)),
            "objective": float((np.mean(pr) + np.mean(capture)) / 2), "objective_std": float(np.std(objectives)),
            "folds": folds}


def _score_candidates(data, folds, spaces, budgets, jobs, fold_jobs, fraction):
    estimators = [forest({**params, "n_estimators": budget}, n_jobs=jobs)
                  for params, budget in zip(spaces, budgets, strict=True)]
    predictions = _candidate_predictions(estimators, data, folds, fold_jobs=fold_jobs)
    outcomes = []
    for i, params in enumerate(spaces):
        start = i * len(folds)
        keep, p, scores = _fold_scores(data.y, folds, predictions[start:start + len(folds)])
        row = {"params": params, **objective_summary(scores), "pooled_oof": model_metrics(data.y[keep], p)}
        if budgets[i] != params["n_estimators"] or fraction < 1:
            row.update(selection_trees=budgets[i], selection_fraction=fraction)
        outcomes.append((row, keep, p))
    return outcomes


def select_forest(data, block_size, *, n_jobs=2, select_trees=None, select_fraction=1., with_oof=False,
                  fold_jobs=1, halving=False, candidates=CANDIDATES):
    """Tune on training cohorts only, with equal weight on PR and top-10 capture."""
    folds = buffered_folds(data, block_size)
    if len(folds) < 2:
        raise ValueError("Forecast training needs at least two usable buffered spatial folds.")
    budgets = [min(params["n_estimators"], select_trees or params["n_estimators"]) for params in candidates]
    screened = None
    if halving:
        fraction = select_fraction * .25
        screened = _score_candidates(data, _subsample_folds(data.y, folds, fraction), candidates,
                                     [(trees + 3) // 4 for trees in budgets], n_jobs, fold_jobs, fraction)
        survivors = sorted(sorted(range(len(candidates)), key=lambda i: -screened[i][0]["objective"])[:2])
        candidates = [candidates[i] for i in survivors]
        budgets = [budgets[i] for i in survivors]
    final = _score_candidates(data, _subsample_folds(data.y, folds, select_fraction), candidates,
                              budgets, n_jobs, fold_jobs, select_fraction)
    winner = max(range(len(final)), key=lambda i: final[i][0]["objective"])
    best, keep, p = final[winner]
    results = [entry[0] for entry in final]
    if screened:
        results[0]["halving_screen"] = [entry[0] for entry in screened]
    if with_oof:
        oof = (keep, p) if budgets[winner] == best["params"]["n_estimators"] and select_fraction == 1 else None
        return best["params"], results, oof
    return best["params"], results


@dataclass
class Calibration:
    intercept: float
    coefficient: float
    offset: float
    training_area_prevalence: float
    sampled_prevalence: float
    oof_pixels: int

    def apply(self, p):
        return expit(self.intercept + self.coefficient * logit(np.clip(p, 1e-6, 1 - 1e-6)) + self.offset)


def calibrate(data, block_size, params, area_prevalence, *, n_jobs=2, oof=None):
    if oof is None:
        keep, p, _ = crossfit(forest(params, n_jobs=n_jobs), data, buffered_folds(data, block_size))
    else:
        keep, p = oof
    focus = data.horizon[keep] == 3
    labels, raw = data.y[keep][focus], p[focus]
    if np.unique(labels).size != 2 or not 0 < area_prevalence < 1:
        raise ValueError("Three-year spatial OOF predictions need both classes for calibration.")
    platt = LogisticRegression().fit(logit(np.clip(raw, 1e-6, 1 - 1e-6))[:, None], labels)
    # Use prevalence among the actual three-year OOF rows, for any requested class ratio.
    sample_rate = float(labels.mean())
    return Calibration(float(platt.intercept_[0]), float(platt.coef_[0, 0]),
                       float(logit(area_prevalence) - logit(sample_rate)), area_prevalence,
                       sample_rate, int(labels.size))


def bootstrap_intervals(y, p, groups, iterations=200):
    rng = np.random.default_rng(SEED)
    indices = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    if len(indices) < 2 or np.unique(y).size != 2:
        return None
    block_sizes = np.array([len(index) for index in indices])
    block_events = np.array([int(y[index].sum()) for index in indices])
    draws = rng.integers(len(indices), size=(iterations, len(indices)))
    positives = block_events[draws].sum(axis=1)
    totals = block_sizes[draws].sum(axis=1)
    estimates = []
    for draw in draws[(positives > 0) & (positives < totals)]:
        # Preserve the original resample order for exact top-area tie handling.
        picks = np.concatenate([indices[i] for i in draw])
        scored = model_metrics(y[picks], p[picks])
        estimates.append([scored["pr_auc"], scored["roc_auc"], scored["top_area"]["10"]["capture"]])
    if not estimates:
        return None
    intervals = np.percentile(estimates, [2.5, 97.5], axis=0).T
    return {"replicates": len(estimates), **dict(zip(("pr_auc", "roc_auc", "top_10_capture"), intervals.tolist(), strict=True))}


def block_sensitivity(data, params, *, n_jobs=2, selection_block=None, selection_oof=None):
    rows = []
    for size in (1000, 2000, 5000):
        folds = buffered_folds(data, size)
        if not folds:
            rows.append({"block_m": size, "status": "insufficient_buffered_blocks"})
            continue
        if size == selection_block and selection_oof is not None:
            keep, p = selection_oof
        else:
            keep, p, _ = crossfit(forest(params, n_jobs=n_jobs), data, folds)
        y = data.y[keep]
        rows.append({"block_m": size, "status": "ok", "folds": len(folds), "metrics": model_metrics(y, p),
                     "cluster_bootstrap_ci95": bootstrap_intervals(y, p, block_ids(data.xy[keep], size))})
    return rows


def hgb_classifier(params=None):
    return HistGradientBoostingClassifier(random_state=SEED, **({"max_iter": 100} if params is None else params))


class AveragedClassifier(ClassifierMixin, BaseEstimator):
    """Equal-weight average of RF and HGB probabilities."""

    def __init__(self, rf, hgb):
        self.rf = rf
        self.hgb = hgb

    def fit(self, x, y):
        self.rf_ = clone(self.rf).fit(x, y)
        self.hgb_ = clone(self.hgb).fit(x, y)
        self.classes_ = self.rf_.classes_
        return self

    @classmethod
    def from_fitted(cls, rf, hgb):
        model = cls(rf, hgb)
        model.rf_, model.hgb_ = rf, hgb
        model.classes_ = rf.classes_
        return model

    def predict_proba(self, x):
        return (self.rf_.predict_proba(x) + self.hgb_.predict_proba(x)) / 2


def fit_benchmarks(data, names, params, *, n_jobs=2, ablation_trees=None, skip_ablations=False, hgb_params=None):
    """Refit all comparisons on precisely the training cohorts used by the RF."""
    all_columns = list(range(len(names)))
    definitions = {
        "hist_gradient_boosting": (hgb_classifier(hgb_params), all_columns),
        "logistic_regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=400)), all_columns),
    }
    for feature in ("d_road", "d_edge"):
        if feature in names:
            definitions[feature + "_only"] = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=400)), [names.index(feature)])
    if not skip_ablations:
        ablation_params = params if ablation_trees is None else {**params, "n_estimators": ablation_trees}
        for feature in ("d_road", "d_edge", "d_built", "d_boundary", "slope", "hist_loss_rate"):
            if feature in names:
                columns = [i for i, name in enumerate(names) if name != feature]
                definitions["without_" + feature] = (forest(ablation_params, n_jobs=n_jobs), columns)
    return {name: (model.fit(data.x[:, columns], data.y), columns) for name, (model, columns) in definitions.items()}


def _tree_moments(trees, block):
    total = np.zeros(len(block), dtype="float64")
    squared = np.zeros_like(total)
    for tree in trees:
        votes = tree.predict_proba(block)[:, 1]
        total += votes
        np.square(votes, out=votes)
        squared += votes
    return total, squared


def predict(model, features, columns=None, *, batch=30_000, variance=False, moment_jobs=1):
    means = np.empty(len(features), dtype="float64")
    spreads = np.empty_like(means) if variance else None
    for start in range(0, len(features), batch):
        window = slice(start, start + batch)
        block = features[window] if columns is None else features[window][:, columns]
        if spreads is None:
            means[window] = model.predict_proba(block)[:, 1]
            continue
        trees = model.estimators_
        if moment_jobs == 1:
            total, squared = _tree_moments(trees, block)
        else:
            # Limit partial buffers to the requested worker count, then reduce in tree order.
            size = (len(trees) + moment_jobs - 1) // moment_jobs
            with threadpool_limits(limits=1):
                moments = Parallel(n_jobs=moment_jobs, prefer="threads")(
                    delayed(_tree_moments)(trees[i:i + size], block) for i in range(0, len(trees), size)
                )
            total, squared = moments[0]
            for partial_total, partial_squared in moments[1:]:
                total += partial_total
                squared += partial_squared
        means[window] = total / len(trees)
        squared /= len(trees)
        np.subtract(squared, np.square(means[window]), out=squared)
        np.maximum(squared, 0, out=spreads[window])
    return means, spreads


def predict_comparisons(models, features, *, batch=30_000):
    """Score all models from each shared feature batch, slicing each schema once."""
    scores = {name: np.empty(len(features), dtype="float64") for name in models}
    specs = {name: None if columns is None else tuple(columns) for name, (_, columns) in models.items()}
    grouped = {}
    for name, (model, _) in models.items():
        grouped.setdefault(specs[name], []).append((name, model))
    for start in range(0, len(features), batch):
        window = slice(start, start + batch)
        block = features[window]
        for columns, group in grouped.items():
            matrix = block if columns is None else block[:, columns]
            for name, model in group:
                scores[name][window] = model.predict_proba(matrix)[:, 1]
    return scores
