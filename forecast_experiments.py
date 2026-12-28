"""TRAIN-only diagnostics. These helpers never accept TEST rows or outputs."""
from time import perf_counter

import numpy as np
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from forecast_model import (
    CANDIDATES,
    Samples,
    buffered_folds,
    crossfit,
    forest,
    hgb_classifier,
    model_metrics,
    objective_summary,
)


def forward_folds(data, *, gap=1, last_year=2021):
    if data.anchor is None:
        raise ValueError("Forward CV needs a start year per training row.")
    endpoint = data.anchor + data.horizon
    if np.any(endpoint > last_year):
        raise ValueError("Forward CV cannot read outcomes beyond the TRAIN cutoff.")
    folds = []
    for cutoff in range(int(data.anchor.min()), last_year) if len(data.y) else ():
        train = np.flatnonzero(endpoint <= cutoff)
        valid = np.flatnonzero(data.anchor >= cutoff + gap + 1)
        if np.unique(data.y[train]).size == 2 and np.unique(data.y[valid]).size == 2:
            folds.append((cutoff, train, valid))
    return folds


def temporal_cv(data, block_size, workers, fast=False):
    # Use a prespecified candidate, because a candidate tuned on all TRAIN periods
    # has already seen the later cohorts that this diagnostic must reserve.
    start = perf_counter()
    params = {**CANDIDATES[0]}
    if fast:
        params["n_estimators"] = 100
    folds = forward_folds(data)
    spatial_started = perf_counter()
    spatial_folds = buffered_folds(data, block_size)
    _, _, spatial_rows = crossfit(forest(params, n_jobs=1), data, spatial_folds, fold_jobs=workers)
    spatial = {"status": "ok", **objective_summary(spatial_rows), "seconds": perf_counter() - spatial_started}
    if not folds:
        return {"status": "insufficient_forward_folds", "gap_years": 1, "matched_spatial": spatial,
                "params": params, "seconds": perf_counter() - start}
    splits = [(train, valid) for _, train, valid in folds]
    _, _, rows = crossfit(forest(params, n_jobs=workers), data, splits)
    for row, (cutoff, train, valid) in zip(rows, folds, strict=True):
        row.update(cutoff=cutoff, last_training_outcome=int((data.anchor[train] + data.horizon[train]).max()),
                   first_validation_anchor=int(data.anchor[valid].min()))
    return {"status": "ok", "gap_years": 1, "params": params, **objective_summary(rows),
            "matched_spatial": spatial,
            "seconds": perf_counter() - start}

def duplicate_counts(data):
    _, counts = np.unique(data.xy, axis=0, return_counts=True)
    return {"rows": len(data.y), "unique_pixels": len(counts),
            "pixels_in_multiple_cohorts": int((counts > 1).sum()),
            "duplicate_rows": int(np.maximum(0, counts - 1).sum())}


def drop_cohort_duplicates(data, counts, negative_ratio):
    """Keep an exact pixel at most once, in existing cohort order."""
    offset = 0
    seen = set()
    retained = []
    revised = []
    for cohort in counts:
        end = offset + cohort["sampled"]
        negatives, positives = [], []
        for index in range(offset, end):
            if tuple(data.xy[index]) not in seen:
                (positives if data.y[index] else negatives).append(index)
        target = min(len(positives), len(negatives) // negative_ratio)
        keep = negatives[:target * negative_ratio] + positives[:target]
        seen.update(tuple(data.xy[index]) for index in keep)
        retained.extend(keep)
        revised.append({**cohort, "sampled": len(keep), "sampled_positives": target,
                        "sampled_negatives": len(keep) - target, "duplicate_filter_removed": end - offset - len(keep),
                        "sampled_positive_fraction": target / len(keep) if keep else None})
        offset = end
    return data.subset(np.asarray(retained, dtype=int)), revised


def tune_hgb(data, block_size):
    """Stop growing boosting candidates when buffered validation stops improving."""
    started = perf_counter()
    folds = buffered_folds(data, block_size)
    if not folds:
        raise ValueError("Tuned HGB needs buffered TRAIN folds.")
    settings = [
        {"learning_rate": .1, "max_leaf_nodes": 31, "l2_regularization": 0.},
        {"learning_rate": .06, "max_leaf_nodes": 15, "l2_regularization": .5},
        {"learning_rate": .15, "max_leaf_nodes": 15, "l2_regularization": 1.},
        {"learning_rate": .1, "max_leaf_nodes": 7, "l2_regularization": 2.},
    ]
    _, _, default_folds = crossfit(hgb_classifier(), data, folds)
    default = objective_summary(default_folds)
    candidates = []
    for setting in settings:
        estimators = [hgb_classifier({**setting, "max_iter": 20, "warm_start": True, "early_stopping": False})
                      for _ in folds]
        checkpoints, best, stale = [], None, 0
        for rounds in range(20, 101, 20):
            scores = []
            for model, (train, valid) in zip(estimators, folds, strict=True):
                model.set_params(max_iter=rounds).fit(data.x[train], data.y[train])
                metrics = model_metrics(data.y[valid], model.predict_proba(data.x[valid])[:, 1])
                scores.append({"pr_auc": metrics["pr_auc"], "top_10_capture": metrics["top_area"]["10"]["capture"]})
            row = {"params": {**setting, "max_iter": rounds, "early_stopping": False}, **objective_summary(scores)}
            checkpoints.append(row)
            if best is None or row["objective"] > best["objective"]:
                best, stale = row, 0
            else:
                stale += 1
            if stale == 2:
                break
        candidates.append({**best, "checkpoints": checkpoints})
    winner = max(candidates, key=lambda row: row["objective"])
    return {**winner, "candidates": candidates, "default_spatial_cv": default, "seconds": perf_counter() - started}


def calibration_cv(data, oof, block_size, area_rate):
    """Compare calibration of TRAIN OOF predictions with separate spatial folds."""
    started = perf_counter()
    covered, raw = oof
    source = data.subset(covered)
    horizon = source.horizon == 3
    source = source.subset(horizon)
    raw = raw[horizon]
    clipped = logit(np.clip(raw, 1e-6, 1 - 1e-6))
    predictors = np.column_stack((clipped, (source.anchor.astype("float64") - 2016) / 5))
    folds = buffered_folds(source, block_size)
    rows = {name: [] for name in ("platt", "isotonic", "platt_with_year")}
    for train, valid in folds:
        y_train, y_valid = source.y[train], source.y[valid]
        shift = logit(area_rate) - logit(y_train.mean())
        shifted_scores = {}
        for name, columns in (("platt", [0]), ("platt_with_year", [0, 1])):
            model = LogisticRegression().fit(predictors[train][:, columns], y_train)
            log_odds = model.decision_function(predictors[valid][:, columns])
            shifted_scores[name] = expit(log_odds + shift)
        iso = IsotonicRegression(out_of_bounds="clip").fit(raw[train], y_train)
        shifted_scores["isotonic"] = expit(logit(np.clip(iso.predict(raw[valid]), 1e-6, 1 - 1e-6)) + shift)
        rate = y_valid.mean()
        weights = np.where(y_valid == 1, area_rate / rate, (1 - area_rate) / (1 - rate))
        for name, p in shifted_scores.items():
            rank = model_metrics(y_valid, p)
            bins = np.minimum((p * 10).astype(int), 9)
            reliability = []
            for index in np.unique(bins):
                mask = bins == index
                reliability.append({"bin": int(index), "weight": float(weights[mask].sum()),
                                    "mean_probability": float(np.average(p[mask], weights=weights[mask])),
                                    "event_rate": float(np.average(y_valid[mask], weights=weights[mask]))})
            rows[name].append({"pr_auc": rank["pr_auc"], "top_10_capture": rank["top_area"]["10"]["capture"],
                               "brier": float(brier_score_loss(y_valid, p, sample_weight=weights)),
                               "reliability": reliability})
    if not folds:
        return {"status": "insufficient_calibration_folds", "seconds": perf_counter() - started}
    return {"status": "ok", "seconds": perf_counter() - started,
            "methods": {name: {**objective_summary(values), "brier_mean": float(np.mean([v["brier"] for v in values])),
                               "brier_std": float(np.std([v["brier"] for v in values]))} for name, values in rows.items()}}


def score_variant(data, params, block_size, workers, *, folds=None, weights=None):
    started = perf_counter()
    splits = buffered_folds(data, block_size) if folds is None else folds
    if len(splits) < 2:
        return {"status": "insufficient_spatial_folds", "seconds": perf_counter() - started}
    _, _, rows = crossfit(forest(params, n_jobs=1), data, splits, fold_jobs=workers, weights=weights)
    return {"status": "ok", **objective_summary(rows), "seconds": perf_counter() - started}


def compare_features(data, names, groups, params, block_size, workers):
    splits = buffered_folds(data, block_size)
    extras = {name for group in groups.values() for name in group}
    variants = {"base": extras, "all_extras": ()}
    variants.update({f"without_{name}": group for name, group in groups.items()})
    results = {}
    for name, excluded in variants.items():
        columns = [i for i, feature in enumerate(names) if feature not in excluded]
        selected = Samples(data.x[:, columns], data.y, data.xy, data.horizon, data.anchor)
        results[name] = score_variant(selected, params, block_size, workers, folds=splits)
    return results


def compare_toa(data, params, block_size, workers):
    splits = buffered_folds(data, block_size)
    def score(rows, **kwargs):
        return score_variant(rows, params, block_size, workers, **kwargs)
    observed = np.isfinite(data.toa[:, 1:]).all()
    dropped, matched = [], []
    for train, valid in splits:
        keep = train[~data.toa[train, 0].astype(bool)]
        if np.unique(data.y[keep]).size == 2:
            dropped.append((keep, valid))
            matched.append((train, valid))
    endpoint = data.anchor + data.horizon
    weights = np.exp2((endpoint.astype(float) - 2021) / 2)
    per_band = {"status": "band_flags_missing"}
    if observed:
        augmented = Samples(np.column_stack((data.x, data.toa[:, 1:])), data.y, data.xy, data.horizon, data.anchor)
        per_band = score(augmented, folds=splits)
    drop = score(data, folds=dropped)
    if len(dropped) != len(splits):
        drop["matched_control"] = score(data, folds=matched)
    return {"control": score(data, folds=splits), "per_band_flags": per_band, "drop_toa": drop,
            "recency_weighted": score(data, folds=splits, weights=weights),
            "recency_half_life_years": 2, "toa_rows": int(data.toa[:, 0].sum())}


def compare_labels(sample_rows, params, block_size, workers, *, probability_available):
    variants = {"argmax": {}, "persistent": {"persistence": True}}
    variants.update({f"probability_{threshold:.2f}": {"built_prob_threshold": threshold}
                     for threshold in (.55, .70, .85)})
    results = {}
    for name, options in variants.items():
        started = perf_counter()
        if "built_prob_threshold" in options and not probability_available:
            results[name] = {"status": "built_probability_band_missing"}
            continue
        try:
            data, counts = sample_rows(**options)
        except ValueError as error:
            if str(error) != "No training cohorts contain both observed forest-to-built events and negatives.":
                raise
            results[name] = {"status": "no_usable_training_samples", "seconds": perf_counter() - started}
            continue
        results[name] = score_variant(data, params, block_size, workers)
        results[name].update(
            seconds=perf_counter() - started, observed=sum(row["observed"] for row in counts),
            positives=sum(row["positives"] for row in counts),
            label_changes={metric: sum(row.get(f"combined_{metric}", 0) for row in counts)
                           for metric in ("changed", "excluded", "added")},
        )
    return {"variants": results, "test_label_rule": "argmax_endpoint",
            "scope": "Each variant scores its own TRAIN labels; differences also reflect changed prevalence or target."}
