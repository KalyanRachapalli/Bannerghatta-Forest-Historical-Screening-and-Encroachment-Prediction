"""Evaluate three-year forecast leads with a fresh model at each historical cutoff."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from forecast_data import YEARS, annual_path, validate_inputs, write_json
from forecast_features import FEATURES, anchor_predictors, labeled_outcomes
from forecast_model import (
    calibrate,
    forest,
    model_metrics,
    predict,
    residual_block_size,
    select_forest,
    shared_block_size,
)
from forecast_pipeline import _three_year_area_rate, _train_samples

MINIMUM_TEST_COHORTS = 2


def backtest_plan(years):
    """At cutoff X, forecast X→X+3 with only training outcomes through X."""
    available = set(years)
    for cutoff in sorted(available):
        if cutoff + 3 not in available:
            continue
        train = [(year, year + horizon) for year in sorted(available) for horizon in (1, 2, 3)
                 if year + horizon <= cutoff and year + horizon in available]
        if any(end - start == 3 for start, end in train):
            yield cutoff, train, (cutoff, cutoff + 3)


def _summary(y, scores, *, probability=True):
    metrics = model_metrics(y, scores, curves=probability)
    top = metrics["top_area"]["5"]
    # Allocate ties at the cutoff proportionally, including the all-zero baseline.
    k = top["selected_pixels"]
    threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
    higher, tied = scores > threshold, scores == threshold
    precision = (y[higher].sum() + (k - higher.sum()) * y[tied].mean()) / k
    return {"roc_auc": metrics["roc_auc"], "pr_auc": metrics["pr_auc"],
            "precision_top_5pct": float(precision),
            "brier_score": metrics["brier_score"] if probability else None,
            "reliability": metrics.get("reliability") if probability else None}


def run_backtest(inputs: Path, *, samples=5000, spacing=30, n_jobs=2):
    available = [year for year in YEARS if annual_path(inputs, year).is_file()]
    plan = list(backtest_plan(available))
    result = {"available_years": available, "minimum_test_cohorts": MINIMUM_TEST_COHORTS,
              "potential_test_cohorts": len(plan), "scored_test_cohorts": 0,
              "periods": [], "skipped": [], "target": "Dynamic World trees to built over three years",
              "design": "Cutoff-year imagery is the forecast baseline. Training outcomes end by the cutoff. "
                        "Calibration uses buffered out-of-fold training scores. "
                        "Nearby built land is a ranking baseline with no probability calibration."}
    if len(plan) < MINIMUM_TEST_COHORTS:
        return _insufficient(result)
    source, profile, mask, boundary, _, _ = validate_inputs(inputs, years=available)
    result["provenance"] = source["provenance"]
    completed = []
    for cutoff, cohorts, (first, last) in plan:
        try:
            training, counts, _ = _train_samples(inputs, profile, mask, boundary, {}, samples, spacing,
                                                 cohorts=cohorts, outcome_cutoff=cutoff)
            three = training.subset(training.horizon == 3)
            preferred, _ = residual_block_size(training)
            block, _ = shared_block_size(training, three, preferred)
            params, _, oof = select_forest(training, block, n_jobs=n_jobs, with_oof=True)
            calibration = calibrate(training, block, params, _three_year_area_rate(counts), n_jobs=n_jobs, oof=oof)
        except ValueError as exc:
            result["skipped"].append({"cutoff": cutoff, "test": [first, last], "reason": str(exc)})
            continue
        features, _, pixels, _, dates = anchor_predictors(inputs, first, profile, mask, boundary)
        observed, labels, _ = labeled_outcomes(inputs, last, pixels)
        y = labels[observed]
        if np.unique(y).size < 2:
            result["skipped"].append({"cutoff": cutoff, "test": [first, last],
                                      "reason": "Test contains fewer than two observed classes."})
            continue
        x = features[observed]
        x[:, FEATURES.index("horizon_years")] = last - first
        model = forest(params, n_jobs=n_jobs).fit(training.x, training.y)
        raw, _ = predict(model, x)
        scores = calibration.apply(raw)
        # Distance has no probability meaning. Scale monotonically for the shared ranking metrics.
        d = x[:, FEATURES.index("d_built")]
        proximity = 1 - (d - d.min()) / max(float(np.ptp(d)), 1.)
        completed.append({"cutoff": cutoff, "train": cohorts, "test": [first, last],
                          "test_feature_periods": dates, "test_pixels": len(y), "test_positives": int(y.sum()),
                          "block_m": block, "selected_parameters": params, "calibration": asdict(calibration),
                          "models": {"random_forest": _summary(y, scores),
                                     "no_change": _summary(y, np.zeros(len(y))),
                                     "distance_to_built": _summary(y, proximity, probability=False)}})
    result["scored_test_cohorts"] = len(completed)
    if len(completed) < MINIMUM_TEST_COHORTS:
        return _insufficient(result)
    result.update(status="available", periods=completed)
    return result


def _insufficient(result):
    result.update(status="insufficient_test_cohorts",
                  message="Fewer than two eligible temporal test cohorts are available. No scores are reported.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=5000, help="Maximum training samples per cohort.")
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least two.")
    result = run_backtest(args.inputs, samples=args.samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(result.get("message", f"Scored {result['scored_test_cohorts']} temporal test cohorts."))


if __name__ == "__main__":
    main()
