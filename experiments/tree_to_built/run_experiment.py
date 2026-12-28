"""Reproducible, geographically held-out tree-to-built ranking experiment."""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

import joblib
import numpy as np
from cohort import (
    ANCHOR_YEAR,
    BLOCK_M,
    CHECK_YEARS,
    END_YEAR,
    FEATURE_GROUPS,
    GAP_M,
    NAMES,
    PROVENANCE,
    SEED,
    Archive,
)
from pyproj import Transformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
SCORES = ("roc_auc", "pr_auc", "precision_top_5pct")
FAMILIES = ("rf", "logistic", "hgb", "blend")
GATE = .70


@dataclass(frozen=True)
class Variant:
    name: str
    family: str
    labels: str = "endpoint"
    groups: tuple[str, ...] = ("anchor", "terrain")
    tune: str = "baseline"

    @property
    def columns(self):
        wanted = {n for group in self.groups for n in FEATURE_GROUPS[group]}
        return [i for i, name in enumerate(NAMES) if name in wanted]


BASE_GROUPS = ("anchor", "terrain")
EXTRA_GROUPS = ("landscape", "history", "context")
ALL_GROUPS = BASE_GROUPS + EXTRA_GROUPS
PREDECLARED = [
    Variant(f"{family}_endpoint", family) for family in FAMILIES[:-1]
] + [
    Variant(f"{family}_persistent", family, "persistent") for family in FAMILIES[:-1]
] + [
    Variant(f"hgb_add_{group}", "hgb", "persistent", BASE_GROUPS + (group,)) for group in EXTRA_GROUPS
] + [
    Variant("hgb_all", "hgb", "persistent", ALL_GROUPS)
] + [
    Variant(f"hgb_without_{group}", "hgb", "persistent", tuple(g for g in ALL_GROUPS if g != group))
    for group in EXTRA_GROUPS
]

# Inner folds select between two label treatments and predeclared ways to regularize/model each family.
TUNING = PREDECLARED[:6] + [PREDECLARED[6], PREDECLARED[9]] + [
    Variant("rf_shallow", "rf", "persistent", ALL_GROUPS, "regularized"),
    Variant("logistic_strong_l2", "logistic", "persistent", ALL_GROUPS, "regularized"),
    Variant("hgb_shallow", "hgb", "persistent", ALL_GROUPS, "regularized"),
    Variant("hgb_natural_weights", "hgb", "persistent", ALL_GROUPS, "natural"),
    Variant("hgb_features_endpoint", "hgb", "endpoint", ALL_GROUPS, "regularized"),
    Variant("blend_balanced", "blend", "persistent", ALL_GROUPS, "regularized"),
    Variant("blend_endpoint", "blend", "endpoint", ALL_GROUPS, "regularized"),
]


class SpatialBlocks:
    def __init__(self, xy):
        self.xy = xy
        cells = np.floor(xy / BLOCK_M).astype("int32")
        self.origin = cells.min(axis=0)
        self.cells = cells - self.origin
        self.shape = tuple(self.cells.max(axis=0) + 3)
        self.keys = np.ravel_multi_index((self.cells + 1).T, self.shape)

    def buffered(self, training, validation_keys):
        flags = np.zeros(self.shape, bool)
        flags.flat[validation_keys] = True
        cells = self.cells[training]
        x, y = self.xy[training].T
        minimum = np.full(len(training), np.inf)
        for ix in (-1, 0, 1):
            for iy in (-1, 0, 1):
                near = flags[cells[:, 0] + ix + 1, cells[:, 1] + iy + 1]
                if not near.any():
                    continue
                xmin, ymin = ((cells[near] + self.origin + (ix, iy)) * BLOCK_M).T
                dx = np.maximum(np.maximum(xmin - x[near], x[near] - xmin - BLOCK_M), 0)
                dy = np.maximum(np.maximum(ymin - y[near], y[near] - ymin - BLOCK_M), 0)
                minimum[near] = np.minimum(minimum[near], dx * dx + dy * dy)
        return training[minimum >= GAP_M ** 2]

    def splits(self, population, evaluate, folds, repeats, seed):
        keys = self.keys[population]
        all_keys = np.unique(keys)
        if len(all_keys) < folds:
            raise ValueError(f"Only {len(all_keys)} geographic blocks are available for {folds} folds.")
        for repeat in range(repeats):
            order = np.random.default_rng(seed + repeat).permutation(all_keys)
            for index, held in enumerate(np.array_split(order, folds)):
                held_mask = np.isin(keys, held)
                valid = population[held_mask & evaluate[population]]
                train = self.buffered(population[~held_mask], held)
                if np.intersect1d(self.keys[train], self.keys[valid]).size:
                    raise AssertionError("A block appears on both sides of a split.")
                yield repeat, index, train, valid


def make_estimators(variant):
    regular = variant.tune in {"regularized", "natural"}
    out = []
    if variant.family == "rf":
        model = RandomForestClassifier(n_estimators=45, max_features=.55 if regular else "sqrt",
                                       max_depth=7 if regular else 14,
                                       min_samples_leaf=10 if regular else 3,
                                       n_jobs=1, random_state=SEED)
        out.append(Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                             ("model", model)]))
    if variant.family in {"logistic", "blend"}:
        model = LogisticRegression(C=.10 if regular else 1.0, max_iter=800, random_state=SEED)
        out.append(Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                             ("scale", StandardScaler()), ("model", model)]))
    if variant.family in {"hgb", "blend"}:
        model = HistGradientBoostingClassifier(max_iter=45 if regular else 65, learning_rate=.08,
                                               max_leaf_nodes=9 if regular else 19,
                                               min_samples_leaf=35 if regular else 20,
                                               l2_regularization=1.0 if regular else 0.0,
                                               early_stopping=False, random_state=SEED)
        out.append(Pipeline([("model", model)]))
    return out


def sample_training(labels, train, seed, natural):
    generator = np.random.default_rng(seed)
    pools = [train[labels[train] == label] for label in (0, 1)]
    if min(map(len, pools)) < 2:
        raise ValueError("A training split has fewer than two observations of either class.")
    samples = [generator.choice(pool, min(len(pool), cap), replace=False)
               for pool, cap in zip(pools, (5000, 1200))]
    selected = np.concatenate(samples)
    totals = [len(pool) for pool in pools] if natural else [1, 1]
    weights = np.concatenate([np.full(len(sample), total / len(sample))
                              for sample, total in zip(samples, totals)])
    return selected, weights / weights.mean()


def fit_variant(data, train, variant, seed):
    targets = getattr(data, variant.labels)
    retained, weights = sample_training(targets, train, seed, variant.tune == "natural")
    matrix = data.x[np.ix_(retained, variant.columns)]
    models = make_estimators(variant)
    for model in models:
        model.fit(matrix, targets[retained], model__sample_weight=weights)
    return models


def predict_variant(models, variant, data, valid):
    matrix = data.x[np.ix_(valid, variant.columns)]
    return np.mean([model.predict_proba(matrix)[:, 1] for model in models], axis=0)


def metrics(y, scores):
    # One descending ranking supports both threshold curves and the inspection cutoff.
    order = np.argsort(scores, kind="stable")[::-1]
    ordered = scores[order]
    labels = y[order]
    ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(labels) - 1]
    events = np.cumsum(labels, dtype="int64")[ends]
    positives = int(events[-1])
    both = 0 < positives < len(labels)
    roc = pr = None
    if both:
        false_positives = ends + 1 - events
        roc = float(np.trapezoid(np.r_[0, events / positives],
                                 np.r_[0, false_positives / (len(labels) - positives)]))
        pr = float(np.dot(np.diff(np.r_[0, events]), events / (ends + 1)) / positives)
    k = max(1, int(np.ceil(.05 * len(y))))
    cutoff = ordered[k - 1]
    above, tied = scores > cutoff, scores == cutoff
    captured = y[above].sum() + (k - above.sum()) * y[tied].mean()
    return {"roc_auc": roc, "pr_auc": pr, "precision_top_5pct": float(captured / k),
            "brier_score": float(np.mean((y - np.clip(scores, 0, 1)) ** 2)),
            "positive_rate": positives / len(y), "positives": positives, "n": len(y)}


def inner_splits(data, grid, population, seed):
    # A fixed 90 m subgrid is used only to score the model search on inner folds.
    evaluate = data.evaluate & (np.floor(data.xy / 30).astype("int32") % 3 == 0).all(axis=1)
    return grid.splits(population, evaluate, 3, 1, seed)


def selection_key(scores):
    area = [row["roc_auc"] for row in scores]
    return (float(np.mean(area) - .10 * np.std(area)),
            float(np.mean([row["pr_auc"] for row in scores])),
            float(np.mean([row["precision_top_5pct"] for row in scores])))


def choose(data, grid, population, seed, workers=1):
    splits = list(inner_splits(data, grid, population, seed))
    if any(not len(valid) or len(np.unique(data.endpoint[valid])) < 2 for _, _, _, valid in splits):
        raise ValueError("An inner validation fold lacks both classes.")

    def compare(candidate):
        scores = []
        for _, index, train, valid in splits:
            fitted = fit_variant(data, train, candidate, seed + index)
            scores.append(metrics(data.endpoint[valid], predict_variant(fitted, candidate, data, valid)))
        return candidate, selection_key(scores)

    if workers == 1:
        leaderboard = dict(compare(candidate) for candidate in TUNING)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            leaderboard = dict(executor.map(compare, TUNING))
    winners = {family: max((variant for variant in TUNING if variant.family == family),
                           key=leaderboard.get) for family in FAMILIES}
    winners["overall"] = max(TUNING, key=leaderboard.get)
    return winners, {candidate.name: score for candidate, score in leaderboard.items()}


def evaluate_fold(data, grid, fold):
    repeat, index, train, valid = fold
    fold_number = repeat * 5 + index + 1
    seed = SEED + fold_number
    if not len(valid) or len(np.unique(data.endpoint[valid])) < 2:
        raise ValueError(f"Development fold {fold_number} lacks both classes.")
    winners, tuning = choose(data, grid, train, seed)
    print(f"Fold {fold_number:02}/15 tuning completed.", flush=True)
    records, raw_scores = [], {}
    y = data.endpoint[valid]
    strict = data.persistent[valid] >= 0

    def add(name, candidate, scores):
        records.append({"variant": name, "chosen_variant": candidate, "repeat": repeat + 1, "fold": index + 1,
                        **metrics(y, scores), "train_population": len(train),
                        "known_persistent_eval": int(strict.sum()), "persistent_target_roc_auc":
                        (metrics(data.persistent[valid][strict], scores[strict])["roc_auc"] if strict.any() else None)})
    add("chance", "training_prevalence", np.full(len(valid), data.endpoint[train].mean()))
    distance = data.x[valid, NAMES.index("distance_to_2020_built_m")]
    add("worldcover_built_distance", "worldcover_built_distance", 1 - distance / 20_000)
    for name, candidate in [(v.name, v) for v in PREDECLARED] + [(f"nested_{k}", v) for k, v in winners.items()]:
        if candidate not in raw_scores:
            models = fit_variant(data, train, candidate, seed)
            raw_scores[candidate] = predict_variant(models, candidate, data, valid)
        add(name, candidate.name, raw_scores[candidate])

    # Calibration is diagnostic, using out-of-fold training predictions for the selected pipeline.
    candidate = winners["overall"]
    truth, inputs = [], []
    for _, inner_index, inner_train, inner_valid in inner_splits(data, grid, train, seed):
        member = fit_variant(data, inner_train, candidate, seed + inner_index)
        inputs.append(predict_variant(member, candidate, data, inner_valid))
        truth.append(data.endpoint[inner_valid])
    calibrator = LogisticRegression(C=1., random_state=SEED)
    calibrator.fit(np.concatenate(inputs)[:, None], np.concatenate(truth))
    calibrated = calibrator.predict_proba(raw_scores[candidate][:, None])[:, 1]
    add("nested_overall_calibration_trial", candidate.name, calibrated)
    selected = records[-2]
    print(f"Fold {fold_number:02}/15: {len(y):,} evaluation pixels, {y.sum():,} positives, "
          f"{candidate.name} AUC {selected['roc_auc']:.3f}", flush=True)
    return records, {"fold": fold_number, "inner_objectives": tuning,
                     "winners": {key: value.name for key, value in winners.items()},
                     "validation_blocks": sorted({tuple(map(int, cell)) for cell in
                                                  (grid.cells[valid] + grid.origin)})}


def write_json(path, content):
    path.write_text(json.dumps(content, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    summary = []
    for name in dict.fromkeys(row["variant"] for row in rows):
        results = [row for row in rows if row["variant"] == name]
        entry = {"variant": name, "scored_folds": sum(row["roc_auc"] is not None for row in results)}
        for metric in (*SCORES, "brier_score", "persistent_target_roc_auc"):
            values = [row[metric] for row in results if row[metric] is not None]
            entry[f"{metric}_mean"] = float(np.mean(values)) if values else None
            entry[f"{metric}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        summary.append(entry)
    return summary


def export_review(data, grid, archive, path):
    generator = np.random.default_rng(SEED)
    rows = []
    converter = Transformer.from_crs(archive.crs, "EPSG:4326", always_xy=True)
    for name, label in (("change", 1), ("stable", 0), ("uncertain", -1)):
        options = np.flatnonzero(data.evaluate & (data.persistent == label))
        blocks = generator.permutation(np.unique(grid.keys[options]))
        queues = [iter(generator.permutation(options[grid.keys[options] == b])) for b in blocks]
        added = 0
        while queues and added < 30:
            remaining = []
            for queue in queues:
                i = next(queue, None)
                if i is None:
                    continue
                remaining.append(queue)
                x, y = data.xy[i]
                lon, lat = converter.transform(x, y)
                row = {"point_id": f"R{len(rows) + 1:03}", "suggested_stratum": name, "latitude": lat,
                       "longitude": lon, "block_easting_index": int(x // BLOCK_M),
                       "block_northing_index": int(y // BLOCK_M), "reviewer_label": "", "reviewer_notes": ""}
                row.update({f"dynamic_world_{year}": int(value) for year, value in
                            zip(CHECK_YEARS, data.annual_classes[i])})
                rows.append(row)
                added += 1
                if added == 30:
                    break
            queues = remaining
    write_csv(path, rows)


def run(inputs, output, workers):
    output.mkdir(parents=True, exist_ok=False)
    archive = Archive(inputs)
    write_json(output / "design.json", {
        "seed": SEED, "block_m": BLOCK_M, "buffer_m": GAP_M, "development_repeats": 3,
        "development_folds_per_repeat": 5, "inner_folds": 3, "anchor_year": ANCHOR_YEAR,
        "endpoint_year": END_YEAR, "training_label_years": CHECK_YEARS,
        "holdout_northing_at_least": archive.holdout_y, "crs": str(archive.crs),
        "evaluation_spacing_m": 30, "inner_evaluation_spacing_m": 90, "min_final_roc_auc": GATE,
        "evaluation_target": "Known 2024 modal Dynamic World built among eligible 2022 modal Dynamic World trees.",
        "persistent_training_target": "Built in 2024, 2025, and 2026 for positives. "
                                      "No built label in four observed annual seasons for negatives.",
        "provenance": PROVENANCE, "predictor_names": NAMES,
        "tuning_candidates": [asdict(value) for value in TUNING],
    })
    print(f"Reserved pixels north of {archive.holdout_y:,} m with a {GAP_M:,} m gap.", flush=True)
    data = archive.cohort()
    grid = SpatialBlocks(data.xy)
    print(f"Development cohort: {len(data.x):,} eligible pixels across {len(np.unique(grid.keys))} blocks.", flush=True)
    export_review(data, grid, archive, output / "review_points.csv")
    eligible = np.arange(len(data.x))
    folds = list(grid.splits(eligible, data.evaluate, 5, 3, SEED))
    records, selections = [], []
    with threadpool_limits(limits=1):
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for rows, selection in executor.map(partial(evaluate_fold, data, grid), folds):
                records.extend(rows)
                selections.append(selection)
                write_csv(output / "development_folds.csv", records)
        output_summary = summarize(records)
        write_csv(output / "development_folds.csv", records)
        write_csv(output / "development_summary.csv", output_summary)
        write_json(output / "development_tuning.json", selections)

        winners, leaderboard = choose(data, grid, eligible, SEED + 100, workers)
        selected = winners["overall"]
        write_json(output / "locked_model.json", {"config": asdict(selected), "leaderboard": leaderboard})
        model = fit_variant(data, eligible, selected, SEED + 101)
        joblib.dump({"models": model, "variant": asdict(selected), "columns": selected.columns,
                     "features": [NAMES[i] for i in selected.columns]}, output / "selected_model.joblib")
        output.joinpath("holdout_evaluation_started").touch(exist_ok=False)
        print(f"Locked {selected.name}. Opening final holdout labels.", flush=True)
        holdout = archive.cohort(holdout=True)
        prob = predict_variant(model, selected, holdout, np.arange(len(holdout.x)))
        final = metrics(holdout.endpoint, prob)
        result = {"variant": selected.name, **final, "target_roc_auc": GATE,
                  "meets_minimum": final["roc_auc"] is not None and final["roc_auc"] >= GATE,
                  "pending_manual_validation": True,
                  "leakage_review_flag": bool(final["roc_auc"] is not None and final["roc_auc"] > .90 or
                                              any(row["roc_auc"] is not None and row["roc_auc"] > .90
                                                  for row in records))}
        write_json(output / "final_holdout.json", result)
        print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "data" / "bannerghatta_local")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "work" / datetime.now().strftime("tree-to-built-%Y%m%d-%H%M%S"))
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    options = parser.parse_args()
    run(options.inputs.resolve(), options.output.resolve(), options.workers)


if __name__ == "__main__":
    main()




