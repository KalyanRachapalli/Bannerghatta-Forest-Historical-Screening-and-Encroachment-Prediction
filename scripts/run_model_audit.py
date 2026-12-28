"""Read-only model QA, apart from new audit outputs and optional pipeline reruns."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from scipy.ndimage import label
from scipy.spatial import cKDTree
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, precision_recall_curve, roc_curve

matplotlib.use("Agg")
from matplotlib import pyplot as plt

import ml_model as ml
from screening import load_screening_artifacts

ARCHIVE = ROOT / "data/bannerghatta_local/real_2021_2026"
BUNDLE = ROOT / "work/perf-gee-warm-after/input"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def clean(value):
    """Limit emitted metadata to scientific values; omit source paths and credentials."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()
                if not re.search(r"token|secret|credential|project_id|input_hashes|(?:^|_)path(?:s)?$", str(k), re.I)}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def run_command(args, log, timeout=1200):
    """Run first-party diagnostics and preserve output with secret patterns removed."""
    env = {**os.environ, "SLACK_ENABLED": "0", "PYTHONWARNINGS": "default"}
    for key in ("FIRMS_MAP_KEY", "SLACK_BOT_TOKEN"):
        env.pop(key, None)
    try:
        process = subprocess.run([sys.executable, "-B", *map(str, args)], cwd=ROOT, env=env,
                                 capture_output=True, timeout=timeout, encoding="utf-8",
                                 errors="replace", check=False)
        contents, code = process.stdout + process.stderr, process.returncode
    except subprocess.TimeoutExpired as exc:
        contents = (exc.stdout or b"").decode("utf-8", "replace") + "\nAudit process timed out."
        code = 124
    for name, value in env.items():
        if value and len(value) >= 8 and re.search(r"token|secret|password|api_key", name, re.I):
            contents = contents.replace(value, "[redacted]")
    contents = re.sub(r"(?i)([?&](?:key|token)=)[^&\s'\"]+", r"\1[redacted]", contents)
    log.write_text(contents, encoding="utf-8")
    return code


def run_pipelines(out):
    results = {}
    jobs = {
        "pytest": ["-m", "pytest", "-q", "-rs"],
        "synthetic": ["verify_pipeline.py", "--scale", 20, "--forecast", "--output", out / "synthetic"],
    }
    if BUNDLE.is_dir():
        expression = (
            "from pathlib import Path; from config import PipelineSettings; "
            "from core.pipeline import RunSettings,run_pipeline; "
            f"run_pipeline(RunSettings(PipelineSettings(scale_meters=20), Path({str(out / 'precomputed')!r}), "
            f"mode='precomputed', precomputed_directory=Path({str(BUNDLE)!r}), "
            "past_date='2023-12-05',current_date='2026-12-04'))"
        )
        jobs["precomputed"] = ["-c", expression]
    if ARCHIVE.is_dir():
        jobs["paired"] = ["forecast_pipeline.py", "--mode", "local", "--data-dir", ARCHIVE,
                          "--output", out / "paired", "--fast"]
        jobs["annual-screen"] = ["forecast_pipeline.py", "--mode", "local", "--data-dir", ARCHIVE,
                                "--screen", "--output", out / "annual-screen"]
    if os.getenv("GEE_PROJECT_ID"):
        jobs["gee-smoke"] = ["scripts/smoke_gee.py", "--small-aoi", "--output", out / "gee-retry"]
        jobs["live"] = ["verify_pipeline.py", "--mode", "live", "--scale", 20, "--timeout-seconds", 1100,
                        "--past-date", "2023-12-05", "--current-date", "2026-12-04", "--output", out / "live"]
    for name, command in jobs.items():
        results[name] = run_command(command, out / f"{name}.log")
        print(f"{name}: exit {results[name]}", flush=True)
    for label, inputs, output in (
        ("synthetic", out / "synthetic/forecast_3yr/inputs",
         out / "synthetic/forecast_3yr/model/forecast_backtest.json"),
        ("paired", ARCHIVE, out / "paired/model/forecast_backtest.json"),
    ):
        if inputs.is_dir() and output.parent.is_dir():
            key = f"backtest-{label}"
            results[key] = run_command(["forecast_backtest.py", "--inputs", inputs, "--output", output,
                                        "--samples", 600], out / f"{key}.log")
            print(f"{key}: exit {results[key]}", flush=True)
    studies = ["forecast_pipeline.py", "--mode", "synthetic", "--output", out / "forecast-studies",
               "--samples", 600, "--select-trees", 50, "--n-jobs", 2, "--ensemble", "--temporal-cv",
               "--tuned-hgb", "--calibration-study", "--feature-study", "--toa-study", "--label-study",
               "--extra-features", "--refit-final", "--cross-cohort-spacing", "--wide-search"]
    results["forecast-studies"] = run_command(studies, out / "forecast-studies.log")
    return results


def raster_stats(path, ref=None, bounds_by_band=None):
    with rasterio.open(path) as ds:
        grid = (ds.height, ds.width, ds.crs.to_string() if ds.crs else None, tuple(ds.transform)[:6])
        bands = []
        for i in ds.indexes:
            raw = ds.read(i, masked=True)
            valid = raw.compressed()
            finite = valid[np.isfinite(valid)]
            row = {"name": ds.descriptions[i - 1], "nan": int(np.isnan(raw.data).sum()),
                   "inf": int(np.isinf(raw.data).sum()), "masked": int(np.ma.getmaskarray(raw).sum()),
                   "unmasked_nonfinite": int(valid.size - finite.size),
                   "min": float(finite.min()) if finite.size else None,
                   "max": float(finite.max()) if finite.size else None}
            spectral = (ds.descriptions[i - 1] or "").lower()
            interval = (bounds_by_band or {}).get(i)
            if interval is None and spectral in {"b2", "b3", "b4", "b8", "b11", "b12", "red", "nir", "swir1", "swir2", "blue"}:
                interval = (0, 1)
            if interval is not None:
                lo, hi = interval
                row["range_violations"] = int(np.count_nonzero((finite < lo) | (finite > hi)))
            bands.append(row)
        return {"grid": grid, "matches_reference": ref is None or ref == grid, "bands": bands}


def history_checks(run, input_dir):
    results = {}
    stack = input_dir / "aoi_stack.tif"
    results["rasters"] = {stack.name: raster_stats(stack, bounds_by_band={i: (0, 1) for i in range(1, 7)})}
    grid = results["rasters"][stack.name]["grid"]
    paths = (set(input_dir.glob("*.tif")) | set(input_dir.glob("annual_composites/*.tif"))
             | set(run.glob("model/*.tif")) | set(run.glob("cause_evidence/*.tif")))
    for path in sorted(paths - {stack}):
        results["rasters"][path.relative_to(run if path.is_relative_to(run) else input_dir).as_posix()] = raster_stats(path, grid)
    masks = load_screening_artifacts(stack, run / "screening")
    quality = input_dir / "data_quality.tif"
    if quality.exists():
        with rasterio.open(quality) as ds:
            low_bands = ds.read([2, 5], masked=True)
            low = np.any(low_bands.filled(0) == 1, axis=0)
        if low.shape == masks.valid_mask.shape:
            results["low_mask"] = {"count": int(low.sum()), "valid": int((low & masks.valid_mask).sum()),
                                   "patch": int((low & (masks.vegetation_loss_mask | masks.new_built_up_mask)).sum())}
    if "low_mask" not in results:
        low = None
    results["indices"] = {}
    for name in ("ndvi_past", "ndvi_present", "ndbi_past", "ndbi_present", "dndvi", "dndbi"):
        arr = getattr(masks, name)
        finite = arr[np.isfinite(arr)]
        bound = 2 if name.startswith("d") else 1
        results["indices"][name] = {"nan": int(np.isnan(arr).sum()), "inf": int(np.isinf(arr).sum()),
                                     "out_of_range": int((np.abs(finite) > bound).sum())}
    results["patches"] = {}
    pixel_area = abs(masks.transform.a * masks.transform.e) / 10000
    for name, mask in (("vegetation_loss", masks.vegetation_loss_mask), ("new_built_up", masks.new_built_up_mask)):
        features = gpd.read_file(run / "screening" / f"{name}.geojson")
        results["patches"][name] = {
            "pixels": int(mask.sum()), "area_ha": float(mask.sum() * pixel_area),
            "components_4": label(mask)[1], "components_8": label(mask, np.ones((3, 3)))[1],
            "export_count": len(features), "export_area_ha": float(features.to_crs(32643).area.sum() / 10000),
            "export_attribute_area_ha": float(features["area_ha"].sum()) if "area_ha" in features else None,
        }
    config = read(run / "run_config.json")
    results["dates"] = config.get("actual_comparison_dates")
    results["windows"] = config.get("actual_composite_windows_used")
    dates, windows = results["dates"] or {}, results["windows"] or {}
    results["date_ordered"] = dates.get("first", "") < dates.get("second", "")
    results["overlapping_windows"] = [
        [a, b] for a in windows.get("first_date", []) for b in windows.get("second_date", [])
        if {"start_inclusive", "end_inclusive"} <= a.keys() and {"start_inclusive", "end_inclusive"} <= b.keys()
        and max(a["start_inclusive"], b["start_inclusive"]) <= min(a["end_inclusive"], b["end_inclusive"])
    ]
    return results, masks, low


def spatial_checks(run, input_dir, masks, low, out):
    metrics = read(run / "model/model_metrics.json")
    metadata = read(run / "model/model_artifact_metadata.json")
    params = metadata["training_parameters"]
    config = read(run / "run_config.json")
    t0 = config["actual_comparison_dates"]["first"]
    stack = input_dir / "aoi_stack.tif"
    drivers = ml.build_driver_stack(stack, input_dir / "osm_roads.geojson", masks,
                                    boundaries_path=input_dir / "aoi_boundaries.geojson", feature_t0=t0)
    pos = masks.vegetation_loss_mask | masks.new_built_up_mask
    size = abs(drivers.transform.a)
    valid = masks.valid_mask & drivers.valid_mask & np.isfinite(masks.ndvi_past) & np.isfinite(masks.dndvi)
    neg = valid & ~pos & (masks.ndvi_past >= .4) & (masks.dndvi > -.05)
    if not neg.any():
        neg = valid & ~pos & (masks.ndvi_past >= .3) & (masks.dndvi > -.10)
    separated = neg & (ml._distance_to(pos, size) >= 100)
    labels = np.full(pos.shape, 255, dtype="uint8")
    labels[separated if separated.any() else neg] = 0
    labels[pos & drivers.valid_mask] = 1
    design = metrics["spatial_validation_design"]
    block = design["block_size_m"]
    gap = design["buffer_gap_m"]

    def probe(seed):
        rows, cols, y = ml._balanced_samples(labels, drivers.valid_mask & (labels != 255),
                                             drivers.transform, config.get("samples", 5000), block,
                                             ml.MAX_SAMPLES_PER_BLOCK_FRACTION, seed)
        x = drivers.data[:, rows, cols].T
        xy = np.asarray(rasterio.transform.xy(drivers.transform, rows, cols)).T
        groups = ml._block_groups(rows, cols, drivers.transform, block)
        possible = np.unique(groups)
        count = min(max(ml.MIN_HOLDOUT_BLOCKS, int(np.ceil(len(possible) * .2))), max(1, len(possible) - 2))
        order = np.random.default_rng(seed).permutation(possible)
        for i in range(count, len(order) + 1):
            test = np.flatnonzero(np.isin(groups, order[:i]))
            if len(np.unique(y[test])) == 2:
                break
        train = np.flatnonzero(~np.isin(groups, order[:i]))
        purged = ml._purge_nearby_training(train, test, xy, gap)
        if purged.size and len(np.unique(y[purged])) == 2:
            train = purged
        estimator = RandomForestClassifier(**{**params, "random_state": seed})
        p = estimator.fit(x[train], y[train]).predict_proba(x[test])[:, 1]
        scores = ml._scores(y[test], p)
        estimator.fit(x, y)
        px = np.flatnonzero(drivers.valid_mask)[::10]
        feature_map = drivers.data.reshape(len(drivers.names), -1)[:, px].T
        map_scores = estimator.predict_proba(feature_map)[:, 1]
        cutoff = np.quantile(map_scores, .9)
        rank_set = set(px[map_scores >= cutoff])
        distances = cKDTree(xy[train]).query(xy[test])[0]
        details = {"seed": seed, "scores": scores, "brier": brier_score_loss(y[test], p),
                   "importance": dict(zip(drivers.names, estimator.feature_importances_, strict=True)),
                   "sample_count": len(y), "positives": int(y.sum()),
                   "duplicate_coordinates": int(len(y) - np.unique(xy, axis=0).shape[0]),
                   "nearest_sample_m": float(cKDTree(xy).query(xy, k=2)[0][:, 1].min()),
                   "duplicate_feature_vectors": int(len(y) - np.unique(x, axis=0).shape[0]),
                   "sample_low_mask": int(low[rows, cols].sum()) if low is not None else None,
                   "sample_sha256": hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
                   "min_train_holdout_distance_m": float(distances.min()),
                   "train_holdout_block_overlap": len(set(groups[train]) & set(groups[test])),
                   "constant_features": [n for n, col in zip(drivers.names, x.T, strict=True) if np.ptp(col) == 0],
                   "near_constant_features": [n for n, col in zip(drivers.names, x.T, strict=True)
                                              if np.unique(col, return_counts=True)[1].max() / len(col) >= .99],
                   "range_by_feature": {n: [float(col.min()), float(col.max())]
                                        for n, col in zip(drivers.names, x.T, strict=True)}}
        return details, rank_set, y[test], p, x, px, map_scores, (train, test, y, xy, groups)

    primary, primary_rank, y, p, x, px, map_scores, (train, _, labels_1d, coordinates, groups) = probe(42)
    seeds = [primary]
    for seed in (43, 44, 45, 46):
        row, rank, *_ = probe(seed)
        row["top_area_jaccard_vs_42"] = len(rank & primary_rank) / len(rank | primary_rank)
        seeds.append(row)
    repeat, repeat_rank, _, repeat_p, *_ = probe(42)
    fold_checks = []
    names = drivers.names
    filtered = [j for j, name in enumerate(names) if name not in {"ndvi_baseline", "ndbi_baseline"}]
    unique_groups = np.unique(groups[train])
    for iteration in range(3):
        shuffled = np.random.default_rng(42 + iteration).permutation(unique_groups)
        for held in np.array_split(shuffled, min(5, len(shuffled))):
            validation = train[np.isin(groups[train], held)]
            fitting = ml._purge_nearby_training(train[~np.isin(groups[train], held)],
                                               validation, coordinates, gap)
            if any(len(np.unique(labels_1d[subset])) < 2 for subset in (fitting, validation)):
                continue
            options = dict(n_estimators=100, max_depth=10, min_samples_leaf=2,
                           random_state=42 + len(fold_checks), n_jobs=1, class_weight="balanced")
            row = {}
            for name, columns in (("all", list(range(x.shape[1]))), ("without_prior_indices", filtered)):
                model = RandomForestClassifier(**options).fit(x[fitting][:, columns], labels_1d[fitting])
                score = model.predict_proba(x[validation][:, columns])[:, 1]
                row[name] = {"auc": ml._scores(labels_1d[validation], score)["roc_auc"],
                             "brier": brier_score_loss(labels_1d[validation], score)}
            row["nearest_m"] = float(cKDTree(coordinates[fitting]).query(coordinates[validation])[0].min())
            fold_checks.append(row)
    with rasterio.open(run / "model/change_susceptibility.tif") as ds:
        ranks = ds.read(1, masked=True)
    saved_rank = ranks.data.ravel()[px]
    order = np.argsort(map_scores)
    valid_ranks = ranks.compressed()
    evidence = {
        "reproduced_sample_hash": primary["sample_sha256"] == metrics["training_data_sha256"],
        "seed_deterministic": repeat["sample_sha256"] == primary["sample_sha256"]
                              and np.array_equal(p, repeat_p) and primary_rank == repeat_rank,
        "seeds_fixed_hyperparameters": seeds,
        "auc_seed_variance": float(np.var([s["scores"]["roc_auc"] for s in seeds])),
        "importance_sd": {n: float(np.std([s["importance"][n] for s in seeds])) for n in drivers.names},
        "rank": {"inversions": int((np.diff(saved_rank[order]) < 0).sum()),
                 "ties_with_different_rank": int(((np.diff(map_scores[order]) == 0) &
                                                 (np.diff(saved_rank[order]) != 0)).sum()),
                 "share_below_90": float(np.mean(valid_ranks < 90)),
                 "valid_mask_mismatch": int(np.count_nonzero(~np.ma.getmaskarray(ranks) != drivers.valid_mask))},
        "correlation_names": drivers.names, "pearson": np.corrcoef(x.T).tolist(),
        "matched_folds": fold_checks,
    }
    plots(y, p, seeds, read(run / "model/feature_importance.json"), out)
    return evidence


def plots(y, p, seeds, importance, out):
    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    observed, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
    for filename, x, z, xlab, ylab in (
        ("roc", fpr, tpr, "False positive rate", "True positive rate"),
        ("precision_recall", recall, precision, "Recall", "Precision"),
        ("calibration", mean, observed, "Mean raw score", "Screening label fraction"),
        ("seed_variance", [s["seed"] for s in seeds], [s["scores"]["roc_auc"] for s in seeds], "Seed", "ROC AUC"),
    ):
        fig, ax = plt.subplots()
        ax.plot(x, z, ".-", color="#176556")
        if filename in {"roc", "calibration"}:
            ax.plot([0, 1], [0, 1], "--", color="gray")
        elif filename == "precision_recall":
            ax.axhline(np.mean(y), linestyle="--", color="gray")
        elif filename == "seed_variance":
            ax.axhline(.5, linestyle="--", color="gray")
        ax.set(xlabel=xlab, ylabel=ylab, title="Saved real inputs, geographic holdout\nScreening rule labels")
        fig.savefig(out / f"{filename}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    if isinstance(importance, list):
        pairs = [(r["driver"], r["permutation_importance"]) for r in importance if r.get("permutation_importance") is not None]
        fig, ax = plt.subplots()
        ax.barh([pair[0] for pair in pairs], [pair[1] for pair in pairs], color="#176556")
        ax.set(xlabel="Change in holdout ROC AUC after permutation", title="Historical forest feature importance")
        fig.savefig(out / "feature_importance.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def flicker(archive):
    """Measure unstable Dynamic World labels, without classifying them as errors."""
    with ExitStack() as context:
        layers = [context.enter_context(rasterio.open(archive / f"dynamic_world_{year}.tif"))
                  for year in range(2021, 2027)]
        bands = [layer.descriptions.index("label") + 1 for layer in layers]
        if any((layer.transform, layer.crs, layer.shape) !=
               (layers[0].transform, layers[0].crs, layers[0].shape) for layer in layers):
            raise ValueError("Dynamic World grids differ")
        counts = Counter()
        from forecast_data import BUILT, TREE

        for _, window in layers[0].block_windows(1):
            y = np.stack([ds.read(i, window=window, masked=True).astype("float32").filled(-1)
                          for ds, i in zip(layers, bands, strict=True)])
            known = np.all(np.isin(y, range(9)), axis=0)
            conversion = (y[0] == TREE) & (y[-1] == BUILT)
            built = y == BUILT
            counts["endpoint_conversions"] += int(conversion.sum())
            counts["fully_observed_conversions"] += int((known & conversion).sum())
            counts["first_built_in_2026"] += int((known & conversion & ~built[:-1].any(axis=0)).sum())
            counts["built_then_reverted_before_2026"] += int(
                (known & conversion & (built[1:-1] & ~built[2:]).any(axis=0)).sum())
            counts["built_in_2025_and_2026"] += int((known & conversion & built[-2]).sum())
        return dict(counts)


def forecast_baselines(run):
    from forecast_data import validate_inputs
    from forecast_features import FEATURES, TEST, anchor_predictors, labeled_outcomes
    from forecast_model import model_metrics

    root = run / "inputs"
    _, profile, inside, geometry, _, _ = validate_inputs(root)
    targets, distance_scores = [], []
    for start, end in TEST:
        features, _, pixels, _, _ = anchor_predictors(root, start, profile, inside, geometry)
        observed, labels, _ = labeled_outcomes(root, end, pixels)
        targets.append(labels[observed])
        distance_scores.append(-features[observed, FEATURES.index("d_built")])
    y = np.concatenate(targets)
    # Monotone mapping preserves ranking. Distance has no probability interpretation.
    scores = np.concatenate(distance_scores)
    distance = (scores - scores.min()) / max(float(np.ptp(scores)), 1.)
    result = {"no_change": model_metrics(y, np.zeros(len(y))),
              "proximity_to_built": model_metrics(y, distance)}
    result["proximity_to_built"].pop("brier_score", None)
    return result


def export_checks(run, kind, out):
    """Open generated downloads and existing vector/table exports."""
    import pandas as pd
    from forecast_exports import export_zones
    from field_exports import forecast_study_boundary, patrol_brief_pdf, study_boundary, zones_to_gpx, zones_to_kml
    from model_reporting import WEAK_RANK_WARNING
    from shapely.geometry import Point

    checks = {}
    for ext in ("geojson", "csv"):
        for path in sorted(run.rglob(f"*.{ext}")):
            if any(part in {"input", "inputs", "isolated-cache"} for part in path.relative_to(run).parts):
                continue
            key = path.relative_to(run).as_posix()
            try:
                if ext == "geojson":
                    frame = gpd.read_file(path)
                    checks[key] = {"rows": len(frame), "invalid_geometries": int((~frame.is_valid).sum()),
                                   "crs": str(frame.crs)}
                else:
                    checks[key] = {"rows": len(pd.read_csv(path, comment="#"))}
            except Exception as exc:
                checks[key] = {"error": f"{type(exc).__name__}: {exc}"}
    if kind == "forecast":
        zones = gpd.read_file(run / "forecast_patrol_zones.geojson")
        zones = zones[zones["tier"] == "High Risk"].head(20)
        manifest = read(run / "forecast_manifest.json")
        boundary = forecast_study_boundary(run, manifest)
        blobs = {ext: export_zones(zones, manifest["provenance"], ext.upper(), manifest["inference"],
                                  disclaimer=manifest["disclaimer"], boundary=boundary) for ext in ("kml", "gpx", "pdf")}
    else:
        zones = gpd.read_file(run / "model/high_susceptibility_zones.geojson")
        zones = zones.sort_values("mean_rank", ascending=False)
        boundary = study_boundary(BUNDLE / "aoi_boundaries.geojson")
        blobs = {"kml": zones_to_kml(zones, boundary=boundary), "gpx": zones_to_gpx(zones),
                 "pdf": patrol_brief_pdf(zones, metrics=read(run / "model/model_metrics.json"))}
    for ext, payload in blobs.items():
        (out / f"{kind}_patrol.{ext}").write_bytes(payload)
        if ext == "pdf":
            if importlib.util.find_spec("pypdf"):
                from pypdf import PdfReader
                pdf = PdfReader(BytesIO(payload))
                normalized = " ".join(" ".join(page.extract_text() for page in pdf.pages).split())
                rendered = ([
                    f"{row.priority}. {row.tier} | rank {row.mean_rank:.1f} | "
                    f"3-year probability {row.mean_probability:.2%} | tree variance {row.mean_uncertainty:.4f}"
                    for row in zones.head(10).itertuples()
                ] if kind == "forecast" else [
                    f"{i}. Rank {row.mean_rank:.1f} · {row.area_ha:.2f} ha"
                    for i, row in enumerate(zones.head(10).itertuples(), 1)
                ])
                checks[ext] = {"pages": len(pdf.pages), "expected_rows": len(rendered),
                               "matched_score_rows": sum(row in normalized for row in rendered),
                               "weak_rank_warning": WEAK_RANK_WARNING in normalized}
            else:
                checks[ext] = {"header_valid": payload.startswith(b"%PDF-"), "parsed": False}
            continue
        xml = ElementTree.fromstring(payload)
        if ext == "gpx":
            points = [Point(float(node.attrib["lon"]), float(node.attrib["lat"]))
                      for node in xml.findall(".//{*}wpt")]
        else:
            points = []
            for node in xml.findall(".//{*}coordinates"):
                for vertex in (node.text or "").split():
                    lon, lat, *_ = map(float, vertex.split(","))
                    points.append(Point(lon, lat))
        outside = [p for p in points if not boundary.buffer(1e-5).covers(p)]
        outside_m = gpd.GeoSeries(outside, crs=4326).to_crs(32643).distance(
            gpd.GeoSeries([boundary], crs=4326).to_crs(32643).iloc[0]) if outside else []
        checks[ext] = {"coordinates": len(points), "outside_study_geometry": len(outside),
                       "max_outside_m": float(max(outside_m, default=0)),
                       "outside_wgs84": sum(not (-180 <= p.x <= 180 and -90 <= p.y <= 90) for p in points)}
    return checks


def edge_cases(out):
    from esz_boundary import validate_esz_geojson
    from forecast_model import model_metrics
    from screening import run_screening
    from shapely.geometry import Polygon, box

    results = {}
    transform = rasterio.transform.from_origin(762550, 1426220, 20, 20)
    for case, initial in {"masked": [-9999] * 6, "no_change": [.1, .5, .2] * 2}.items():
        path = out / f"{case}.tif"
        with rasterio.open(path, "w", driver="GTiff", count=6, height=12, width=12,
                           dtype="float32", crs="EPSG:32643", transform=transform, nodata=-9999) as ds:
            ds.write(np.broadcast_to(np.array(initial, dtype="float32")[:, None, None], (6, 12, 12)))
        result = run_screening(path)
        results[case] = {"valid": int(result.valid_mask.sum()),
                         "patches": len(result.vegetation_loss) + len(result.new_built_up)}
        drivers = ml.DriverStack(np.ones((1, 12, 12)), ["constant"], result.valid_mask,
                                 transform, result.crs)
        try:
            ml.train_spatial_model(drivers, result, total_samples=4, block_size=100)
            results[case]["training"] = "Unexpected success"
        except ValueError as exc:
            results[case]["training"] = str(exc)
    park = gpd.GeoDataFrame(geometry=[box(760000, 1400000, 761000, 1401000)], crs=32643)
    bowtie = Polygon([(77.5, 12.5), (77.6, 12.6), (77.5, 12.6), (77.6, 12.5)])
    wrong_crs = box(760000, 1400000, 780000, 1420000)
    for case, geom in (("empty_esz", None), ("invalid_esz", bowtie), ("mislabeled_esz", wrong_crs)):
        path = out / f"{case}.geojson"
        gpd.GeoDataFrame(geometry=[] if geom is None else [geom], crs=4326).to_file(path)
        try:
            validate_esz_geojson(path, park)
            results[case] = "Unexpected success"
        except ValueError as exc:
            results[case] = str(exc)
    results["single_class_forecast_metric"] = model_metrics(np.array([0, 0]), np.array([0., .5]))
    from core.ingest import load_inputs
    from config import PipelineSettings
    try:
        load_inputs("precomputed", out, PipelineSettings(), None, None,
                    precomputed_directory=out / "missing_real_inputs")
        results["missing_real_inputs"] = "Unexpected success"
    except (ValueError, OSError) as exc:
        results["missing_real_inputs"] = f"{type(exc).__name__}: {exc}"
    from datetime import date
    from unittest.mock import patch
    import importlib
    pipeline = importlib.import_module("core.pipeline")
    for case, second in (("reversed_dates", "2021-01-01"), ("equal_dates", "2022-01-01")):
        # Stop at the ingest boundary to determine if orchestration rejects invalid dates.
        with patch.object(pipeline, "load_inputs", side_effect=RuntimeError("reached ingest")):
            try:
                pipeline._execute_pipeline(pipeline.RunSettings(PipelineSettings(), out / "date_probe",
                                                                 past_date=date(2022, 1, 1).isoformat(),
                                                                 current_date=second))
            except (RuntimeError, ValueError) as exc:
                results[case] = str(exc)
    return results


def collect(out):
    result = {"environment": {"python": sys.version, "os": platform.platform(),
                              "torch": importlib.util.find_spec("torch") is not None,
                              "pip_check": run_command(["-m", "pip", "check"], out / "pip-check.log")}}
    # Normal freeze pins versions. Exclude direct URL requirements, which can contain credentials.
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], encoding="utf-8")
    (out / "pip-freeze.txt").write_text(
        "\n".join(line for line in freeze.splitlines() if re.fullmatch(r"[\w.-]+==[\w.!+-]+", line)) + "\n",
        encoding="utf-8")
    def check(name, callback):
        print(f"Auditing {name}", flush=True)
        try:
            result[name] = callback()
        except Exception as exc:
            result[name] = {"audit_error": f"{type(exc).__name__}: {exc}"}
            print(result[name]["audit_error"], flush=True)

    timings = {}
    for folder in ("synthetic", "synthetic/forecast_3yr", "precomputed", "paired", "gee-retry", "live", "forecast-studies"):
        timings[folder] = {p.name: read(p) for p in (out / folder).glob("stage_timings.json")}
    result["timings"] = timings
    for name, inp in (("precomputed", BUNDLE), ("synthetic", out / "synthetic/input"), ("live", out / "live/input")):
        run = out / name
        if not (run / "run_config.json").is_file():
            continue
        check(name + "_metrics", lambda: read(run / "model/model_metrics.json"))
        def historical():
            details, _, _ = history_checks(run, inp)
            return details
        check(name + "_quality", historical)
        if name == "precomputed":
            def diagnostic():
                sampled = load_screening_artifacts(inp / "aoi_stack.tif", run / "screening")
                with rasterio.open(inp / "data_quality.tif") as ds:
                    low = np.any(ds.read([2, 5], masked=True).filled(0) == 1, axis=0)
                return spatial_checks(run, inp, sampled, low, out)
            check("spatial_diagnostics", diagnostic)
            check("historical_exports", lambda: export_checks(run, "historical", out))
    for name, path in (("synthetic_forecast", out / "synthetic/forecast_3yr"), ("paired", out / "paired"),
                       ("forecast_studies", out / "forecast-studies")):
        def forecast():
            manifest = read(path / "forecast_manifest.json")
            evaluation = read(path / "model/forecast_evaluation.json")
            actual = {}
            for file in path.glob("forecast*.tif"):
                actual[file.name] = raster_stats(file, bounds_by_band={1: (0, .25)} if "uncertainty" in file.name
                                                else {1: (0, 1), 2: (0, 100)})
            return {"manifest": manifest, "evaluation": evaluation, "rasters": actual,
                    "artifact_hash_mismatch": [name for name, digest in manifest["artifacts"].items()
                                               if not (path / name).is_file() or hashlib.file_digest(
                                                   BytesIO((path / name).read_bytes()), "sha256").hexdigest() != digest]}
        if (path / "forecast_manifest.json").is_file():
            check(name, forecast)
            if name == "paired":
                check("forecast_exports", lambda: export_checks(path, "forecast", out))
            elif name == "synthetic_forecast":
                check("synthetic_forecast_baselines", lambda: forecast_baselines(path))
            if (path / "model/forecast_backtest.json").is_file():
                check(name + "_backtest", lambda: read(path / "model/forecast_backtest.json"))
    check("dynamic_world_stability", lambda: flicker(ARCHIVE))
    def annual_screen():
        path = out / "annual-screen"
        summary = read(path / "period_summary.json")
        grid = raster_stats(path / "historical_change.tif",
                            bounds_by_band={1: (-1, 1), 2: (-1, 1), 3: (-2, 2), 4: (-2, 2), 5: (0, 1)})
        with rasterio.open(path / "historical_change.tif") as ds:
            mask = ds.read(5, masked=True)
            positives = int((mask.compressed() == 1).sum())
            observed = int(mask.count())
        polygons = gpd.read_file(path / "forest_to_built.geojson")
        return {"summary": summary, "raster": grid, "positive_pixels": positives, "observed_pixels": observed,
                "vector_count": len(polygons), "vector_area_ha": float(polygons.to_crs(32643).area.sum() / 10000)}
    if (out / "annual-screen/period_summary.json").exists():
        check("annual_screen", annual_screen)
    def archive_requirements():
        from forecast_data import annual_path, validate_inputs, YEARS
        missing = [year for year in YEARS if not annual_path(ARCHIVE, year).is_file()]
        try:
            validate_inputs(ARCHIVE)
        except (ValueError, OSError) as exc:
            return {"missing_years_in_2021_2026_archive": missing, "validation_error": str(exc)}
        return {"missing_years_in_2021_2026_archive": missing}
    check("full_real_forecast_input", archive_requirements)
    check("edge_cases", lambda: edge_cases(out))
    result["logs"] = sorted(path.name for path in out.glob("*.log"))
    result["numeric_log_warnings"] = {
        path.name: [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
                    if re.search(r"RuntimeWarning|ConvergenceWarning|FutureWarning|DeprecationWarning|divide by zero", line)]
        for path in out.glob("*.log")
    }
    result["test_summaries"] = {
        path.name: re.findall(r"(?m)^(?:=+\s*)?(\d+ (?:passed|failed|skipped)[^\r\n]*?)\s*(?:=+)?$",
                              path.read_text(encoding="utf-8"))
        for path in out.glob("pytest*.log")
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "work" / ("model-audit-" + datetime.now().strftime("%Y%m%d-%H%M%S")))
    parser.add_argument("--collect-only", action="store_true", help="Inspect runs already stored under --output.")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=args.collect_only)
    executions = {} if args.collect_only else run_pipelines(out)
    result = collect(out)
    result["execution_exit_codes"] = executions
    (out / "audit_results.json").write_text(json.dumps(clean(result), allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
