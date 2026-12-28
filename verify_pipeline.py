"""Command-line verification runner for offline synthetic or live Earth Engine mode."""
from __future__ import annotations

import argparse
import faulthandler
import json
import logging
import os
import tempfile
import threading
from datetime import date
from pathlib import Path
from typing import Any

from config import CACHE_DIR, PAST_START, PRESENT_START, PipelineSettings
from core import RunSettings, run_pipeline
from gee_pipeline import EarthEngineSetupError

LOGGER = logging.getLogger("verify_pipeline")


def _area(frame: Any) -> float:
    """Sum projected hectare areas, returning zero for an empty layer."""
    return float(frame["area_ha"].sum()) if not frame.empty else 0.0


def main() -> int:
    """Run all local pipeline stages and print a compact verification summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "live"), default="synthetic", help="Use offline demo data (default) or live Earth Engine data.")
    parser.add_argument("--timeout-seconds", type=int, default=600, help="Hard limit for this run (default: 600 s).")
    parser.add_argument("--reuse-live-input", action="store_true", help="For live mode, reuse a completed Earth Engine bundle already under OUTPUT/input instead of downloading it again.")
    parser.add_argument("--scale", type=int, default=20, choices=(10, 20, 30), help="Raster pixel size in meters (default: 20).")
    parser.add_argument("--output", type=Path, default=None, help="Output directory (default: a timestamped folder under CACHE_DIR/verification).")
    parser.add_argument("--samples", type=int, choices=(5_000, 10_000, 15_000, 20_000), default=5_000,
                        help="Balanced, spatially thinned sample target (default: 5,000; choices: 5k–20k).")
    parser.add_argument("--exclude-osm-roads", action="store_true", help="Exclude current OSM road distance from the spatial model.")
    parser.add_argument("--past-date", default=PAST_START, help="First comparison date (default: configured baseline date).")
    parser.add_argument("--current-date", default=PRESENT_START, help="Second comparison date (default: configured comparison date).")
    parser.add_argument("--same-season", action="store_true", help="Align the second composite to the first date's month and day.")
    parser.add_argument("--robust-mad", action="store_true", help="Use exploratory per-run median/MAD thresholds instead of fixed thresholds.")
    parser.add_argument("--forecast", action="store_true",
                        help="Also verify Part 2 in an isolated subfolder (synthetic mode only).")
    args = parser.parse_args()
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive.")
    if args.forecast and args.mode != "synthetic":
        parser.error("Use forecast_pipeline.py for live or precomputed Part 2 execution.")
    faulthandler.dump_traceback_later(120, repeat=True)
    def stop_overrun():
        print(f"Pipeline exceeded the {args.timeout_seconds}s limit. See run_timings.json for the last heartbeat.", flush=True)
        faulthandler.dump_traceback(all_threads=True)
        os._exit(124)
    watchdog = threading.Timer(args.timeout_seconds, stop_overrun)
    watchdog.daemon = True
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.output is None:
        output = Path(tempfile.mkdtemp(prefix="verify-pipeline-", dir=CACHE_DIR if CACHE_DIR.exists() else None))
    else:
        output = args.output.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
    if args.forecast and (output / "forecast_3yr").exists():
        parser.error("Forecast outputs already exist under this directory. Choose a new --output folder.")
    settings = PipelineSettings(gee_project_id=os.environ.get("GEE_PROJECT_ID", ""), scale_meters=args.scale)
    watchdog.start()
    try:
        past_date, selected_current_date = date.fromisoformat(args.past_date), date.fromisoformat(args.current_date)
        current_date = selected_current_date
        if args.same_season:
            try:
                current_date = current_date.replace(month=past_date.month, day=past_date.day)
            except ValueError:
                current_date = current_date.replace(month=2, day=28)
        run = run_pipeline(RunSettings(
            pipeline=settings, output_directory=output, mode=args.mode,
            past_date=past_date.isoformat(), current_date=current_date.isoformat(),
            selected_current_date=selected_current_date.isoformat(), same_season=args.same_season,
            dndvi=-0.15, dndbi=0.10, robust_mad=args.robust_mad,
            samples=args.samples, include_osm_roads=not args.exclude_osm_roads,
            reuse_live_input=args.reuse_live_input,
        ))
        bundle, screening, model = run.bundle, run.screening, run.model
        screen_vectors = run.vectors
        hansen_summary = run.hansen_comparison
    except EarthEngineSetupError as exc:
        parser.error(str(exc))
    finally:
        watchdog.cancel()
    rainfall = json.loads(bundle.rainfall_path.read_text(encoding="utf-8"))
    metrics = model.metrics
    print(f"Mode: {args.mode}")
    print(f"Scale: {args.scale} m")
    print(f"Comparison dates: {args.past_date} vs {current_date.isoformat()}")
    print("Evidence note: synthetic outputs are pipeline checks only; they are not real-world accuracy evidence.") if args.mode == "synthetic" else None
    print(f"Vegetation loss: {_area(screening.vegetation_loss):.2f} ha")
    print(f"New built-up: {_area(screening.new_built_up):.2f} ha")
    persistence_path = output / "screening" / "persistence_summary.json"
    if persistence_path.is_file():
        persistence = json.loads(persistence_path.read_text(encoding="utf-8"))
        print("Annual persistence summary: " + json.dumps(persistence, sort_keys=True))
    if "hansen_summary" in locals():
        hansen_metrics = {key: hansen_summary.get(key) for key in (
            "status", "precision_vs_hansen", "recall_vs_hansen",
            "valid_comparison_pixels", "reference_coverage_fraction", "interpretation",
        )}
        print("Hansen precision/recall (dataset comparison): " + json.dumps(hansen_metrics, sort_keys=True))
    print(f"High susceptibility: {_area(model.high_zones):.2f} ha")
    print("Separate loss/built-up models: " + json.dumps(metrics.get("separate_domain_models", {}), sort_keys=True))
    print(f"Primary model evidence (spatial block CV): {json.dumps(metrics.get('spatial_cv', {}), sort_keys=True)}")
    print(f"Hold-out: {json.dumps(metrics.get('holdout', {}), sort_keys=True)}")
    print(f"Low-confidence validation: {metrics.get('low_confidence_validation', False)}")
    temporal = metrics.get("temporal_evaluation")
    if temporal:
        print("Temporal pair definition: " + json.dumps(temporal.get("pair_definition", {}), sort_keys=True))
        print("Temporal leakage note: " + temporal.get("leakage_note", "not provided"))
        for label, result in temporal.get("comparisons", {}).items():
            print(f"Temporal {label}: status={result.get('status')}; strength={result.get('evaluation_strength')}; eligible training={result.get('eligible_train_pairs', [])}; eligible validation={result.get('eligible_validation_pairs', [])}; eligible test={result.get('eligible_test_pairs', [])}; test metrics={json.dumps(result.get('test'), sort_keys=True)}")
        if bundle.annual_coverage_path.exists():
            coverage = json.loads(bundle.annual_coverage_path.read_text(encoding="utf-8"))
            print("Annual SR/TOA coverage by year: " + json.dumps(coverage.get("years", {}), sort_keys=True))
    print(f"Rainfall context: {json.dumps(rainfall, sort_keys=True)}")
    print("Outputs:")
    for path in (bundle.stack_path, bundle.boundaries_path, bundle.roads_path, bundle.rainfall_path, bundle.quality_path, bundle.annual_coverage_path, *screen_vectors, model.probability_path, model.high_zones_path, output / "model" / "model_metrics.json", output / "model" / "feature_importance.json", output / "model" / "feature_importance.csv", output / "model" / "random_forest.joblib", output / "model" / "model_artifact_metadata.json", output / "model" / "temporal_evaluation.json", output / "model" / "temporal_feature_importance.json", output / "model" / "temporal_feature_importance.csv", output / "run_config.json", output / "run_manifest.json"):
        print(f"  {path.resolve()}")
    if args.forecast:
        from forecast_data import generate_demo
        from forecast_pipeline import MAIN, run_forecast

        forecast = output / "forecast_3yr"
        inputs = forecast / "inputs"
        generate_demo(inputs)
        evaluation, _ = run_forecast(inputs, forecast, sample_target=600,
                                     road_history=inputs / "demo_road_history.json")
        for cohort in evaluation["cohorts"]:
            metrics = cohort["models"][MAIN]
            print(f"[SYNTHETIC] Forecast {cohort['cohort']}: PR-AUC={metrics['pr_auc']:.4f}; "
                  f"ROC-AUC={metrics['roc_auc']:.4f}; top-10% capture={metrics['top_area']['10']['capture']:.1%}")
        print(f"[SYNTHETIC] Forecast artifacts: {forecast.resolve()}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        faulthandler.cancel_dump_traceback_later()
