"""Discover and expose only supported saved artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import monotonic

from model_reporting import spatial_comparison_rows, weak_spatial_rank

ROOT = Path(__file__).resolve().parent.parent
BOUNDARIES = {"park": "Park and study-area boundaries"}
VECTORS = {
    "park": ("input/aoi_boundaries.geojson", "aoi_boundaries.geojson", "inputs/aoi_boundaries.geojson"),
    "loss": ("screening/vegetation_loss.geojson",),
    "built": ("screening/new_built_up.geojson",),
    "persist-loss": ("screening/vegetation_loss_persistent.geojson",),
    "persist-built": ("screening/new_built_up_persistent.geojson",),
    "historic-zones": ("model/high_susceptibility_zones.geojson",),
    "forecast-zones": ("forecast_patrol_zones.geojson",),
    "roads": ("input/osm_roads.geojson", "inputs/osm_roads.geojson"),
}
VECTOR_NAMES = BOUNDARIES | {
    "loss": "Vegetation loss candidates", "built": "Built-up candidates",
    "persist-loss": "Persistent vegetation loss", "persist-built": "Persistent built-up change",
    "historic-zones": "Saved high-priority areas", "forecast-zones": "Saved forecast patrol areas",
    "roads": "Roads",
}
RASTERS = {
    "rank": ("model/change_susceptibility.tif", "Relative susceptibility rank"),
    "vegetation-rank": ("model/vegetation_loss_susceptibility.tif", "Vegetation loss susceptibility rank"),
    "built-rank": ("model/built_up_susceptibility.tif", "Built-up susceptibility rank"),
    "spread": ("model/susceptibility_uncertainty.tif", "Tree-vote spread"),
    "historical-bivariate": ("model/rank_uncertainty_bivariate.tif", "Rank × tree-vote spread"),
    "forecast-rank": ("forecast_3yr_2026_2029.tif", "Forecast risk rank"),
    "probability": ("forecast_3yr_2026_2029.tif", "Calibrated forest-to-built probability"),
    "forecast-observed": ("forecast_observed_change.tif", "Actual observed forest to built"),
    "forecast-bivariate": ("forecast_3yr_uncertainty.tif", "Forecast rank × uncertainty"),
    "quality": ("input/data_quality.tif", "Low coverage"),
    "before": ("input/aoi_stack.tif", "First composite · false color"),
    "after": ("input/aoi_stack.tif", "Second composite · false color"),
    "ndvi_past": ("screening/screening_arrays.npz", "First period NDVI"),
    "ndvi_present": ("screening/screening_arrays.npz", "Second period NDVI"),
    "ndbi_past": ("screening/screening_arrays.npz", "First period NDBI"),
    "ndbi_present": ("screening/screening_arrays.npz", "Second period NDBI"),
    "dndvi": ("screening/screening_arrays.npz", "NDVI change"),
    "dndbi": ("screening/screening_arrays.npz", "NDBI change"),
}
REPORTS = {
    "metrics": "model/model_metrics.json", "temporal": "model/temporal_evaluation.json",
    "importance": "model/feature_importance.json", "temporalImportance": "model/temporal_feature_importance.json",
    "toa": "model/toa_fallback_stratification.json", "coverage": "input/annual_coverage.json",
    "rainfall": "input/rainfall_context.json", "hansen": "screening/hansen_comparison.json",
    "persistence": "screening/persistence_summary.json", "mad": "screening/threshold_sensitivity.json",
    "causes": "screening/cause_evidence_status.json", "review": "validation/validation_report.json",
    "timing": "stage_timings.json", "evaluation": "model/forecast_evaluation.json",
    "horizon": "model/horizon_comparison.json", "backtest": "model/forecast_backtest.json",
}
DOWNLOADS = set(REPORTS.values()) | {r[0] for r in RASTERS.values()} | {
    item for group in VECTORS.values() for item in group
} | {
    "run_config.json", "run_metadata.json", "run_manifest.json", "forecast_manifest.json",
    "run_timings.json", "input/reflectance_health.json", "input/hansen_loss_2023_24.tif",
    "model/feature_importance.csv", "model/temporal_feature_importance.csv",
    "model/model_comparison.csv", "model/toa_fallback_stratification.csv",
    "model/hansen_diagnostics.json", "model/hansen_diagnostics.csv",
    "model/forecast_evaluation.csv", "model/forecast_training_cohorts.csv",
    "model/reliability.csv", "model/gain_lift.csv", "model/toa_fallback.csv",
    "model/horizon_comparison.csv", "model/block_size_sensitivity.csv",
    "model/model_artifact_metadata.json", "model/forecast_model_metadata.json",
    "validation/validation_sample.csv", "validation/validation_sample.geojson",
    "validation/validation_sample_design.json", "cause_evidence/cause_evidence.tif",
    "cause_evidence/cause_evidence_schema.json",
}
ARCHIVE_RASTER = "historical_change.tif"
ARCHIVE_BANDS = {"ndvi_past": 1, "ndvi_present": 2, "dndvi": 3, "dndbi": 4}
ARCHIVE_VECTORS = {"park": "aoi_boundaries.geojson", "built": "forest_to_built.geojson"}
ARCHIVE_SUMMARY = "period_summary.json"
ANNUAL = re.compile(r"annual-(\d{4})")
PRIVATE = re.compile(r"(token|secret|password|credential|api_key|project_id|directory|paths?|reviewer_name)", re.IGNORECASE)
ABSOLUTE = re.compile(r"^(?:[A-Za-z]:[/\\]|\\\\|/|file:)")
PRIVATE_TEXT = re.compile(r'(?i)(?:\b[A-Z]:[/\\]|\\\\|(?:^|\s)/(?:home|Users|tmp|workspace)/|https?://\S*[?&](?:key|token)=)')


def safe(value):
    """Remove private keys and local paths from metadata exposed over HTTP."""
    if isinstance(value, dict):
        return {k: safe(v) for k, v in value.items()
                if not (PRIVATE.search(k) or ABSOLUTE.match(k) or PRIVATE_TEXT.search(k))}
    if isinstance(value, (list, tuple)):
        return [safe(item) for item in value]
    if isinstance(value, str) and (ABSOLUTE.match(value) or PRIVATE_TEXT.search(value)):
        return "[redacted]"
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def read_json(path: Path):
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("JSON artifact exceeds the local viewer size limit.")
    return json.loads(path.read_text(encoding="utf-8-sig"))


@lru_cache(maxsize=64)
def file_digest(path, modified_ns, size):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Run:
    root: Path
    kind: str
    label: str
    provenance: str
    period: tuple
    archive_screening: bool = False

    @property
    def id(self):
        return hashlib.sha256(f"{self.root}|{self.kind}".encode()).hexdigest()[:20]

    def file(self, relative):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise FileNotFoundError(relative)
        return path

    def has(self, relative):
        try:
            self.file(relative)
        except (OSError, RuntimeError):
            return False
        return True

    def annual(self):
        folder = "input/annual_composites" if self.kind == "historical" else "inputs/forecast_annual"
        return {f"annual-{path.stem[-4:]}": f"{folder}/{path.name}"
                for path in (self.root / folder).glob("annual_*.tif")
                if re.fullmatch(r"annual_\d{4}", path.stem) and self.has(f"{folder}/{path.name}")}

    def summary(self):
        return {"id": self.id, "name": self.label, "kind": self.kind,
                "provenance": self.provenance, "period": self.period,
                "archive_screening": self.archive_screening}

    def manifest(self):
        if self.archive_screening:
            return read_json(self.file(ARCHIVE_SUMMARY))
        name = "forecast_manifest.json" if self.kind == "forecast" else "run_config.json"
        return read_json(self.file(name))

    def checked_file(self, relative):
        path = self.file(relative)
        if self.kind == "forecast":
            hashes = self.manifest().get("artifacts") or {}
            expected = hashes.get(relative) or hashes.get(relative.replace("/", "\\"))
            if expected:
                stat = path.stat()
                if file_digest(path, stat.st_mtime_ns, stat.st_size) != expected:
                    raise ValueError("Artifact does not match the forecast completion manifest.")
        return path

    def vector(self, key):
        if self.archive_screening:
            path = ARCHIVE_VECTORS.get(key)
            return path if path and self.has(path) else None
        return next((item for item in VECTORS[key] if self.has(item)), None)

    def raster(self, key):
        if self.archive_screening:
            if key not in ARCHIVE_BANDS:
                raise KeyError(key)
            return ARCHIVE_RASTER
        if ANNUAL.fullmatch(key):
            return self.annual()[key]
        allowed = key in {"forecast-rank", "probability", "forecast-bivariate", "forecast-observed"}
        if (self.kind == "forecast") != allowed:
            raise KeyError(key)
        if key in {"forecast-rank", "probability"}:
            first, last = self.period
            return f"forecast_3yr_{first}_{last}.tif"
        return RASTERS[key][0]

    def downloads(self):
        if self.archive_screening:
            return {ARCHIVE_SUMMARY, ARCHIVE_RASTER, *ARCHIVE_VECTORS.values()}
        files = DOWNLOADS | set(self.annual().values())
        return files | {self.raster("forecast-rank")} if self.kind == "forecast" else files

    def get_reports(self, names):
        result = {}
        errors = []
        for key in names:
            path = REPORTS[key]
            if not self.has(path):
                continue
            try:
                data = read_json(self.checked_file(path))
                if key == "evaluation":
                    manifest = self.manifest()
                    if any(data.get(field) != manifest.get(field)
                           for field in ("schema", "cache_key", "provenance")):
                        raise ValueError("Forecast evaluation is from a different generation.")
                result[key] = safe(data)
            except (OSError, ValueError, AttributeError):
                errors.append(path)
        return result, errors

    def details(self):
        config = self.manifest()
        annual = self.annual()
        layers = {}
        for key, (_, label) in RASTERS.items():
            try:
                relative = self.raster(key)
            except KeyError:
                continue
            if self.has(relative):
                layers[key] = label
        paired = config.get("stats", {}).get("execution", {}).get("forecast_model") == "paired_snapshot_rf"
        if paired and "probability" in layers:
            layers["probability"] = "Three-year scenario probability"
        comparison = config.get("observed_comparison")
        if (isinstance(comparison, list) and len(comparison) == 2
                and all(isinstance(year, int) for year in comparison) and "forecast-observed" in layers):
            layers["forecast-observed"] = f"Observed forest to built ({comparison[0]}–{comparison[1]})"
        for key in sorted(annual):
            layers[key] = f"{key[-4:]} January–April composite"
        files = []
        for item in sorted(self.downloads()):
            if self.has(item):
                files.append({"file": item, "bytes": self.file(item).stat().st_size,
                              "sanitized": item.endswith(".json")})
        reports, errors = self.get_reports(("coverage",)) if self.kind == "historical" else ({}, [])
        vectors = {key: label for key, label in VECTOR_NAMES.items() if self.vector(key)}
        if self.archive_screening:
            for key, label in (("ndvi_past", "Start year NDVI"), ("ndvi_present", "End year NDVI")):
                if key in layers:
                    layers[key] = label
            if "built" in vectors:
                vectors["built"] = "Tree cover to built land"
        evidence = {}
        if self.kind == "historical" and not self.archive_screening:
            metric_reports, _ = self.get_reports(("metrics",))
            metrics = metric_reports.get("metrics", {})
            evidence = {"roc_auc": metrics.get("spatial_cv", {}).get("roc_auc", {}),
                        "weak": weak_spatial_rank(metrics), "baselines": spatial_comparison_rows(metrics)}
        return self.summary() | {"config": safe(config), "layers": layers, "files": files,
                                 "vectors": vectors,
                                 "reports": reports, "errors": errors, "spatial_evidence": evidence}


@dataclass(frozen=True)
class Catalog:
    roots: tuple[Path, ...]

    def discover(self):
        return self._discover(self.roots, int(monotonic() // 5))

    @staticmethod
    @lru_cache(maxsize=8)
    def _discover(roots, refresh_window):
        runs: dict[str, Run] = {}
        times = {}
        issues = 0
        for root in roots:
            if not root.is_dir():
                continue
            for base, dirs, files in os.walk(root, followlinks=False):
                path = Path(base).resolve()
                if not path.is_relative_to(root):
                    dirs.clear()
                    continue
                dirs[:] = [d for d in dirs if d not in {
                    "input", "inputs", "model", "screening", "validation", "tiles", ".git", ".venv"
                } and not (path / d).is_symlink()]
                if len(path.relative_to(root).parts) >= 5:
                    dirs.clear()
                markers = (("run_config.json", "historical"), ("forecast_manifest.json", "forecast"),
                           (ARCHIVE_SUMMARY, "historical"))
                for marker, kind in markers:
                    if marker not in files:
                        continue
                    try:
                        probe = Run(path, kind, "", "", ())
                        metadata = read_json(probe.file(marker))
                        label = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
                        archived = marker == ARCHIVE_SUMMARY
                        if archived:
                            provenance = metadata["provenance"]
                            first, last = metadata["start_year"], metadata["end_year"]
                            if (provenance not in {"REAL", "SYNTHETIC"} or type(first) is not int
                                    or type(last) is not int or first >= last
                                    or metadata.get("season") != "January-April"
                                    or not probe.has(ARCHIVE_RASTER) or not probe.has(ARCHIVE_VECTORS["built"])):
                                raise ValueError("Incomplete annual archive comparison.")
                            if first < 2016 or last > 2026 or not probe.has(ARCHIVE_VECTORS["park"]):
                                continue
                            period = (str(first), str(last))
                        elif kind == "forecast":
                            provenance = metadata["provenance"]
                            period = tuple(metadata["inference"])
                            if (metadata.get("schema") != "bannerghatta-forecast-1"
                                    or provenance not in {"REAL", "SYNTHETIC"} or not metadata.get("cache_key")
                                    or len(period) != 2 or not all(type(x) is int for x in period)):
                                raise ValueError("Unsupported forecast manifest.")
                        else:
                            dates = metadata["actual_comparison_dates"]
                            period = (dates["first"], dates["second"])
                            mode = metadata.get("mode")
                            bundle_mode = metadata.get("input_bundle_mode")
                            provenance = ("SYNTHETIC" if "synthetic" in {mode, bundle_mode} else
                                          "REAL" if mode == "live" or bundle_mode == "live" else "UNSPECIFIED")
                            if not all(isinstance(x, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", x) for x in period):
                                raise ValueError("Invalid comparison period.")
                        run = Run(path, kind, label, provenance, period, archive_screening=archived)
                        times[run.id] = run.file(marker).stat().st_mtime
                        runs[run.id] = run
                    except (OSError, ValueError, KeyError, TypeError, AttributeError):
                        issues += 1
        return sorted(runs.values(), key=lambda run: (
            {"REAL": 0, "UNSPECIFIED": 1, "SYNTHETIC": 2}[run.provenance],
            -times[run.id],
            run.label,
        )), issues
