"""Model training and raster/vector prediction stages."""
from __future__ import annotations

from pathlib import Path

from ml_model import run_susceptibility_model


def run_model_stage(bundle, screening, output_directory: Path, samples: int, transition_years: int,
                    include_osm_roads: bool, baseline_date: str, high_threshold: float):
    """Train models and create their compatibility rasters and sidecars."""
    return run_susceptibility_model(
        bundle.stack_path, bundle.roads_path, screening, output_directory,
        total_samples=samples, transition_years=transition_years,
        include_osm_roads=include_osm_roads, feature_t0=baseline_date,
        high_threshold=high_threshold,
    )
