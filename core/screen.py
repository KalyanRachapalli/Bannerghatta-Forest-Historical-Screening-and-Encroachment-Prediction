"""Historical screening and persistence stages."""
from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

from cause_evidence import apply_patch_cause_evidence, build_dnbr_sidecar
from performance import timed
from screening import (
    compare_hansen_reference,
    export_persistence_diagnostics,
    export_screening_vectors,
    run_screening,
    save_screening_artifacts,
)

LOGGER = logging.getLogger(__name__)


@timed('screening')
def run_screen_stage(bundle, output_directory: Path, dndvi: float, dndbi: float,
                     robust_mad: bool, baseline_date: date, comparison_date: date,
                     mode: str = "live"):
    """Screen, export vectors, persistence diagnostics, and Hansen comparison."""
    screening = run_screening(bundle.stack_path, dndvi, dndbi, robust_mad=robust_mad)
    save_screening_artifacts(screening, output_directory)
    vectors = export_screening_vectors(screening, output_directory)
    cause_directory = Path(output_directory).parent / "cause_evidence"
    cause_status = build_dnbr_sidecar(bundle.annual_directory, cause_directory,
                                      baseline_date.year, comparison_date.year)
    cause_path = cause_directory / "cause_evidence.tif" if cause_status.get("status") == "available" else None
    if bundle.annual_directory.is_dir() and baseline_date.year < comparison_date.year:
        export_persistence_diagnostics(
            screening, bundle.annual_directory, output_directory, baseline_date.year, comparison_date.year,
            minimum_observations=min(2, comparison_date.year - baseline_date.year),
            dndvi_threshold=screening.effective_dndvi_threshold,
            dndbi_threshold=screening.effective_dndbi_threshold,
            rainfall_path=bundle.rainfall_path,
        )
    def bounded_window(center: date) -> tuple[date, date]:
        """Cover the adaptive 31–91 day imagery window around one composite date."""
        return center - timedelta(days=45), center + timedelta(days=45)
    evidence = apply_patch_cause_evidence(
        vectors, bundle.boundaries_path, cause_path, bundle.rainfall_path,
        [bounded_window(baseline_date), bounded_window(comparison_date)],
        Path(output_directory).parent / "firms_cache",
        allow_firms=mode != "synthetic",
    )
    LOGGER.info("Cause evidence availability: %s", evidence)
    hansen = compare_hansen_reference(screening, bundle.hansen_2023_24_path,
                                      Path(output_directory) / "hansen_comparison.json")
    return screening, vectors, hansen
