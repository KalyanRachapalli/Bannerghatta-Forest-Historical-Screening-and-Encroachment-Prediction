"""Shared execution pipeline for the Streamlit app and command-line verifier."""
from .pipeline import RunArtifacts, RunSettings, run_pipeline

__all__ = ["RunArtifacts", "RunSettings", "run_pipeline"]
