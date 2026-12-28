"""Offline checks for portable patrol-zone exports."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import geopandas as gpd
from shapely.geometry import Point

from config import PipelineSettings
from field_exports import (
    enrich_patrol_zones,
    patrol_brief_pdf,
    zones_to_gpx,
    zones_to_kml,
)
from synthetic_data import generate_synthetic_bundle


def test_patrol_exports_include_geometry_and_context(tmp_path) -> None:
    bundle = generate_synthetic_bundle(tmp_path / "input", PipelineSettings(scale_meters=30))
    zones = gpd.GeoDataFrame(
        {"mean_rank": [91.0], "area_ha": [2.5]},
        geometry=[Point(765_000, 1_418_000).buffer(100)], crs="EPSG:32643",
    )
    enriched = enrich_patrol_zones(zones, bundle.roads_path, bundle.boundaries_path)
    assert enriched.nearest_road_distance_m.notna().all()
    assert enriched.analysis_boundary_distance_m.notna().all()
    kml = zones_to_kml(enriched)
    gpx = zones_to_gpx(enriched)
    pdf = patrol_brief_pdf(enriched)
    assert b"<kml" in kml and ET.fromstring(kml) is not None
    assert b"<gpx" in gpx and ET.fromstring(gpx) is not None
    assert pdf.startswith(b"%PDF-")
