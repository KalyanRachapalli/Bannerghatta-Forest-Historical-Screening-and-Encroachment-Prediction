"""Small field-oriented exports for ranked susceptibility polygons."""
from __future__ import annotations

import hashlib
import logging
import os
import xml.etree.ElementTree as ET
from io import BytesIO
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.errors import GEOSException
from shapely.geometry import Polygon

from model_reporting import WEAK_RANK_WARNING, weak_spatial_rank

LOGGER = logging.getLogger(__name__)


def study_boundary(path: Path, *, park_only=False):
    """Read the saved park, ESZ or analytical buffer in the KML coordinate system."""
    label = "park boundary" if park_only else "study boundary"
    if not path.is_file():
        raise FileNotFoundError(f"The saved {label} is unavailable.")
    frame = gpd.read_file(path).to_crs(4326)
    names = frame.get("name")
    if names is None:
        raise ValueError(f"The saved {label} has no named features.")
    selected = frame[names == ("park_boundary" if park_only else "official_esz_boundary")]
    if selected.empty and not park_only:
        selected = frame[names.isin(("analytical_buffer_5km", "analytical_buffer"))]
    if selected.empty or not selected.is_valid.all():
        raise ValueError(f"A valid saved {label} is required.")
    geometry = selected.geometry.union_all()
    if geometry.is_empty or not geometry.is_valid or geometry.geom_type not in {"Polygon", "MultiPolygon"}:
        raise ValueError(f"A valid polygon {label} is required.")
    return geometry


def forecast_study_boundary(root: Path, manifest, *, park_only=False):
    """Recover the run boundary, including known local archives for older runs."""
    root = root.resolve()
    digests = {digest for path, digest in manifest.get("input_hashes", {}).items()
               if str(path).replace("\\", "/").rsplit("/", 1)[-1] == "aoi_boundaries.geojson"}
    saved_digest = manifest.get("artifacts", {}).get("aoi_boundaries.geojson")
    if saved_digest:
        digests.add(saved_digest)

    def matches(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() in digests

    for path in (root / "aoi_boundaries.geojson", root / "inputs/aoi_boundaries.geojson"):
        if path.resolve().is_relative_to(root) and path.is_file() and (not digests or matches(path)):
            return study_boundary(path, park_only=park_only)
    default = Path(__file__).resolve().parent / "data/bannerghatta_local"
    archive = Path(os.environ.get("BANNERGHATTA_DATA_DIR") or default)
    for directory in (archive, archive / "real_2021_2026", default, default / "real_2021_2026"):
        path = directory / "aoi_boundaries.geojson"
        if digests and path.is_file() and matches(path):
            return study_boundary(path, park_only=park_only)
    label = "park boundary" if park_only else "study boundary"
    raise FileNotFoundError(f"The {label} used by this forecast is unavailable.")


def kml_polygons(geometry, boundary, zone):
    """Return only valid area geometry after clipping to the saved study boundary."""
    def parts(value):
        if isinstance(value, Polygon):
            yield value
        else:
            for child in getattr(value, "geoms", ()):
                yield from parts(child)

    if geometry is None or geometry.is_empty or not geometry.is_valid:
        LOGGER.warning("Skipping KML zone %s with empty or invalid geometry.", zone)
        return []
    try:
        clipped = geometry.intersection(boundary) if boundary is not None else geometry
    except GEOSException:
        LOGGER.warning("Skipping KML zone %s because clipping failed.", zone)
        return []
    polygons = [part for part in parts(clipped) if part.is_valid and not part.is_empty and part.area > 0]
    if not polygons or not clipped.is_valid:
        LOGGER.warning("Skipping KML zone %s with no valid polygon after clipping.", zone)
        return []
    return polygons


def enrich_patrol_zones(zones: gpd.GeoDataFrame, roads_path: Path | None,
                        boundaries_path: Path | None) -> gpd.GeoDataFrame:
    """Attach centroid-to-nearest-road and analysis-boundary distances in meters."""
    result = zones.copy()
    if result.empty:
        result["nearest_road_distance_m"] = []
        result["analysis_boundary_distance_m"] = []
        return result
    if result.crs is None:
        raise ValueError("Patrol zones need a CRS to calculate distances.")
    projected = result.to_crs("EPSG:32643")
    centroids = projected.geometry.centroid

    road_geometries = []
    if roads_path is not None and Path(roads_path).is_file():
        roads = gpd.read_file(roads_path)
        if roads.crs is not None and not roads.empty:
            road_geometries = [geom for geom in roads.to_crs("EPSG:32643").geometry
                               if geom is not None and not geom.is_empty]
    if road_geometries:
        result["nearest_road_distance_m"] = [
            float(min(point.distance(road) for road in road_geometries)) for point in centroids
        ]
    else:
        result["nearest_road_distance_m"] = None

    edge = None
    if boundaries_path is not None and Path(boundaries_path).is_file():
        boundaries = gpd.read_file(boundaries_path)
        if boundaries.crs is not None and not boundaries.empty:
            if "name" in boundaries:
                named = boundaries[boundaries["name"].astype(str).str.contains("analytical_buffer", case=False, na=False)]
                if not named.empty:
                    boundaries = named
            edge = boundaries.to_crs("EPSG:32643").geometry.union_all().boundary
    result["analysis_boundary_distance_m"] = (
        [float(point.distance(edge)) for point in centroids] if edge is not None else None
    )
    result["distance_note"] = "Centroid distances in EPSG:32643; road source is current OSM and boundary is the 5 km analytical proxy."
    return result


def _ranked(zones: gpd.GeoDataFrame, limit: int) -> gpd.GeoDataFrame:
    if zones.empty:
        return zones.copy()
    if limit < 1:
        raise ValueError("Export limit must be positive.")
    ranked = zones.to_crs("EPSG:4326").copy()
    ranked["_rank"] = ranked.get("mean_rank", 0.0)
    return ranked.sort_values("_rank", ascending=False).head(limit)


def zones_to_kml(zones: gpd.GeoDataFrame, limit: int = 20, *, boundary=None) -> bytes:
    """Serialize ranked polygons as a portable KML document."""
    root = ET.Element("kml", xmlns="http://www.opengis.net/kml/2.2")
    document = ET.SubElement(root, "Document")
    ET.SubElement(document, "name").text = "Bannerghatta field-review zones"
    for index, row in _ranked(zones, limit).iterrows():
        polygons = kml_polygons(row.geometry, boundary, index)
        if not polygons:
            continue
        placemark = ET.SubElement(document, "Placemark")
        ET.SubElement(placemark, "name").text = f"Priority {len(document)-1}"
        description = "; ".join(
            f"{key}: {row[key]}" for key in ("mean_rank", "area_ha", "nearest_road_distance_m", "analysis_boundary_distance_m")
            if key in row and row[key] is not None
        )
        ET.SubElement(placemark, "description").text = description + ". Relative screening rank only; verify in the field."
        multi = ET.SubElement(placemark, "MultiGeometry") if len(polygons) > 1 else placemark
        for polygon in polygons:
            if not isinstance(polygon, Polygon):
                continue
            polygon_node = ET.SubElement(multi, "Polygon")
            outer = ET.SubElement(ET.SubElement(polygon_node, "outerBoundaryIs"), "LinearRing")
            ET.SubElement(outer, "coordinates").text = " ".join(f"{x},{y},0" for x, y, *_ in polygon.exterior.coords)
            for interior in polygon.interiors:
                inner = ET.SubElement(ET.SubElement(polygon_node, "innerBoundaryIs"), "LinearRing")
                ET.SubElement(inner, "coordinates").text = " ".join(f"{x},{y},0" for x, y, *_ in interior.coords)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def zones_to_gpx(zones: gpd.GeoDataFrame, limit: int = 20) -> bytes:
    """Serialize ranked zone centroids as GPX waypoints for mobile GPS apps."""
    root = ET.Element("gpx", version="1.1", creator="Bannerghatta screening aid",
                      xmlns="http://www.topografix.com/GPX/1/1")
    for priority, (_index, row) in enumerate(_ranked(zones, limit).iterrows(), start=1):
        centroid = row.geometry.centroid
        point = ET.SubElement(root, "wpt", lat=f"{centroid.y:.7f}", lon=f"{centroid.x:.7f}")
        ET.SubElement(point, "name").text = f"Priority {priority}"
        ET.SubElement(point, "desc").text = (
            f"Relative rank {row.get('mean_rank', 'NA')}; area {row.get('area_ha', 'NA')} ha. "
            "Screening candidate; verify in field."
        )
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def patrol_brief_pdf(zones: gpd.GeoDataFrame, limit: int = 10, *, metrics=None) -> bytes:
    """Create a one-page summary PDF of the highest-ranked field-review zones."""
    ranked = _ranked(zones, limit)
    buffer = BytesIO()
    figure = plt.figure(figsize=(8.27, 11.69))
    figure.text(0.08, 0.95, "Bannerghatta field review brief", fontsize=19, weight="bold", color="#1E4D3B")
    figure.text(0.08, 0.915, "Highest relative susceptibility ranks · screening aid", fontsize=10)
    y = 0.87
    if ranked.empty:
        figure.text(0.08, y, "No polygons meet the current high-priority cutoff.", fontsize=11)
    else:
        for priority, (_index, row) in enumerate(ranked.iterrows(), start=1):
            centroid = row.geometry.centroid
            text = (f"{priority}. Rank {float(row.get('mean_rank', 0)):.1f} · {float(row.get('area_ha', 0)):.2f} ha · "
                    f"{centroid.y:.5f}, {centroid.x:.5f}\n"
                    f"   Nearest current OSM road: {row.get('nearest_road_distance_m', 'unavailable')} m · "
                    f"analysis-boundary edge: {row.get('analysis_boundary_distance_m', 'unavailable')} m")
            figure.text(0.08, y, text, fontsize=9, va="top")
            y -= 0.064
    if weak_spatial_rank(metrics):
        figure.text(0.08, 0.15, WEAK_RANK_WARNING, fontsize=9, weight="bold", color="#8A2E24")
    figure.text(0.08, 0.09,
                "Relative ranking only; not a calibrated probability, confirmed encroachment, or legal finding. "
                "The 5 km boundary is an analytical proxy, not the notified ESZ. Verify every location in the field.",
                fontsize=8, wrap=True, color="#8A2E24")
    figure.savefig(buffer, format="pdf", bbox_inches="tight")
    plt.close(figure)
    return buffer.getvalue()
