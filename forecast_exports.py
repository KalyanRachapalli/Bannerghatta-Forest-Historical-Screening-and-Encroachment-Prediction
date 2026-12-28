"""Small provenance-stamped downloads for forecast patrol zones."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from io import BytesIO
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from field_exports import kml_polygons
from forecast_pipeline import DISCLAIMER


def export_zones(zones, provenance, kind, period=(2026, 2029), *, disclaimer=DISCLAIMER, boundary=None):
    describes = f"{provenance} | {period[0]} to {period[1]} | {disclaimer}"
    if kind == "GeoJSON":
        payload = json.loads(zones.to_json(drop_id=True))
        payload["forecast_provenance"] = describes
        return json.dumps(payload).encode()
    if kind == "PDF":
        return _patrol_pdf(zones.head(10), provenance, period, disclaimer)
    if kind == "GPX":
        root = ET.Element("gpx", version="1.1", creator="Bannerghatta Forest Monitor",
                          xmlns="http://www.topografix.com/GPX/1/1")
        ET.SubElement(ET.SubElement(root, "metadata"), "desc").text = describes
        for row in zones.itertuples():
            point = ET.SubElement(root, "wpt", lat=f"{row.latitude:.7f}", lon=f"{row.longitude:.7f}")
            ET.SubElement(point, "name").text = f"Priority {row.priority}"
            ET.SubElement(point, "desc").text = f"{_score_text(row)}. {describes}"
    else:
        root = ET.Element("kml", xmlns="http://www.opengis.net/kml/2.2")
        document = ET.SubElement(root, "Document")
        ET.SubElement(document, "description").text = describes
        for row in zones.to_crs(4326).itertuples():
            polygons = kml_polygons(row.geometry, boundary, row.priority)
            if not polygons:
                continue
            item = ET.SubElement(document, "Placemark")
            ET.SubElement(item, "name").text = f"Priority {row.priority}"
            ET.SubElement(item, "description").text = f"{_score_text(row)}. {describes}"
            geometry = ET.SubElement(item, "MultiGeometry")
            for polygon in polygons:
                target = ET.SubElement(geometry, "Polygon")
                for name, ring in [("outerBoundaryIs", polygon.exterior),
                                   *(("innerBoundaryIs", ring) for ring in polygon.interiors)]:
                    coords = ET.SubElement(ET.SubElement(ET.SubElement(target, name), "LinearRing"), "coordinates")
                    coords.text = " ".join(f"{x},{y},0" for x, y in ring.coords)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _score_text(row):
    return (f"{row.tier} | rank {row.mean_rank:.1f} | 3-year probability {row.mean_probability:.2%} | "
            f"tree variance {row.mean_uncertainty:.4f}")


def _patrol_pdf(zones, provenance, period, disclaimer):
    figure = plt.figure(figsize=(8.27, 11.69))
    figure.text(.08, .94, "Bannerghatta forecast patrol brief", size=19, weight="bold", color="#1E4D3B")
    figure.text(.08, .90, f"{provenance} data | {period[0]} to {period[1]} | selected standing forest zones", size=11)
    y = .85
    for row in zones.itertuples():
        road = "unavailable" if row.nearest_road_distance_m is None else f"{row.nearest_road_distance_m:.0f} m"
        boundary = f"{row.analysis_boundary_distance_m:.0f} m"
        figure.text(.08, y, f"{row.priority}. {_score_text(row)}", size=10)
        figure.text(.08, y - .024, f"{row.latitude:.5f}, {row.longitude:.5f}  |  Road {road}  |  Boundary {boundary}", size=9)
        y -= .066
    figure.text(.08, .11, fill(disclaimer, width=98), size=9, color="#B83A2D")
    output = BytesIO()
    try:
        figure.savefig(output, format="pdf")
    finally:
        plt.close(figure)
    return output.getvalue()
