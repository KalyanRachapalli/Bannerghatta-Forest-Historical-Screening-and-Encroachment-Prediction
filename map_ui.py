"""Shared Leaflet renderer for Streamlit maps and satellite comparisons."""

from __future__ import annotations

import base64
import json
import os
from functools import lru_cache
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rasterio.warp import transform_bounds
from streamlit.components.v1 import html

WEB_CRS = "EPSG:3857"
ASSETS = Path(__file__).resolve().parent / "web_ui/assets"


def leaflet_bounds(bounds: tuple[float, float, float, float]) -> list[list[float]]:
    west, south, east, north = transform_bounds(WEB_CRS, "EPSG:4326", *bounds)
    return [[south, west], [north, east]]


def map_raster(
    rgba: np.ndarray, bounds: list[list[float]], key: str, label: str, **legend: float,
) -> dict[str, Any]:
    with BytesIO() as stream:
        Image.fromarray(rgba).save(stream, format="PNG")
        data = base64.b64encode(stream.getvalue()).decode("ascii")
    return {"key": key, "label": label, "bounds": bounds, "url": f"data:image/png;base64,{data}", **legend}


def read_boundaries(*paths: Path) -> dict[str, Any] | None:
    """Read the first saved WGS84 boundary file associated with a selected run."""
    for path in paths:
        if path.is_file():
            boundaries: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            return boundaries
    return None


def _script_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


@lru_cache(maxsize=1)
def _assets() -> tuple[str, str, str, str]:
    vendor = ASSETS / "vendor/leaflet"
    return (
        (vendor / "leaflet.css").read_text(encoding="utf-8") + (ASSETS / "map-theme.css").read_text(encoding="utf-8"),
        (vendor / "leaflet.js").read_text(encoding="utf-8"),
        (ASSETS / "map-theme.js").read_text(encoding="utf-8"),
        _script_json(json.loads((ASSETS / "local-map-context.geojson").read_text(encoding="utf-8"))),
    )


def render_maps(
    panes: list[dict[str, Any]],
    bounds: list[list[float]],
    *,
    boundaries: dict[str, Any] | None = None,
    show_boundaries: bool = True,
    height: int = 440,
) -> None:
    css, leaflet, theme, context = _assets()
    carto_key = os.environ.get("BANNERGHATTA_CARTO_BASEMAP_KEY", "").strip()
    containers = "".join(f'<div class="pane" role="region" aria-label="{escape(pane["label"])}"></div>' for pane in panes)
    html(f"""<!doctype html><html lang="en"><meta charset="utf-8"><style>{css}
body {{margin:0}} main {{display:grid;grid-template-columns:repeat({len(panes)},minmax(0,1fr));gap:8px}}
.pane {{height:{height - 4}px;box-sizing:border-box;border:1px solid #b9c4b7;border-radius:8px}}
</style><main>{containers}</main><script>{leaflet}</script><script>{theme}</script><script>
const theme = BannerghattaMap;
const context = {context};
const bounds = {_script_json(bounds)};
const panes = {_script_json(panes)};
const boundaries = {_script_json(boundaries)};
const maps = Array.from(document.querySelectorAll(".pane"), (container, i) => {{
  const pane = panes[i], map = L.map(container, theme.MAP_OPTIONS);
  theme.fit(map, bounds);
  const controls = theme.attach(map, context, {{cartoKey:{_script_json(carto_key)}}});
  const observer = new ResizeObserver(() => map.invalidateSize({{pan:false}}));
  observer.observe(container);
  for (const group of theme.boundaryGroups(boundaries ?? theme.referenceBoundaries(context), !boundaries)) {{
    controls.track(group.id, group.label, theme.vector(group.geo, group.id, group.label),
      {{visible:{_script_json(show_boundaries)}, color:group.color, dashed:group.dashed}});
  }}
  for (const raster of pane.rasters || []) {{
    const items = theme.legendFor(raster.key, raster.medium, raster.high, raster.threshold);
    controls.track(raster.key, raster.label, theme.raster(raster.url, raster.bounds, raster.label), {{items}});
  }}
  for (const vector of pane.vectors || []) {{
    controls.track(vector.key, vector.label, theme.vector(vector.geo, vector.key, vector.label),
      {{color:theme.COLORS[vector.key], visible:vector.visible}});
  }}
  return map;
}});
if (maps.length === 2) theme.syncMaps(...maps);
</script></html>""", height=height)
