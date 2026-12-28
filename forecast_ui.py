"""Streamlit views for saved forecasts and the local annual archive."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from config import CACHE_DIR
from field_exports import forecast_study_boundary
from forecast_data import NODATA, PAIR_YEARS, SCHEMA, local_forecast_years
from forecast_exports import export_zones
from forecast_pipeline import MAIN, MANIFEST, PAIRED, run_forecast, run_paired_forecast
from local_screening import cached_years, screen_period
from map_ui import WEB_CRS, leaflet_bounds, map_raster, read_boundaries, render_maps

TAB_NAMES = ("3-Year Future Forecast (2026–2029)", "Model Accuracy & 2021–2026 Proof",
             "Field Patrol Priorities & Exports")
DRIVERS = {"d_road": "Distance to roads", "d_edge": "Distance to forest edge",
           "d_built": "Distance to built land", "slope": "Slope", "hist_loss_rate": "Past forest loss"}
RANK_COLORS = np.asarray([(59, 122, 87), (217, 130, 43), (184, 58, 45)], dtype="uint8")
BIVARIATE_COLORS = np.asarray([
    [(30, 77, 59), (71, 122, 97), (165, 197, 183)],
    [(158, 81, 19), (217, 130, 43), (241, 197, 139)],
    [(130, 26, 18), (184, 58, 45), (231, 165, 153)],
], dtype="uint8")


def _mtime(path):
    return path.stat().st_mtime_ns


@st.cache_data(show_spinner=False)
def _reports(root, manifest_version, report_version):
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    report = json.loads((root / "model/forecast_evaluation.json").read_text(encoding="utf-8"))
    if (manifest["schema"] != SCHEMA or manifest["cache_key"] != report["cache_key"]
            or manifest["provenance"] != report["provenance"] or manifest["provenance"] not in {"REAL", "SYNTHETIC"}):
        raise ValueError("The forecast manifest and evaluation report do not match.")
    return manifest, report


@st.cache_data(show_spinner=False)
def _zones(path, version):
    return gpd.read_file(path)


@st.cache_data(show_spinner=False)
def _overlay(path, version, uncertainty_path, uncertainty_version, key, layer):
    probability_layer = layer in {"Calibrated probability", "Scenario probability"}
    uncertainty_layer = layer == "Tree uncertainty"
    raster_path = uncertainty_path if uncertainty_layer else path
    with rasterio.open(raster_path) as source, WarpedVRT(source, crs=WEB_CRS, nodata=NODATA) as geo:
        if source.tags().get("CACHE_KEY") != key:
            raise ValueError("Forecast raster generation differs from the completion manifest.")
        ratio = min(1., 900 / max(geo.width, geo.height))
        sizes = (max(1, round(geo.height * ratio)), max(1, round(geo.width * ratio)))
        band = 1 if probability_layer or uncertainty_layer else 2
        values = geo.read(band, out_shape=sizes, resampling=Resampling.nearest)
        bounds = geo.bounds
    rgba = np.zeros((*values.shape, 4), dtype="uint8")
    valid = np.isfinite(values) & (values != NODATA)
    if probability_layer:
        # The displayed opacity increases with absolute probability from 0 to 100%.
        probability = np.clip(values[valid], 0, 1)
        rgba[valid, :3] = RANK_COLORS[2]
        rgba[valid, 3] = (40 + probability * 200).astype("uint8")
    elif uncertainty_layer:
        spread = np.clip(values[valid] / .25, 0, 1)
        rgba[valid, :3] = [81, 56, 131]
        rgba[valid, 3] = (40 + spread * 200).astype("uint8")
    else:
        tier = np.digitize(values, [80, 90])
        if layer == "Risk × uncertainty":
            with rasterio.open(uncertainty_path) as source, WarpedVRT(source, crs=WEB_CRS, nodata=NODATA) as geo:
                if source.tags().get("CACHE_KEY") != key:
                    raise ValueError("Forecast uncertainty generation differs from its manifest.")
                uncertainty = geo.read(1, out_shape=sizes, resampling=Resampling.nearest)
            valid &= np.isfinite(uncertainty) & (uncertainty != NODATA)
            spread = np.digitize(uncertainty, [.05, .15])
            rgba[valid, :3] = BIVARIATE_COLORS[tier[valid], spread[valid]]
        else:
            rgba[valid, :3] = RANK_COLORS[tier[valid]]
        rgba[valid, 3] = 255
    return rgba, leaflet_bounds(bounds)


def _metric(value, style=".3f"):
    return format(value, style) if value is not None else "Unavailable"


def _forecast_tab(root, manifest, report, archive=None):
    first, last = manifest["inference"]
    st.write(f"This map ranks forest standing in {first} by estimated chance of conversion to built land by {last}. "
             "Compare rank with the probability and tree disagreement before choosing patrol locations.")
    stats = manifest["stats"]
    execution = stats.get("execution", {})
    paired = execution.get("forecast_model") == PAIRED
    if paired:
        st.caption(manifest["disclaimer"])
    if execution.get("forecast_model") == "refit_through_2026":
        st.caption("The map uses a forecast refit with outcomes through 2026. Held-out scores and driver importance use the separate model fitted through 2021.")
    left, zones, confidence, boundary = st.columns(4)
    left.metric("High-Risk Standing Forest (ha)", f"{stats['high_risk_ha']:,.1f}")
    zones.metric("Top Priority Patrol Zones", f"{stats['high_priority_zones']:,}")
    confidence.metric("Average tree agreement" if paired else "Average Forecast Confidence",
                      f"{stats['average_tree_agreement']:.0%}",
                      help="Average tree agreement, computed as 1 minus twice the tree-score standard deviation. It measures ensemble spread.")
    boundary.metric("Official ESZ Mask Status", "Applied" if manifest["official_esz_mask_applied"] else "Analytical buffer")
    probability_label = "Scenario probability" if paired else "Calibrated probability"
    choice = st.radio("Map layer", ["Forecast risk rank", probability_label, "Tree uncertainty", "Risk × uncertainty"], horizontal=True)
    path, uncertainty_path = (root / name for name in (f"forecast_3yr_{first}_{last}.tif", "forecast_3yr_uncertainty.tif"))
    rgba, bounds = _overlay(path, _mtime(path), uncertainty_path, _mtime(uncertainty_path), manifest["cache_key"], choice)
    map_key = {probability_label: "probability", "Tree uncertainty": "uncertainty",
               "Risk × uncertainty": "forecast-bivariate", "Forecast risk rank": "forecast-rank"}[choice]
    rasters = [map_raster(rgba, bounds, map_key, choice)]
    observed = root / "forecast_observed_change.tif"
    comparison = manifest.get("observed_comparison") or [first, last]
    observed_label = (f"Overlay observed {comparison[0]}–{comparison[1]} change" if paired
                      else "Compare against actual observed change")
    if observed.exists() and st.checkbox(observed_label):
        with rasterio.open(observed) as src, WarpedVRT(src, crs=WEB_CRS, nodata=NODATA) as geo:
            if src.tags().get("CACHE_KEY") != manifest["cache_key"]:
                raise ValueError("Observed map differs from this forecast generation.")
            observed_pixels = geo.read(1, out_shape=rgba.shape[:2]) == 1
        observed_overlay = np.zeros_like(rgba)
        observed_overlay[observed_pixels] = [53, 148, 218, 255]
        rasters.append(map_raster(observed_overlay, bounds, "forecast-observed", "Observed trees-to-built change"))
        st.caption(f"Blue pixels were classified as trees in {comparison[0]} and built in {comparison[1]}.")
    boundaries = read_boundaries(root / "inputs/aoi_boundaries.geojson", root / "aoi_boundaries.geojson",
                                 *((archive / "aoi_boundaries.geojson",) if archive is not None else ()))
    vectors = []
    zones = root / "forecast_patrol_zones.geojson"
    if zones.is_file():
        geometry = _zones(zones, _mtime(zones)).to_crs("EPSG:4326").to_json(na="null", drop_id=True)
        vectors.append({"key": "forecast-zones", "label": "Saved patrol zones", "geo": json.loads(geometry), "visible": False})
    render_maps([{"label": "Forest conversion forecast", "rasters": rasters, "vectors": vectors}],
                bounds, boundaries=boundaries)
    with st.expander("How to Read This Forecast", expanded=True):
        st.write("Risk rank compares forest pixels on a 0–100 scale. Ochre marks ranks 80–89 and red marks ranks 90 and above. "
                 "Darker red means higher estimated probability. Darker purple means greater tree disagreement. "
                 "In the combined layer, lighter shades show more disagreement within each risk tier.")
        st.caption(manifest["disclaimer"])
    importance = {DRIVERS[key]: report["driver_importance"][key] for key in DRIVERS if key in report["driver_importance"]}
    st.subheader("Which drivers the forest model used most")
    frame = pd.DataFrame({"Driver": list(importance), "Model importance": list(importance.values())})
    st.vega_lite_chart(frame, {"mark": {"type": "bar", "color": "#3B7A57"},
                              "encoding": {"y": {"field": "Driver", "type": "nominal", "sort": "-x"},
                                           "x": {"field": "Model importance", "type": "quantitative"}}}, use_container_width=True)
    if "d_road" not in report["driver_importance"]:
        st.caption("Road distance is unavailable as a training feature without dated OSM snapshots.")


def _table_row(label, metrics):
    row = {"Cohort or model": label, "Observed pixels": metrics.get("pixels"), "Conversions": metrics.get("positives"),
           "PR-AUC": metrics.get("pr_auc"), "ROC-AUC": metrics.get("roc_auc"), "Brier score": metrics.get("brier_score")}
    for percent, values in metrics.get("top_area", {}).items():
        row[f"Precision at {percent}%"] = values["precision"]
        row[f"Capture at {percent}%"] = values["capture"]
    return row


def _accuracy_tab(report, manifest, root=None):
    if root is not None and (root / "model/forecast_backtest.json").is_file():
        rolling = json.loads((root / "model/forecast_backtest.json").read_text(encoding="utf-8"))
        with st.expander("Rolling temporal backtest", expanded=True):
            if rolling["status"] != "available":
                st.info(rolling["message"])
            else:
                st.caption(rolling["design"])
                st.dataframe([{"Cutoff": period["cutoff"], "Model": model,
                               "ROC-AUC": score["roc_auc"], "PR-AUC": score["pr_auc"],
                               "Precision@5%": score["precision_top_5pct"], "Brier": score["brier_score"]}
                              for period in rolling["periods"] for model, score in period["models"].items()],
                             hide_index=True)
                st.json({str(period["cutoff"]): period["models"]["random_forest"]["reliability"]
                         for period in rolling["periods"]}, expanded=False)
    st.subheader("Data source")
    provenance = manifest.get("provenance", report.get("provenance", "Unknown"))
    settings = manifest.get("stats", {}).get("execution", report.get("execution", {}))
    label = settings.get("training_label_rule", {})
    threshold = label.get("threshold", settings.get("built_prob_threshold"))
    rule = f"Built probability at least {threshold:g}" if threshold is not None else "Dynamic World argmax"
    if label.get("require_persistence", settings.get("persistent_labels", False)):
        rule += " with persistence where follow-up is available"
    st.write(f"**{provenance}** | TRAIN labels use {rule} | TRAIN negative-to-positive ratio {settings.get('neg_ratio', 1)}:1.")
    if settings.get("forecast_model") == PAIRED:
        sample = report["training_cohorts"][0]
        st.write(f"Fitted on the observed 2021–2026 transition with {sample['sampled']:,} spatially thinned samples. "
                 "This archive has no independent three-year validation period.")
        st.caption("Three-year scenario probabilities assume a constant annual conversion rate. "
                   "Tree disagreement summarizes spread in the original five-year model.")
        return
    st.caption("TEST labels use Dynamic World argmax.")
    features = manifest.get("feature_names", report.get("feature_names", []))
    st.write("Forecast predictors")
    st.write(", ".join(features) if features else "Feature names unavailable.")
    st.write("The model was fitted using only outcomes through 2021. Testing covers unseen 3-year periods "
             "2021–2024, 2022–2025, and 2023–2026. Shared locations may appear in multiple test periods.")
    execution = report.get("execution", {})
    if execution.get("fast"):
        st.caption("Development run with reduced sample and tree counts.")
    if execution.get("eval_negative_fraction", 1) < 1:
        st.caption("Metrics estimate full area using a weighted sample of negative pixels.")
    pooled = report["pooled"][MAIN]
    a, b, c = st.columns(3)
    a.metric("Top-10% Area Capture Rate", _metric(pooled.get("top_area", {}).get("10", {}).get("capture"), ".1%"))
    b.metric("PR-AUC", _metric(pooled.get("pr_auc")))
    c.metric("ROC-AUC", _metric(pooled.get("roc_auc")))
    uncertainty = report.get("test_uncertainty", {})
    if uncertainty.get("status") == "ok":
        bounds = uncertainty["models"][MAIN]
        capture = " to ".join(f"{x:.1%}" for x in bounds["capture_top_10"])
        pr = " to ".join(f"{x:.3f}" for x in bounds["pr_auc"])
        roc = " to ".join(f"{x:.3f}" for x in bounds["roc_auc"])
        st.caption(f"95% spatial-block intervals | Capture {capture} | PR-AUC {pr} | ROC-AUC {roc}")
    st.caption("Capture is the fraction of observed conversions found in the highest ranked 10% of evaluated forest area. Cards pool all three periods.")
    st.dataframe([_table_row(row["cohort"], row["models"][MAIN]) for row in report["cohorts"]], hide_index=True)
    with st.expander("Compare Models & Baselines"):
        if execution.get("benchmarks") == "skipped":
            st.info("Benchmark models were skipped for this run.")
        st.dataframe([_table_row(name, scores) for name, scores in report["pooled"].items()
                      if not name.startswith("without_")], hide_index=True)
        st.caption("The Random Forest horizon models and optional ensemble use calibrated probabilities. The standalone benchmarks report raw scores.")
        if report["comparisons_unavailable"]:
            st.caption("Road-only and road-exclusion comparisons require dated historical OSM input.")
    with st.expander("Multi-Horizon vs. 3-Year-Only Gain"):
        st.dataframe([_table_row(name, report["pooled"][name])
                      for name in ("multi_horizon_rf", "three_year_only_rf")], hide_index=True)
        st.write("Calibration reliability")
        st.dataframe(pooled.get("reliability", []), hide_index=True)
        st.write("Gain and lift")
        st.dataframe(pooled.get("gain_lift", []), hide_index=True)
    with st.expander("Feature Ablations & SR/TOA Data Quality"):
        if execution.get("ablations") == "skipped":
            st.info("Feature ablations were skipped for this run.")
        st.dataframe([_table_row(name, scores) for name, scores in report["pooled"].items()
                      if name.startswith("without_")], hide_index=True)
        st.dataframe(report["toa_fallback"], hide_index=True)
        st.write("Spatial block sensitivity with 95% block bootstrap intervals")
        if execution.get("block_sensitivity") == "skipped":
            st.info("Block sensitivity was skipped for this run.")
        st.dataframe([{"Block (m)": row["block_m"], "Status": row["status"],
                       "PR-AUC interval": str((row.get("cluster_bootstrap_ci95") or {}).get("pr_auc", "Unavailable"))}
                      for row in report["block_size_sensitivity"]], hide_index=True)


def _patrol_tab(root, manifest):
    path = root / "forecast_patrol_zones.geojson"
    zones = _zones(path, _mtime(path))
    if zones.empty:
        st.info("There are no priority zones in this forecast.")
        return
    tier = st.radio("Risk tier", ["High Risk", "Medium Risk"], horizontal=True)
    selected = zones.loc[zones["tier"] == tier].head(20)
    st.caption(f"Up to 20 areas in the selected tier. {manifest['disclaimer']}")
    if selected.empty:
        st.info("There are no zones in this tier.")
        return
    table = pd.DataFrame({
        "Rank": selected["priority"],
        "Coordinates": [f"{lat:.5f}, {lon:.5f}" for lat, lon in zip(selected["latitude"], selected["longitude"], strict=True)],
        "3-Year Risk Score": selected["mean_rank"].round(1),
        ("Scenario Probability" if manifest["stats"].get("execution", {}).get("forecast_model") == PAIRED
         else "Calibrated Probability"): selected["mean_probability"].map("{:.2%}".format),
        "Uncertainty": selected["mean_uncertainty"].round(4),
        "Distance to Nearest Road (m)": selected["nearest_road_distance_m"],
        "Distance to Boundary (m)": selected["analysis_boundary_distance_m"].round(0),
    })
    st.dataframe(table, hide_index=True)
    columns = st.columns(4)
    provenance = manifest["provenance"]
    for column, kind, mime in zip(columns, ("GeoJSON", "KML", "GPX", "PDF"), ("application/geo+json",
                                   "application/vnd.google-earth.kml+xml", "application/gpx+xml", "application/pdf"), strict=True):
        label = "1-Page PDF Patrol Brief" if kind == "PDF" else kind
        try:
            boundary = forecast_study_boundary(root, manifest) if kind == "KML" else None
        except (OSError, ValueError) as exc:
            column.warning(f"KML export unavailable: {exc}")
            continue
        column.download_button(label, export_zones(selected, provenance, kind, manifest["inference"], disclaimer=manifest["disclaimer"], boundary=boundary),
                               file_name=f"bannerghatta_{manifest['inference'][0]}_{manifest['inference'][1]}_{provenance.lower()}.{kind.lower()}", mime=mime)


def render_forecast_tabs(tabs=None):
    """Serve precomputed artifacts without importing a fitted model or training in the UI."""
    if tabs is None:
        tabs = st.tabs(TAB_NAMES)
    with tabs[0]:
        value = st.text_input("Forecast results folder", value=os.environ.get("BANNERGHATTA_FORECAST_DIR",
                                                                           str(CACHE_DIR / "forecast-2026-2029")),
                              key="forecast_folder")
    root = Path(value).expanduser()
    try:
        manifest, report = _reports(root, _mtime(root / MANIFEST), _mtime(root / "model/forecast_evaluation.json"))
    except FileNotFoundError:
        for tab in tabs:
            with tab:
                st.info("Choose a results folder containing a completed three-year forecast to view this tab.")
        return
    except (OSError, ValueError, KeyError) as exc:
        for tab in tabs:
            with tab:
                st.error(f"Forecast files could not be opened: {exc}")
        return
    for tab, render in zip(tabs, (lambda: _forecast_tab(root, manifest, report), lambda: _accuracy_tab(report, manifest, root),
                                  lambda: _patrol_tab(root, manifest)), strict=True):
        with tab:
            if manifest["provenance"] == "SYNTHETIC":
                st.warning("SYNTHETIC DATA · Demonstration only. These are simulated observations and results.")
            else:
                st.caption("REAL satellite inputs · Results use satellite-derived reference labels.")
            try:
                render()
            except (OSError, ValueError, KeyError) as exc:
                st.error(f"Forecast layer could not be displayed: {exc}")


@st.cache_data(show_spinner=False)
def _historical_preview(path, version):
    with rasterio.open(path) as src, WarpedVRT(src, crs=WEB_CRS, nodata=NODATA) as geo:
        scale = min(1, 900 / max(geo.height, geo.width))
        data = geo.read(out_shape=(5, max(1, round(geo.height*scale)), max(1, round(geo.width*scale))))
        b = geo.bounds
    return data, leaflet_bounds(b)


def _historical_result(output, archive):
    result = json.loads((output / "period_summary.json").read_text(encoding="utf-8"))
    st.metric("Forest classified as built", f"{result['conversion_ha']:,.2f} ha",
              help=f"{result['conversion_km2']:.4f} km²")
    st.caption(f"{result['polygons']:,} conversion patches across {result['paired_land_cover_ha']:,.1f} ha "
               "with land-cover observations in both seasons.")
    path = output / "historical_change.tif"
    data, bounds = _historical_preview(path, _mtime(path))
    options = ["Before vs. after NDVI", "Change in NDVI", "Change in NDBI", "Forest to built",
               "NDVI change per year"]
    layer = st.radio("Historical map layer", options, horizontal=True)
    if layer == options[0]:
        split = st.slider("Before / after divider (%)", 0, 100, 50)
        values = data[1].copy()
        col = round(values.shape[1] * split / 100)
        values[:, :col] = data[0, :, :col]
        st.caption(f"Left: {result['start_year']} · Right: {result['end_year']} · Green indicates higher NDVI.")
    elif layer == options[4]:
        years = result["end_year"] - result["start_year"]
        values = np.where(data[2] == NODATA, NODATA, data[2] / years)
        st.caption(f"NDVI difference divided by {years} years between the two dry-season snapshots.")
    else:
        values = data[options.index(layer)+1]
        if layer in options[1:3]:
            st.caption("Brown indicates a decrease, cream little change, and green an increase.")
    rgba = np.zeros((*values.shape, 4), dtype="uint8")
    valid = np.isfinite(values) & (values != NODATA)
    if layer == options[3]:
        rgba[valid & (values == 1)] = [184, 58, 45, 255]
        st.caption("Red marks a change from the trees class to the built class.")
    else:
        limits = [-1, 0, 1] if layer == options[0] else [-.5, 0, .5]
        for i, colors in enumerate(((140, 241, 25), (72, 234, 113), (47, 209, 66))):
            rgba[valid, i] = np.interp(values[valid], limits, colors)
        rgba[valid, 3] = 255
        if layer == options[0] and 0 < col < values.shape[1]:
            rgba[:, col] = [30, 30, 30, 255]
    polygon_file = output / "forest_to_built.geojson"
    polygons = polygon_file.read_bytes()
    map_key = ("ndvi", "dndvi", "dndbi", "forest_to_built", "ndvi_rate")[options.index(layer)]
    vectors = [{"key": "built", "label": "Trees-to-built transition polygons", "geo": json.loads(polygons)}] if layer == options[3] else []
    boundaries = read_boundaries(output / "aoi_boundaries.geojson", archive / "aoi_boundaries.geojson")
    render_maps([{"label": "Historical dry-season comparison",
                  "rasters": [map_raster(rgba, bounds, map_key, layer)], "vectors": vectors}],
                bounds, boundaries=boundaries)
    st.download_button("Download conversion polygons", polygons, file_name=polygon_file.name)
    st.caption(f"Full-resolution GeoTIFF and polygons: {output.resolve()}")


def render_local_workspace():
    archive = Path(st.text_input("Local data folder", os.environ.get("BANNERGHATTA_DATA_DIR", "data/bannerghatta_local"))).expanduser()
    try:
        years = cached_years(archive)
        forecast_years = local_forecast_years(archive)
        metadata = json.loads((archive / "download_manifest.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        st.info("Download the archive to this folder first. See docs/LOCAL_DATA_SETUP.md.")
        return
    except (ValueError, OSError) as exc:
        st.error(str(exc))
        return
    identity = hashlib.sha256(json.dumps([str(archive.resolve()), metadata["years"], metadata.get("vectors")],
                                         sort_keys=True).encode()).hexdigest()[:16]
    runs = Path("outputs/local_runs") / identity
    st.caption(f"{metadata['provenance']} · 10 m · EPSG:32643 · January–April dry-season composites")
    history, forecast = st.tabs(["Historical change screening", "Three-year forecast"])
    with history:
        if len(years) < 2:
            st.info("Download at least two years to compare seasons.")
        else:
            c1, c2 = st.columns(2)
            start_options = years[:-1]
            start = c1.selectbox("Start year", start_options,
                                 index=start_options.index(PAIR_YEARS[0]) if PAIR_YEARS[0] in start_options else 0)
            end_options = [year for year in years if year > start]
            end = c2.selectbox("End year", end_options, index=len(end_options) - 1)
            st.caption("Each year represents its January–April composite.")
            output = runs / f"screen-{start}-{end}"
            try:
                if st.button("Compare seasons") and not (output / "period_summary.json").is_file():
                    with st.spinner("Computing differences and conversion polygons"):
                        screen_period(archive, output, start, end)
                if (output / "period_summary.json").is_file():
                    _historical_result(output, archive)
            except (ValueError, OSError) as exc:
                st.error(str(exc))
    with forecast:
        if not forecast_years:
            st.info("Download the 2021 and 2026 seasons to generate a forecast from the local archive.")
            return
        paired = forecast_years == PAIR_YEARS
        allowed = [year for year in forecast_years if year >= 2021]
        base = st.selectbox("Forecast base year", allowed, index=len(allowed)-1)
        st.subheader(f"{base} → {base+3}")
        if paired:
            st.caption("Two snapshots are available. The model uses 2021–2026 change to project a three-year scenario.")
            if base == PAIR_YEARS[0]:
                st.caption("This retrospective map uses the 2026 outcome for fitting. The optional overlay shows the observed 2021–2026 interval.")
        fast = st.checkbox("Fast model fit" if paired else "Fast model evaluation", value=True)
        preset = "fast" if fast else "full"
        output = runs / f"forecast-{base}-{base+3}-{'paired-' if paired else ''}{preset}"
        try:
            if st.button("Generate forecast") and not (output / MANIFEST).exists():
                with st.spinner("Fitting the Random Forest and generating maps from local imagery"):
                    fit = run_paired_forecast if paired else run_forecast
                    fit(archive, output, base_year=base, fast=fast)
            if (output / MANIFEST).exists():
                manifest, report = _reports(output, _mtime(output / MANIFEST), _mtime(output / "model/forecast_evaluation.json"))
                _forecast_tab(output, manifest, report, archive=archive)
                with st.expander("Accuracy and held-out evaluation"):
                    _accuracy_tab(report, manifest, output)
                with st.expander("Patrol priorities and downloads"):
                    _patrol_tab(output, manifest)
                st.caption(f"Saved forecast: {output.resolve()}")
        except (ValueError, OSError) as exc:
            st.error(str(exc))


if __name__ == "__main__":
    st.set_page_config(page_title="Bannerghatta local archive", layout="wide")
    st.title("Bannerghatta Forest Monitor")
    render_local_workspace()
