# Bannerghatta Forest Monitor

A local research viewer for the Bannerghatta project’s saved satellite screening, susceptibility, forecast, evaluation and field outputs.

## Start on Windows

From the existing project checkout with its dependencies installed:

```powershell
cd "C:\Users\kalya\Documents\Codex\2026-11-23\files-pasted-by-the-user-build"
.\.venv\Scripts\python.exe -B web_ui\serve_ui.py
```

Open [the local viewer](http://127.0.0.1:8765/). Keep the terminal open while you use it. Press Ctrl+C in that terminal to stop it. Use `--port 8766` if the default port is occupied.

The viewer uses Python 3.11 or newer and the repository dependencies, including NumPy, Rasterio, Pillow, GeoPandas and Matplotlib. Install them in a Python environment if needed:

```powershell
python -m pip install -r requirements.txt
python -B web_ui/serve_ui.py
```

On Linux or macOS, use `.venv/bin/python -B web_ui/serve_ui.py` from the checkout.

## Open existing results

The app scans `.cache`, `outputs`, and `work` for compatible results. Use **Start year** and **End year** to choose a historical comparison. Predictive pages use **Forecast year**. The viewer opens the matching saved result and includes the selection in the URL. To include demonstration results in the available years, open the viewer with `?demo=1`.

To open a single saved run or include several output folders:

```powershell
.\.venv\Scripts\python.exe -B web_ui\serve_ui.py --output ".cache\runs\6ed6d6d6d8246ee4" --output ".cache\forecast-final-default"
```

## Map backgrounds

The viewer and Streamlit both use bundled Leaflet. Use **Basemap** to switch between Light / Minimal (muted OpenStreetMap), Esri World Imagery, and OpenTopoMap. The view falls back to saved local roads and places when map tiles are unavailable. Saved project layers and the map legend work offline.

To use CARTO Positron for **Light / Minimal**, set `BANNERGHATTA_CARTO_BASEMAP_KEY` before starting the viewer or Streamlit. Use a CARTO key issued for browser basemap requests from localhost. [CARTO basemap keys](https://carto.com/basemaps/apikey/)

Fresh Earth Engine ingestion requires the original project’s online workflow. For a new analysis run, new reviewer inputs, or other workspace operations, use the original application.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Choose **Forecast results folder** in Streamlit to open existing forecast outputs there. For missing layers, check the selected run’s Downloads and configuration. Completed real forecast results appear once a compatible forecast manifest and outputs exist in an approved folder. If a run marker is malformed, rerun the original export workflow into a separate folder or point the viewer at a complete run.

## Architecture

The server binds to loopback and serves a buildless HTML, CSS and JavaScript application with locally bundled Leaflet. It discovers supported artifacts by their metadata, validates forecast generations, and reads only named output contracts. Large layers load when selected. GeoTIFF and saved index arrays are reprojected to Web Mercator for browser display. Downloads retain native analysis resolution.

Reading existing files is the default. The Python adapter handles projections and traceable display calculations and calls the original export helpers for field documents and selected evidence. A static file server alone could not reproject GeoTIFFs or safely restrict access to a selected run. A separate model API would duplicate the analysis pipeline and require wider access.

The legacy controls for new runs and reviewer submissions are available in Streamlit. See [the feature mapping](FEATURE_MAPPING.md), [data provenance](DATA_SOURCES.md), and [verification report](VERIFICATION_REPORT.md).
