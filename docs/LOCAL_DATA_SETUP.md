# Bannerghatta offline data

The default archive downloads January–April dry-season composites for **2021 and 2026**, plus one set of static layers. Run screening and the two-season Random Forest scenario locally after the download. An ISO date such as `2021-03-01` selects the cached 2021 composite. Exact day or month windows require separate imagery.

## 1. Set up Earth Engine and preview the download

Run these commands in PowerShell from `D:\MINI PROJECT`. If the project already has a working virtual environment, begin with the project ID.

```powershell
Set-Location 'D:\MINI PROJECT'
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:GEE_PROJECT_ID = "argon-depot-515614-t3"
.\.venv\Scripts\earthengine.exe authenticate
.\.venv\Scripts\python.exe download_bannerghatta_data.py --dry-run
```

Your Google Cloud project must have the Earth Engine API enabled and be registered for Earth Engine. The credentials saved by the CLI must have access to that project. [Earth Engine authentication guide](https://developers.google.com/earth-engine/guides/auth)

## 2. Download the archive

```powershell
.\.venv\Scripts\python.exe download_bannerghatta_data.py --data-dir data/bannerghatta_local --years 2021 2026 --buffer-km 5
```

Repeat the same command after an interruption. Completed files for other years in the same folder remain available. The first run depends on Earth Engine and Overpass response times. Follow the saved tile counts for progress. The downloader checks written GeoTIFFs, keeps completed tiles of unfinished products, and records each completed season in `download_manifest.json`. Annual requests use tiles up to 256 × 256 pixels. The downloader subdivides a tile if Earth Engine times out or reports a size limit. The progress bar counts only tiles that intersect the study area and shows how many it reused and the time since each season's tile phase began. Use `--tile-workers 1` to run downloads sequentially.

The boundary lookup uses a WDPA National Park record when available. At verification, the current Earth Engine WDPA collection lacked the matching National Park record. The fallback selects Bannerghatta National Park from the State Forest Department data distributed in the GatiShakti dataset. Its projected polygon measured 265.4 km², and the government lists 260.51 km². For a locally vetted boundary, include `--park-boundary path/to/bannerghatta.geojson` when creating a new archive. The buffer defines the study area. [GatiShakti data listing](https://yashveeeeeeer.github.io/india-geodata/#environment) · [MoEFCC committee record](https://www.moef.gov.in/uploads/2017/06/Minutes%20of%2024th%20ESZ%20Expert%20Committee.pdf#page=46)

| Output | Contents |
| --- | --- |
| `bannerghatta_boundary.geojson` | Park polygon and buffered area used by both workflows |
| `osm_roads.geojson`, `osm_settlements.geojson` | Current mapped features from an area extending beyond the study buffer |
| `dist_to_roads.tif`, `dist_to_settlements.tif` | Euclidean distances. Pixels where the nearest feature cannot be established within the surveyed extent are masked. |
| `sentinel2_YEAR.tif` | B2, B3, B4, B8, B11, B12, NDVI, NBR, NDBI, and an SR/TOA flag keyed to B8 |
| `dynamic_world_YEAR.tif` | Most frequent label and mean built and trees probabilities |
| `srtm_terrain_10m.tif` | SRTM elevation, slope, and aspect |
| `esa_worldcover_2020_10m.tif`, `forest_mask.tif`, `water_mask.tif` | ESA WorldCover 2020 and its tree-cover and permanent-water masks |
| `hansen_gfc_10m.tif` | Hansen v1.11 canopy cover in 2000 and loss year through 2023 |
| `forecast_annual/annual_YEAR.tif` | Forecast-ready bands, including NASADEM terrain, CHIRPS prior-year rain anomaly, model land-cover labels, and per-band reflectance provenance |
| `download_manifest.json`, `forecast_inputs.json` | Area, grid, provenance, completed seasons, and the input schema for the forecast |

Sentinel‑2 surface reflectance uses the SCL mask. In 2016–2018, missing pixels can use TOA reflectance masked by QA60 and matched Dynamic World coverage. Read the per-year manifest counts before comparing early seasons. The rasters share a 10 m UTM Zone 43N grid. Resampled inputs retain the detail of their native resolution. Current OSM roads can inform patrol exports. Forecast training uses road distance only when a separate dated road history is supplied. Map data © OpenStreetMap contributors. [Sentinel‑2 SR](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) · [Sentinel‑2 TOA](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_HARMONIZED) · [Dynamic World](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1) · [OpenStreetMap attribution](https://www.openstreetmap.org/copyright)

## 3. Run the analysis offline

Compare the two cached seasons for changes in NDVI, NDBI and forest-to-built area. The optional ISO dates select the corresponding seasonal composites.

```powershell
.\.venv\Scripts\python.exe forecast_pipeline.py --mode local --screen --output outputs/screen-2021-2026
.\.venv\Scripts\python.exe forecast_pipeline.py --mode local --screen-start-date 2021-02-01 --screen-end-date 2026-03-01 --output outputs/screen-selected-dates
```

Generate the 2026–2029 scenario or reconstruct 2021–2024. Omit `--forecast-base-year` to use 2026. Use a new output folder per run.

```powershell
.\.venv\Scripts\python.exe forecast_pipeline.py --mode local --output outputs/forecast-2026-2029 --forecast-base-year 2026 --fast
.\.venv\Scripts\python.exe forecast_pipeline.py --mode local --output outputs/forecast-2021-2024 --forecast-base-year 2021 --fast
```

The paired Random Forest fits changes observed from 2021 to 2026 using predictors dated through the 2021 baseline. It scores standing forest at the selected baseline. A constant annual hazard converts its five-year estimates into three-year scenario probabilities. The model uses predictors available at both baselines. The historical map also shows the two-point NDVI rate, which cannot be used to train a model at the 2021 baseline because it uses 2026 imagery.

The 2021–2024 output is a retrospective scenario fitted with 2026 outcomes. Its optional blue overlay shows observed change during 2021–2026. The two-season archive cannot measure accuracy in 2024. For the full multi-horizon model and independent held-out periods, download explicitly with `--years 2016-2026`.

## 4. Open the offline app

```powershell
$env:BANNERGHATTA_DATA_DIR = "data/bannerghatta_local"
.\.venv\Scripts\python.exe -m streamlit run forecast_ui.py
```

You can also run `app.py` with Streamlit and choose **Local annual archive** under **Input data**.

- In **Historical change screening**, select two years and choose **Compare seasons**. Move the divider to compare their NDVI. Select another layer to see changes in NDVI, NDBI, or mapped trees-to-built transitions. Hover over a conversion polygon to see its area.
- In **Three-year forecast**, select a baseline and choose **Generate forecast**. Inspect risk, scenario probability, tree disagreement, and patrol areas. For the 2021 baseline, enable **Overlay observed 2021–2026 change** to compare the different periods.



If both public Overpass endpoints are busy, rerun the same download command. You can point the downloader to another Overpass interpreter using `$env:BANNERGHATTA_OVERPASS_URL = "https://your-overpass-host/api/interpreter"`. The manifest records the OSM snapshot file timestamps.


For a local OSM extract, download the [Geofabrik Southern Zone PBF](https://download.geofabrik.de/asia/india/southern-zone.html). With Osmium Tool installed, clip a rectangle covering the park and the full distance halo, then convert the subset to OSM XML. The following rectangle covers the default park outline and 5 km buffer plus the distance halo.

```text
osmium extract --strategy complete_ways --bbox 77.35,12.25,77.75,12.96 southern-zone-latest.osm.pbf -o bannerghatta.osm.pbf
osmium cat bannerghatta.osm.pbf -o bannerghatta.osm
```

Repeat the downloader command with `--osm-xml bannerghatta.osm`. Completed imagery and OSM layers can be reused.
