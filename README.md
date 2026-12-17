# VayuNetra — Hyperlocal Air Quality, Satellite & Urban Cooling Platform

[![Team 14](https://img.shields.io/badge/Team%2014-Victor%20Von%20Doom-7c3aed)](#team-details)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Pytest-74%20Passed-16a34a)](#11-usage-instructions)
[![Dashboard](https://img.shields.io/badge/UI-Starlette%20%2B%20Plotly-0284c7)](#4-dashboard-modules)
[![License Data](https://img.shields.io/badge/MARS--S2L-CC%20BY--NC--SA%204.0-64748b)](#12-data--model-credits)

---

## Team Details

| Field | Details |
| :--- | :--- |
| **Team Number** | **14** |
| **Team Name** | **Victor Von Doom** |
| **Team Members** | **S Mehanath**, **Sreehari S**, **Tom Boby Alex**, **Nanda Krishnan** |
| **Track / Theme** | **HYPERLOCAL AIR QUALITY MONITORING, PREDICTION AND EARLY WARNING** |
| **GitHub Repository** | [https://github.com/SREEHARIS16/airlens](https://github.com/SREEHARIS16/airlens) |

---

## Project Overview and Description

### Problem Statement — **HYPERLOCAL AIR QUALITY MONITORING, PREDICTION AND EARLY WARNING**

Air pollution can vary sharply across neighbourhoods, busy roads, construction zones, and residential areas, yet official monitoring stations remain sparse—leaving communities blind to localized spikes and upcoming shifts. Understanding both current micro-level conditions and near-term trends is critical for helping residents and city planners take timely protective action before air quality deteriorates.

**VayuNetra** bridges sparse ground monitoring stations using spatial interpolation, local probabilistic 48-hour AI forecasting, meteorological dispersion modeling, multi-satellite Earth observation, urban cooling optimization, and a tool-grounded AI assistant served in a single dashboard (`http://localhost:8501`).

### Key Functionalities

1. **Hyperlocal Estimation & Hotspot Intelligence (`spatial.py`):** Estimates current and 48-hour PM2.5, PM10, and PM-based AQI across unmonitored Bengaluru neighbourhoods (*Indiranagar, Koramangala, Whitefield, Electronic City, HSR Layout, Malleswaram, Yelahanka*, or custom coordinates) via Inverse Distance Weighting (IDW), complete with nearest-monitor distance confidence badges, city-wide hotspot leaderboard, and monitoring blind-spot detection.
2. **48-Hour Predictive Modeling & Downwind Dispersion (`predict.py`, `evaluate.py`, `weather.py`):** Runs local pretrained **Chronos-Bolt** (`0.1 / 0.5 / 0.9` quantiles) to forecast 48-hour PM2.5/PM10 and CPCB AQI, overlays **Open-Meteo** wind vectors, stagnation risk, and interactive `2–6h` downwind dispersion cones, and compares route exposure across travel corridors.
3. **Actionable Early Warnings & Dual-Mode Advisories (`spatial.py`, `services/chatbot.py`):** Triggers threshold alerts when predicted AQI reaches `Poor` or worse, extracts the cleanest 3-hour outdoor window and worst hours to avoid for residents, surfaces 30-day rush-hour patterns for city planners, and provides a grounded **NVIDIA NIM AI Assistant** for instant neighbourhood queries.
4. **Satellite Trace Gases, Methane Screening & Urban Cooling (`services/gases.py`, `services/methane.py`, `services/cooling.py`):** Extends monitoring from space with **Sentinel-5P** trace gas anomaly mapping (`NO2`, `CO`, `SO2`, `CH4`), **MARS-S2L** methane plume segmentation, and a 16-zone **Area Comfort Score** + Top 10 urban cooling & tree-planting candidate planner (`Landsat 8/9` + `Dynamic World` + `OSM Overpass` + `WorldPop`).

## Limitations
- Areas without stations are distance-based estimates.
- Station and satellite data can be hours or days old.
- AQI is based on PM only.
- Methane detections and cooling sites need ground verification.

> **Data integrity:** VayuNetra does not generate fake sensor data. Gaps of
> 3 hours or less are interpolated, longer gaps stay empty, and values for
> unmonitored areas are clearly labelled estimates.

---

## Table of Contents

1. [End-to-End System Architecture & Step-by-Step Workflow](#1-end-to-end-system-architecture--step-by-step-workflow)
2. [Product Walkthrough Demo](#2-product-walkthrough-demo)
3. [Measured Evaluation Results](#3-measured-evaluation-results)
4. [Dashboard Modules](#4-dashboard-modules)
5. [48-Hour Air Quality Forecasting & Hyperlocal Intelligence](#5-48-hour-air-quality-forecasting--hyperlocal-intelligence)
6. [Satellite Trace Gases & Methane Plume Detection](#6-satellite-trace-gases--methane-plume-detection)
7. [Area Comfort Score & Urban Cooling Sites Planner](#7-area-comfort-score--urban-cooling-sites-planner)
8. [VayuNetra AI Assistant (NVIDIA NIM Cloud)](#8-vayunetra-ai-assistant-nvidia-nim-cloud)
9. [Project Structure](#9-project-structure)
10. [Setup and Installation Instructions](#10-setup-and-installation-instructions)
11. [Usage Instructions](#11-usage-instructions)
12. [Data & Model Credits](#12-data--model-credits)

---

## 1. End-to-End System Architecture & Step-by-Step Workflow

![VayuNetra: From Data to Action — Illustrated System Explanation](./docs/images/system-overview.jpg)

### Step-by-Step Project Procedure / Workflow

1. **Step 1 — Ground & Weather Ingestion:** Discover active Bengaluru OpenAQ v3 monitors (`fetch.py`), clean 30 days of UTC hourly PM2.5/PM10 readings (interpolating only gaps `<= 3h`), and fetch aligned hourly + 48-hour meteorological forecasts from Open-Meteo (`weather.py`).
2. **Step 2 — Probabilistic 48-Hour Forecasting & Evaluation:** Run local **Amazon Chronos-Bolt** (`./chronos-bolt-small`) to generate `q10 / q50 / q90` PM2.5 & PM10 predictions (`predict.py`), evaluate against a Same-Hour-Yesterday persistence baseline without future leakage (`evaluate.py`), and map 24h rolling averages (`>= 16/24` valid hours) to **CPCB India AQI**.
3. **Step 3 — Hyperlocal IDW Estimation, Cones & Corridor Routing:** Interpolate real-time and 48h predicted PM across unmonitored neighbourhoods (`spatial.py`), rank active hotspots and monitoring blind spots, draw `2–6h` wind drift dispersion cones, and compare multi-stop commute routes.
4. **Step 4 — Spaceborne Satellite & Plume Analytics:** Query Google Earth Engine for Sentinel-2 L2A imagery (`services/earth_engine.py`), Sentinel-5P `NO2/CO/SO2/CH4` 12-month history & Median/MAD anomalies (`services/gases.py`), and run **UNEP IMEO MARS-S2L** methane plume segmentation (`services/methane.py`).
5. **Step 5 — Urban Heat & Area Comfort Zoning:** Combine Landsat 8/9 `ST_B10` surface heat (`50%`), Hyperlocal PM (`30%`), and Sentinel-5P `NO2/CO` (`20%`) across 16 Bengaluru zones, while screening bare/grass/shrub parcels via Dynamic World, OpenStreetMap Overpass, and WorldPop 500m exposure (`services/cooling.py`).
6. **Step 6 — Interactive Visualization & Grounded AI Assistant:** Serve all maps, charts, early warnings, cleanest 3-hour outdoor windows, and the tool-calling **NVIDIA NIM** AI Assistant through the Starlette/Plotly dashboard (`app.py`).

---

## 2. Product Walkthrough Demo

![VayuNetra Product Walkthrough](./docs/demo/vayunetra-demo.gif)

> **Inline Preview Above** (4.08 MB animated walkthrough) • **[Watch / Download Full HD MP4 with Audio (2m 30s, 5.19 MB)](./docs/demo/vayunetra-demo.mp4)** — Covers station forecasts, Hyperlocal IDW & route exposure, Sentinel-2 Satellite View, Sentinel-5P Trace Gases, MARS-S2L Methane Plumes, Cooling Sites Area Comfort Score, and the AI Assistant.

---

## 3. Measured Evaluation Results

### A. 48-Hour Forecast Backtest (`BTM Layout, Bengaluru - CPCB`, Station `5548`)
Evaluated across **4 non-overlapping 48-hour windows** from **`2026-12-09` to `2026-12-16` (UTC)** with strict cutoff slicing (zero future leakage) against a Same-Hour-Yesterday persistence baseline:

| Pollutant | Chronos-Bolt MAE | Baseline MAE | Improvement |
| :--- | :---: | :---: | :---: |
| **PM2.5** (`µg/m³`) | **3.31** | 4.62 | **28.3%** |
| **PM10** (`µg/m³`) | **8.81** | 11.43 | **22.9%** |

### B. Hide-One-Station (Leave-One-Out) Spatial IDW Cross-Validation
Holding out each of **7 active Bengaluru stations** and estimating its reading from the remaining stations via Inverse Distance Weighting (`power = 2`):
- **Overall IDW Error:** **12.29 µg/m³** MAE (PM2.5) and **18.00 µg/m³** MAE (PM10).
- **Sensitivity to Station Density:** Error drops to **0.9 µg/m³** (PM2.5) at *Silk Board* (`3.04 km` to nearest monitor) and rises to **16.8 µg/m³** (PM2.5) / **47.0 µg/m³** (PM10) at *Shivapura_Peenya* (`8.45 km` to nearest monitor).

### C. MARS-S2L Methane Plume Benchmark (`6` Verified Test Scenes)
Evaluated across the 3 plume and 3 no-plume clear Sentinel-2 test scenes in `demo_samples/`:
- **Plume Hits (True Positives):** **3 / 3** (`Algeria A_10`: score `0.9995`, `149,000 m²`; `Bahrain BHR_f54bkpmue`: score `0.9993`, `362,100 m²`; `China CHN_qq82d97ox`: score `0.9964`, `624,300 m²`).
- **False Alarms (False Positives):** **0 / 3** (`Libya`: `0.0038`; `Algeria ALG_EMIT_002`: `0.0014`; `UAE ARE_f5neiweem`: `0.0024` — **0 missed plumes, 0 false alarms**).

---

## 4. Dashboard Modules

| View | Purpose | Core Files |
| :--- | :--- | :--- |
| **Air Quality** | Live OpenAQ station PM2.5/PM10, gap shading, 7-day completeness %, Chronos-Bolt 48h forecast (`0.1 / 0.5 / 0.9`), CPCB `PM-based AQI (estimated)`, rolling backtest | `fetch.py`, `predict.py`, `aqi.py`, `evaluate.py`, `services/air_quality.py` |
| **Hyperlocal Map** | IDW PM2.5/PM10 & 48h AQI estimation across Bengaluru neighbourhoods, distance confidence badges, hotspot leaderboard, blind spots, downwind drift cone, corridor route comparison | `spatial.py`, `services/air_quality.py` |
| **Weather & Plan** | Open-Meteo hourly & 48h temperature, humidity, precipitation, and wind; stagnation/dispersion risk; cleanest 3-hour outdoor window; 30-day rush-hour profile | `weather.py`, `spatial.py` |
| **Satellite View** | Most recent cloud-filtered Sentinel-2 L2A (`COPERNICUS/S2_SR_HARMONIZED`, B4/B3/B2) true-color pass for Bengaluru presets with acquisition date and image age | `services/earth_engine.py` |
| **Cooling Sites** | 16-zone interactive **Bengaluru Area Comfort Score** map (`Heat 50% + Air 30% + Gases 20%`) + Top 10 urban cooling & open-parcel candidate sites (`>= 0.5 ha`) | `services/cooling.py`, `services/plot_builders.py` |
| **Trace Gases** | Sentinel-5P `NO2`, `CO`, `SO2`, and `CH4` column maps, click-to-scan custom circles (`3–35 km`), 12-month history, valid-pixel coverage %, and rolling 30-day Median/MAD z-score anomalies | `services/gases.py` |
| **Methane Plumes** | **UNEP IMEO MARS-S2L** segmentation across **Verified** scenes, custom **GeoTIFF Upload**, and **Recent** Sentinel-2 L1C + Sentinel-5P screening | `services/methane.py`, `services/marss2l_worker.py`, `services/marss2l_recent_worker.py` |
| **AI Assistant** | Cloud **NVIDIA NIM** (`nvidia/nemotron-3.5-super-vl-120b-a12b`) tool-calling chatbot querying live OpenAQ, Open-Meteo, Sentinel-5P, MARS-S2L, and cooling site results | `services/chatbot.py` |

---

## 5. 48-Hour Air Quality Forecasting & Hyperlocal Intelligence

![VayuNetra: 48-Hour Air Quality Forecasting](./docs/images/forecasting-pipeline.jpg)

1. **OpenAQ v3 Ingestion (`fetch.py`)**: Discovers active Bengaluru stations reporting PM2.5 and PM10 in the last 24h, handles pagination/rate-limits/duplicates over 30 days of hourly history, interpolates short gaps of `<= 3 hours`, leaves longer outages empty with shaded bands, and reports 7-day data completeness `%`.
2. **Chronos-Bolt Quantile Forecasting (`predict.py`)**: Runs local `./chronos-bolt-small` on CUDA (RTX 3050 if available) or CPU to predict `0.1`, `0.5`, and `0.9` quantiles over 48 hours, clipped to `>= 0`.
3. **CPCB Breakpoints (`aqi.py`)**: Computes 24-hour sub-indices only when **at least 16 of 24 valid hours** exist (`else Insufficient data`), returning `PM-based AQI (estimated)` with official Indian AQI categories.
4. **Hyperlocal IDW, Drift Cones & Routes (`spatial.py`)**: Estimates pollution between stations, flags blind spots, overlays `2–6 hour` Open-Meteo downwind drift cones, and compares travel-corridor exposure.

---

## 6. Satellite Trace Gases & Methane Plume Detection

![VayuNetra: How We Detect Gases from Space](./docs/images/satellite-gas-detection.jpg)

- **Sentinel-5P Trace Gases (`services/gases.py`)**: Queries **OFFL L3** `NO2`, `CO`, `SO2` (`mol/m²`) and `CH4` (`ppb`) over Bengaluru presets or custom click-to-scan circles (`3–35 km`). Tracks 12-month daily trends, valid-pixel coverage `%`, and 30-day rolling prior Median/MAD z-score anomalies. Column values are never converted to ground AQI.
- **MARS-S2L Methane Plume Screening (`services/methane.py`)**: Runs official **UNEP IMEO MARS-S2L** (`MARSS2L_20250326`) inside an isolated `.venv_marss2l` environment via one shared `run_methane_inference()` entrypoint across **Verified** benchmarks, **GeoTIFF Upload**, and **Recent** Sentinel-2 L1C + Sentinel-5P + wind scans (`ERA5-Land` with `Open-Meteo` fallback). Detections are strictly labeled **`"Possible methane plume, needs verification"`**.

---

## 7. Area Comfort Score & Urban Cooling Sites Planner

![System Architecture: Area Comfort Score Pipeline](./docs/images/area-comfort-architecture.jpg)

- **16-Zone Comfort Grid (`services/cooling.py`, `services/plot_builders.py`)**: Combines **Heat (50%)** from cloud-masked Landsat 8/9 C02 T1_L2 March–May `ST_B10` (`ST_B10 * 0.00341802 + 149.0 - 273.15`), **Air (30%)** from OpenAQ IDW PM2.5 within `12 km`, and **Gases (20%)** from Sentinel-5P 30-day `NO2 & CO` on a `0–100` scale (`Good >= 70`, `Fair 45–69`, `Poor < 45`). Zones missing any required component display **`Area Comfort Score: N/A`** (`No Score: Missing required data component`).
- **Top 10 Candidate Cooling Sites (`>= 0.5 ha`)**: Filters `GOOGLE/DYNAMICWORLD/V1` (`bare`, `grass`, `shrub_and_scrub` in `>= 75%` of months across `>= 8` valid months), excludes mapped water, roads, buildings, parks, playgrounds, and farmland via OpenStreetMap Overpass, and ranks patches using **50% Heat + 30% WorldPop 500m Population + 20% Patch Area** alongside Sentinel-2 visual check thumbnails (`Candidate site, needs ground check`).

---

## 8. VayuNetra AI Assistant (NVIDIA NIM Cloud)

- Unlike the local **Chronos-Bolt** and **MARS-S2L** models, **VayuNetra AI Assistant** (`services/chatbot.py`) calls **NVIDIA's cloud API** (`nvidia/nemotron-3.5-super-vl-120b-a12b`) using live tool-calling over OpenAQ, Open-Meteo, Sentinel-5P, MARS-S2L, and Cooling Sites outputs.

---

## 9. Project Structure

```text
vayunetra/
├── app.py                        # Starlette + Uvicorn web server & JSON API routes (port 8501)
├── fetch.py                      # OpenAQ v3 station discovery, 30d hourly ingestion & <=3h gap cleanup
├── predict.py                    # Local Chronos-Bolt 48h quantile forecasting (CUDA / CPU)
├── aqi.py                        # Official CPCB India PM breakpoints & >=16/24h completeness check
├── evaluate.py                   # Rolling no-leakage 48h backtest vs Same-Hour-Yesterday baseline
├── spatial.py                    # Hyperlocal IDW, blind spots, downwind cones & clean-air routes
├── weather.py                    # Open-Meteo hourly weather & stagnation/dispersion risk index
├── services/
│   ├── air_quality.py            # Cached station/hyperlocal/weather/route payload orchestration
│   ├── earth_engine.py           # Google Earth Engine auth & Sentinel-2 L2A true-color fetcher
│   ├── gases.py                  # Sentinel-5P NO2/CO/SO2/CH4 fetcher, KDE grids & MAD z-scores
│   ├── methane.py                # MARS-S2L Verified, Upload & Recent modes + S5P screening
│   ├── marss2l_worker.py         # Isolated subprocess worker for Verified & Upload MARS-S2L
│   ├── marss2l_recent_worker.py  # Isolated subprocess worker for Recent Sentinel-2 L1C pipeline
│   ├── cooling.py                # Landsat LST, Dynamic World, OSM Overpass, WorldPop & Comfort Zones
│   ├── plot_builders.py          # Server-side Plotly JSON builders (heatmaps, cones, comfort zones)
│   └── chatbot.py                # NVIDIA NIM cloud tool-calling assistant
├── templates/index.html          # Main 8-tab responsive web UI shell
├── static/
│   ├── styles.css                # Clean Bento card design system & floating comfort card UI
│   └── app.js                    # Interactive Plotly bindings, custom circles, filters & chat drawer
├── docs/
│   ├── images/                   # Architecture & remote sensing pipeline diagrams
│   └── demo/                     # Walkthrough preview GIF & MP4 (vayunetra-demo.gif / .mp4)
├── demo_samples/                 # Ready-to-upload GeoTIFF sets (3 plume, 3 no-plume) for demos
├── .env.example                  # Template for OPENAQ_API_KEY, GEE_PROJECT, and NVIDIA_API_KEY
└── test_*.py                     # Automated pytest suite (74 tests)
```

---

## 10. Setup and Installation Instructions

### 1. Clone & Configure Environment Variables
Clone the repository and copy `.env.example` to `.env` (`.env` is gitignored):

```powershell
git clone https://github.com/SREEHARIS16/airlens.git
cd airlens
Copy-Item .env.example .env
```

Fill `.env` with your credentials:

```env
OPENAQ_API_KEY=your_openaq_v3_api_key_here
GEE_PROJECT=your_registered_gee_cloud_project_id
NVIDIA_API_KEY=your_nvidia_nim_api_key_here
```

Authenticate Google Earth Engine once on your machine:

```powershell
earthengine authenticate
```

### 2. Python Environments & Local Weights
Main environment (`.venv`, Python 3.12):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Isolated MARS-S2L worker environment (`.venv_marss2l`, Python >= 3.12):

```powershell
python -m venv .venv_marss2l
.\.venv_marss2l\Scripts\pip.exe install marss2l
```

Local model weights *(not committed to Git due to file size)*:
- **Chronos-Bolt**: Place `amazon/chronos-bolt-small` (`config.json`, `model.safetensors`) inside `./chronos-bolt-small/`.
- **MARS-S2L**: Place `MARSS2L_20250326` (`best_epoch`, `config_experiment.json`) inside `./MARS-S2L/trained_models/MARSS2L_20250326/` (from Hugging Face `UNEP-IMEO/MARS-S2L`).

## 11. Usage Instructions

### Run Automated Tests (`74` checks)

```powershell
.\.venv\Scripts\pytest.exe -v
```

### Start & Use the Application

```powershell
.\.venv\Scripts\python.exe app.py
```

Open **[http://localhost:8501](http://localhost:8501)** in your browser and explore each module from the left navigation rail:
1. **Air Quality:** Pick a Bengaluru OpenAQ station (or click **Refresh**) to inspect CPCB PM-based AQI, 7-day completeness %, 48h Chronos-Bolt forecast quantiles (`48h` / `7d` history), health warnings, and rolling MAE backtest results.
2. **Hyperlocal Map:** Select an unmonitored neighbourhood or enter custom coordinates to inspect IDW estimates, sensor distance confidence, ranked hotspots, blind spots, `2–6h` downwind dispersion cones, and **Clean-Air Route Comparison**.
3. **Weather & Plan:** Check stagnation/dispersion risk, the cleanest 3-hour outdoor window, hours to avoid, and the 30-day hourly rush-hour profile.
4. **Satellite View:** Select a Bengaluru preset, set max cloud cover (`%`), and click **Load Scene** for the latest Sentinel-2 L2A true-color pass.
5. **Cooling Sites:** Click **Find Top 10 Sites** to view the 16-zone **Area Comfort Score** map; click any zone polygon to inspect its `Heat / Air / Gases` breakdown and filter nearby cooling patches (`>= 0.5 ha`).
6. **Trace Gases:** Choose `NO2`, `CO`, `SO2`, or `CH4`, pick a preset or click directly on the map (`3–35 km` circle), and click **Run Analysis** for 30-day spatial maps and 12-month MAD anomaly charts.
7. **Methane Plumes:** Run **Verified** test scenes (`demo_samples/`), upload your own GeoTIFF triplets in **Upload** mode, or screen industrial sites in **Recent** mode.
8. **AI Assistant:** Open the **AI Assistant** tab (or bottom-right robot launcher) to ask natural-language questions answered via live OpenAQ, Open-Meteo, Sentinel-5P, MARS-S2L, and Cooling tools.

---

## 12. Data & Model Credits

- **OpenAQ v3** — Ground PM2.5 & PM10 monitoring stations
- **Copernicus Sentinel-2 & Sentinel-5P** via **Google Earth Engine**
- **USGS Landsat 8 & 9 Collection 2 Level-2** (`ST_B10`) & **Google Dynamic World V1**
- **Esri** — World Imagery & World Reference Places satellite basemap tiles
- **WorldPop** (`100 m` gridded population) & **OpenStreetMap Overpass**
- **Open-Meteo** (hourly weather, wind vectors & dispersion context)
- **Amazon Chronos-Bolt** (`amazon/chronos-bolt-small`)
- **UNEP IMEO MARS-S2L** (`UNEP-IMEO/MARS-S2L`, **CC BY-NC-SA 4.0**)
- **NVIDIA NIM Cloud** (`nvidia/nemotron-3.5-super-vl-120b-a12b`)
