# VayuNetra — Air Quality & Satellite Intelligence (AirLens)

Multi-module air quality forecasting, satellite imagery, atmospheric trace gas monitoring, and methane plume detection platform built around **Bengaluru** using **OpenAQ v3**, **Amazon Chronos-Bolt**, **Google Earth Engine** (Sentinel-2 & Sentinel-5P), **Open-Meteo**, and **UNEP IMEO MARS-S2L**.

## Modules (4 Streamlit Tabs)

1. **Air Quality (`ui/tab_air_quality.py`, `fetch.py`, `predict.py`, `aqi.py`, `evaluate.py`, `spatial.py`, `weather.py`)**
   - Live **OpenAQ v3** PM2.5 and PM10 ingestion for Bengaluru stations with pagination, rate-limit handling, UTC storage, `Asia/Kolkata` display, <=3h gap interpolation, and 7-day completeness metrics.
   - Probabilistic 48-hour PM2.5 / PM10 forecasting with local **Chronos-Bolt** (`./chronos-bolt-small`, `0.1 / 0.5 / 0.9` quantiles) and rolling no-leakage backtesting against a same-hour-yesterday baseline.
   - Official **CPCB India** PM breakpoints (`PM-based AQI (estimated)` with >=16/24h data completeness check), hyperlocal IDW neighbourhood estimation, hotspot ranking, and **Open-Meteo** dispersion context.
2. **Satellite View (`services/earth_engine.py`, `ui/tab_satellite.py`)**
   - Most recent clear **Sentinel-2 L2A** (`COPERNICUS/S2_SR_HARMONIZED`, B4/B3/B2) true-color archive imagery for Bengaluru presets (`Citywide`, `Peenya`, `Whitefield`, `Silk Board`) with cloud-cover filter, real acquisition timestamp, and image age.
3. **Gases (`services/gases.py`, `ui/tab_gases.py`)**
   - **Sentinel-5P OFFL L3** atmospheric column density / mixing ratio for `NO2`, `CO`, `SO2` (`mol/m²`), and bias-corrected `CH4` (`ppb`) — column measurements only (never converted to surface AQI).
   - Includes 30-day spatial composite map over Bengaluru, 12-month time series, daily valid-pixel coverage %, and rolling 30-day prior baseline median/MAD `|z|` anomaly detection.
4. **Methane Detection (`services/methane.py`, `services/marss2l_worker.py`, `services/marss2l_recent_worker.py`, `ui/tab_methane.py`)**
   - **Verified Mode**: 6 clear onshore benchmark test scenes (3 plume, 3 no-plume) with real locations and ground-truth IoU toggles.
   - **Upload Mode**: Validates user GeoTIFF inputs (`current`, `background`, `cloudmask`, plus 10m `wind_u`/`wind_v`) for CRS, band count, and shape before running MARS-S2L. Ready-to-upload GeoTIFF sets are in `demo_samples/`.
   - **Recent Mode**: Queries `COPERNICUS/S2_HARMONIZED` (L1C) via Google Earth Engine, pairs an aligned earlier background pass (`marss2l.BackgroundImageSelector`), computes a `cloudsen12` cloud mask, retrieves 10m wind (`ECMWF/ERA5_LAND/HOURLY` with `Open-Meteo` fallback), and runs the exact same `run_methane_inference()` pipeline.

## Setup

1. **Environment variables** — Copy `.env.example` to `.env` (`.env` is gitignored):

```env
OPENAQ_API_KEY=your_openaq_v3_api_key_here
GEE_PROJECT=your_registered_gee_cloud_project_id
```

Authenticate Earth Engine once with `earthengine authenticate`.

2. **Main Python environment (`.venv`, Python 3.12)**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(For RTX 3050 / NVIDIA CUDA acceleration, install a CUDA build of PyTorch matching your driver before `pip install -r requirements.txt`.)*

3. **Isolated MARS-S2L environment (`.venv_marss2l`, Python >= 3.12)**:

```powershell
python -m venv .venv_marss2l
.\.venv_marss2l\Scripts\pip.exe install marss2l
```

4. **Model Weights (not committed due to GitHub file size limits)**:
   - **Chronos-Bolt**: Place `amazon/chronos-bolt-small` (`config.json`, `model.safetensors`) in `./chronos-bolt-small/`.
   - **MARS-S2L**: Place `MARSS2L_20250326` checkpoint (`best_epoch`, `config_experiment.json`) in `./MARS-S2L/trained_models/MARSS2L_20250326/` (from Hugging Face dataset `UNEP-IMEO/MARS-S2L`).

## Run Commands

Run the full test suite:

```powershell
.\.venv\Scripts\pytest.exe -v
```

Launch the Streamlit dashboard:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

## Data & Model Credits

- **OpenAQ v3** (station PM2.5 / PM10 observations)
- **Copernicus Sentinel-2 & Sentinel-5P** via **Google Earth Engine**
- **Open-Meteo** (10m wind & dispersion meteorology)
- **Amazon Chronos-Bolt** (`amazon/chronos-bolt-small`)
- **UNEP IMEO MARS-S2L** (`UNEP-IMEO/MARS-S2L`, **CC BY-NC-SA 4.0**)
