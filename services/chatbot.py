"""Grounded VayuNetra AI Assistant powered by NVIDIA NIM API + live OpenAQ/Open-Meteo/GEE/MARS-S2L tools."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
import pandas as pd
import requests

from aqi import MIN_HOURS_FOR_24H_AVG, compute_pm_aqi, eligible_24h_average
import fetch
from fetch import IST_TZ, UTC_TZ, format_ist
import spatial
import weather
from services import air_quality as aq_service
from services.cooling import enrich_tree_planting_context, rank_cooling_sites
from services.earth_engine import SATELLITE_PRESETS
from services.gases import GAS_PRESETS, GASES_DISCLAIMER, S5P_GASES, fetch_s5p_gas, fetch_s5p_point_map
from services.methane import RECENT_SCAN_SITES, run_recent_methane_scan

ROOT_DIR = Path(__file__).resolve().parent.parent
NVIDIA_CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"

EXTRA_PLACES: Dict[str, Tuple[float, float]] = {
    "bengaluru": (12.9716, 77.5946),
    "bangalore": (12.9716, 77.5946),
    "peenya": (13.0285, 77.5197),
    "silk board": (12.9177, 77.6238),
    "kumbalagodu": (12.8850, 77.4500),
    "hebbal": (13.0358, 77.5970),
    "btm layout": (12.9166, 77.6101),
    "jayanagar": (12.9299, 77.5824),
    "bellandur": (12.9304, 77.6784),
    "mandur": (13.0772, 77.7375),
    "bommasandra": (12.8165, 77.6941),
    "mahadevapura": (12.9917, 77.6871),
    "yeshwanthpur": (13.0220, 77.5518),
    "majestic": (12.9767, 77.5713),
    "kr puram": (13.0080, 77.6959),
    "sarjapur": (12.9081, 77.6860),
}

SYSTEM_PROMPT = """You are VayuNetra AI, the hyperlocal air quality, meteorology, satellite trace-gas, and industrial methane screening assistant for Bengaluru.

CRITICAL ACCURACY RULES:
1. NEVER invent, guess, or fabricate measurements, AQI values, gas concentrations, dates, weather figures, or methane detection results.
2. Always call one or more live data tools BEFORE answering any location, air quality, forecast, weather, gas concentration (NO2, SO2, CO, CH4), or industrial leak question.
3. Sentinel-5P measures vertical atmospheric columns from orbit (mol/m² for NO2/SO2/CO; dry-air ppb for CH4), NOT ground-level breathing AQI. State this explicitly when reporting gas values and never convert trace gases to AQI.
4. For methane / industrial screening:
   - Always state the real acquisition/composite date and image age for satellite observations.
   - Only say "Possible methane plume, needs verification" when MARS-S2L or high-signal CH4 triggers; never accuse a company or claim a confirmed industrial leak without verification.
   - If MARS-S2L confirms no plume, clearly state "No methane plume detected" along with score and acquisition date.
5. For air quality, cite whether the reading came from an official monitoring station or Hyperlocal IDW estimation, state the distance to the nearest sensor when IDW is used, and label PM-based AQI as "PM-based AQI (estimated)".
6. Keep answers clear, concise, structured with bullet points where helpful, and directly answer the user's question."""


class ChatbotConfigError(RuntimeError):
    """Raised when NVIDIA_API_KEY is missing or empty."""


class ChatbotAPIError(RuntimeError):
    """Raised when the NVIDIA NIM API request fails."""


def get_nvidia_api_key() -> str:
    """Reload .env so newly pasted NVIDIA_API_KEY takes effect immediately."""
    load_dotenv(ROOT_DIR / ".env", override=True)
    key = os.getenv("NVIDIA_API_KEY", "").strip()
    if not key or key.startswith("your_"):
        raise ChatbotConfigError(
            "NVIDIA_API_KEY is not configured in .env. Please add your NVIDIA NIM API key to d:/Project/Air/.env."
        )
    return key


def resolve_location(
    query_location: Optional[str] = None,
    ui_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve natural-language location, coordinates, or active UI selection to (name, lat, lon)."""
    ui_context = ui_context or {}
    raw = (query_location or "").strip()

    # 1. Explicit "lat, lon" in query
    m = re.search(r"(-?\d{1,2}\.\d+)\s*[, ]\s*(-?\d{1,3}\.\d+)", raw)
    if m:
        lat_val, lon_val = float(m.group(1)), float(m.group(2))
        if -85.0 <= lat_val <= 85.0 and -180.0 <= lon_val <= 180.0:
            return {
                "name": f"Coordinates ({lat_val:.4f}, {lon_val:.4f})",
                "lat": lat_val,
                "lon": lon_val,
                "matched": "coords",
            }

    low = raw.lower()
    # 2. Deictic / current-area phrases ("this area", "here", "current", "my area") -> check UI context
    deictic = any(
        tok in low
        for tok in ("this area", "here", "current", "my area", "this circle", "this spot", "selected")
    )
    if (not raw or deictic) and ui_context:
        if ui_context.get("focus_lat") is not None and ui_context.get("focus_lon") is not None:
            return {
                "name": str(ui_context.get("focus_name") or "Selected Area"),
                "lat": float(ui_context["focus_lat"]),
                "lon": float(ui_context["focus_lon"]),
                "station_id": ui_context.get("selected_station_id"),
                "matched": "ui_context",
            }

    # 3. Check Neighbourhoods, Gas Presets, Satellite Presets, Recent Industrial Sites, Extra Places
    candidates: List[Tuple[str, float, float, str]] = []
    for k, (la, lo) in spatial.BENGALURU_NEIGHBOURHOODS.items():
        candidates.append((k, la, lo, "neighbourhood"))
    for k, (la, lo) in RECENT_SCAN_SITES.items():
        candidates.append((k, la, lo, "industrial_site"))
    for k, (la, lo, _) in GAS_PRESETS.items():
        candidates.append((k, la, lo, "gas_preset"))
    for k, (la, lo, _) in SATELLITE_PRESETS.items():
        candidates.append((k, la, lo, "sat_preset"))
    for k, (la, lo) in EXTRA_PLACES.items():
        candidates.append((k.title(), la, lo, "place"))

    if raw:
        # Prefer more specific matches first (exclude generic 'bengaluru' unless no specific match hits)
        best_match = None
        for label, la, lo, kind in candidates:
            l_low = label.lower()
            short = l_low.replace("bengaluru — ", "").split("(")[0].strip()
            if short in ("bengaluru", "bangalore"):
                continue
            if l_low == low or short == low or short in low or low in short:
                best_match = {"name": label, "lat": la, "lon": lo, "matched": kind}
                break
        if best_match:
            return best_match

        # Check live OpenAQ station names
        try:
            stations, _ = aq_service.get_stations(force_refresh=False)
            for st in stations:
                sname = str(st.get("name", ""))
                if low in sname.lower() or sname.lower().split(",")[0].strip() in low:
                    if st.get("latitude") is not None and st.get("longitude") is not None:
                        return {
                            "name": sname,
                            "lat": float(st["latitude"]),
                            "lon": float(st["longitude"]),
                            "station_id": st["id"],
                            "matched": "station",
                        }
        except Exception:
            pass

        if "bengaluru" in low or "bangalore" in low or "city" in low:
            return {"name": "Bengaluru (Citywide)", "lat": 12.9716, "lon": 77.5946, "matched": "citywide"}

    # Fallback to UI selected station/area or Bengaluru citywide
    if ui_context.get("focus_lat") is not None and ui_context.get("focus_lon") is not None:
        return {
            "name": str(ui_context.get("focus_name") or "Selected Area"),
            "lat": float(ui_context["focus_lat"]),
            "lon": float(ui_context["focus_lon"]),
            "station_id": ui_context.get("selected_station_id"),
            "matched": "ui_fallback",
        }
    return {"name": "Bengaluru (Citywide)", "lat": 12.9716, "lon": 77.5946, "matched": "default"}


def _tool_get_air_quality(args: Dict[str, Any], ui_context: Dict[str, Any], sources: List[str]) -> Dict[str, Any]:
    loc_str = str(args.get("location") or "").strip()
    loc = resolve_location(loc_str, ui_context)
    stations, stations_meta = aq_service.get_stations(force_refresh=False)
    if not stations:
        return {"error": "No active Bengaluru OpenAQ stations reported both PM2.5 and PM10 in the last 24h."}

    # If user explicitly asked about citywide hotspots / worst areas, rank active stations
    low = loc_str.lower()
    if any(k in low for k in ("citywide", "hotspot", "worst", "ranking", "all station", "cleanest")):
        pipe = aq_service.get_cached_pipeline()
        snapshots, hotspots_df = spatial.collect_city_station_snapshots(stations, pipeline=pipe)
        top_rows = hotspots_df.head(6).to_dict(orient="records") if not hotspots_df.empty else []
        sources.append("OpenAQ v3 + Chronos-Bolt (Citywide)")
        return {
            "mode": "citywide_hotspots",
            "active_stations_count": len(stations),
            "station_source": stations_meta.get("source"),
            "hotspots": top_rows,
            "aqi_note": "PM-based AQI (estimated) using CPCB India 24h breakpoints.",
        }

    # Check if location directly matches a station ID
    if loc.get("station_id") is not None:
        try:
            st_id = int(loc["station_id"])
            payload = aq_service.get_station_forecast_payload(st_id, include_backtest=False)
            wx_payload = aq_service.get_weather_payload(st_id)
            sources.append("OpenAQ v3 + Chronos-Bolt")
            aqi_c = payload["current_aqi_card"]
            fr = payload["freshness"]
            return {
                "mode": "official_station",
                "location": payload["selected_station"]["name"],
                "last_reading_ist": fr["last_ist"],
                "is_stale_over_3h": fr["is_stale"],
                "age_hours": fr["age_hours"],
                "aqi_label": aqi_c["aqi_label"],
                "estimated_aqi": aqi_c["aqi"],
                "aqi_category": aqi_c["category"],
                "latest_pm25": aqi_c["curr_pm25_str"],
                "latest_pm10": aqi_c["curr_pm10_str"],
                "completeness_7d_pm25_pct": fr["pm25_7d_pct"],
                "completeness_7d_pm10_pct": fr["pm10_7d_pct"],
                "next_48h_outlook_title": payload["alert_card"]["title"],
                "next_48h_peak_pill": payload["alert_card"]["pill"],
                "early_warning": payload.get("early_warning_alert"),
                "alert_summary": payload["alert_card"]["body"],
                "best_3h_outdoor_window": wx_payload.get("best_outdoor_window"),
                "worst_3h_exposure_window": wx_payload.get("worst_exposure_window"),
                "recurring_peak_hours_ist": wx_payload.get("peak_hours_str"),
            }
        except Exception as exc:
            return {"error": f"Failed to load station {loc['name']}: {exc}"}

    # Otherwise compute hyperlocal IDW estimate + 48h forecast at resolved point
    pipe = aq_service.get_cached_pipeline()
    snapshots, _ = spatial.collect_city_station_snapshots(stations, pipeline=pipe)
    if not snapshots:
        return {"error": "Active stations lack sufficient 24h history for IDW estimation."}
    idw = spatial.estimate_hyperlocal_idw(
        target_lat=loc["lat"],
        target_lon=loc["lon"],
        snapshots=snapshots,
    )
    fc_df = idw["forecast_df"]
    advisories = spatial.compute_actionable_advisories(pd.DataFrame(), fc_df)
    curr_aqi = idw["aqi_info"]
    pred_col = "predicted_aqi" if "predicted_aqi" in fc_df.columns else "predicted_aqi_rounded"
    max_fc_aqi = int(round(float(fc_df[pred_col].max()))) if pred_col in fc_df.columns and fc_df[pred_col].notna().any() else None
    min_fc_aqi = int(round(float(fc_df[pred_col].min()))) if pred_col in fc_df.columns and fc_df[pred_col].notna().any() else None
    max_pm25 = float(fc_df["pm25_q50"].max()) if "pm25_q50" in fc_df.columns and fc_df["pm25_q50"].notna().any() else None
    max_pm10 = float(fc_df["pm10_q50"].max()) if "pm10_q50" in fc_df.columns and fc_df["pm10_q50"].notna().any() else None

    sources.append("OpenAQ v3 + Chronos-Bolt (Hyperlocal IDW)")
    return {
        "mode": "hyperlocal_idw",
        "location": loc["name"],
        "lat": loc["lat"],
        "lon": loc["lon"],
        "nearest_sensor": idw["nearest_station"],
        "nearest_sensor_distance_km": idw["nearest_distance_km"],
        "confidence": idw["confidence"]["label"],
        "confidence_note": idw["confidence"]["note"],
        "aqi_label": curr_aqi.get("label", "PM-based AQI (estimated)"),
        "estimated_current_aqi": curr_aqi.get("aqi"),
        "aqi_category": curr_aqi.get("category"),
        "est_pm25_ugm3": None if idw["est_curr_pm25"] is None else round(float(idw["est_curr_pm25"]), 1),
        "est_pm10_ugm3": None if idw["est_curr_pm10"] is None else round(float(idw["est_curr_pm10"]), 1),
        "forecast_48h_aqi_range": {"min": min_fc_aqi, "max": max_fc_aqi},
        "forecast_48h_peak_pm25_ugm3": None if max_pm25 is None else round(max_pm25, 1),
        "forecast_48h_peak_pm10_ugm3": None if max_pm10 is None else round(max_pm10, 1),
        "best_3h_outdoor_window": advisories.get("best_outdoor_window"),
        "worst_3h_exposure_window": advisories.get("worst_exposure_window"),
    }


def _tool_get_weather(args: Dict[str, Any], ui_context: Dict[str, Any], sources: List[str]) -> Dict[str, Any]:
    loc = resolve_location(args.get("location"), ui_context)
    w_df, w_meta = weather.fetch_weather_hourly(lat=loc["lat"], lon=loc["lon"], force_refresh=False)
    now_hr = pd.Timestamp.now(tz=UTC_TZ).floor("h")
    past = w_df.loc[:now_hr]
    cur = past.iloc[-1] if not past.empty else w_df.iloc[-1]
    future_24h = w_df.loc[now_hr:].iloc[:24]

    wind_spd = None if pd.isna(cur["wind_speed_10m"]) else float(cur["wind_speed_10m"])
    hum = None if pd.isna(cur["relative_humidity_2m"]) else float(cur["relative_humidity_2m"])
    rain = None if pd.isna(cur["precipitation"]) else float(cur["precipitation"])
    temp = None if pd.isna(cur["temperature_2m"]) else float(cur["temperature_2m"])
    wind_dir = weather.compass_direction(cur.get("wind_direction_10m"))
    disp = weather.assess_dispersion_risk(wind_spd, hum, rain)

    sources.append("Open-Meteo")
    return {
        "location": loc["name"],
        "lat": loc["lat"],
        "lon": loc["lon"],
        "observed_hour_ist": format_ist(cur.name),
        "source": w_meta.get("source"),
        "temperature_c": None if temp is None else round(temp, 1),
        "relative_humidity_pct": None if hum is None else round(hum, 0),
        "precipitation_mm_h": None if rain is None else round(rain, 2),
        "wind_speed_kmh": None if wind_spd is None else round(wind_spd, 1),
        "wind_direction": wind_dir,
        "dispersion_risk": disp,
        "next_24h_summary": {
            "temp_min_c": None if future_24h.empty else round(float(future_24h["temperature_2m"].min()), 1),
            "temp_max_c": None if future_24h.empty else round(float(future_24h["temperature_2m"].max()), 1),
            "max_precip_mm_h": None if future_24h.empty else round(float(future_24h["precipitation"].max()), 2),
            "wind_min_kmh": None if future_24h.empty else round(float(future_24h["wind_speed_10m"].min()), 1),
            "wind_max_kmh": None if future_24h.empty else round(float(future_24h["wind_speed_10m"].max()), 1),
        },
    }


def _tool_get_trace_gas(args: Dict[str, Any], ui_context: Dict[str, Any], sources: List[str]) -> Dict[str, Any]:
    gas = str(args.get("gas") or "NO2").upper().strip()
    aliases = {"NITROGEN": "NO2", "SULFUR": "SO2", "SULPHUR": "SO2", "METHANE": "CH4", "CARBON": "CO"}
    gas = aliases.get(gas, gas)
    if gas not in S5P_GASES:
        return {"error": f"Unsupported gas '{gas}'. Supported Sentinel-5P gases: {list(S5P_GASES.keys())}."}

    loc = resolve_location(args.get("location"), ui_context)
    radius_km = float(args.get("radius_km") or 10.0)
    radius_km = max(3.0, min(35.0, radius_km))

    if loc.get("matched") == "citywide":
        data = fetch_s5p_gas(gas=gas, preset_name="Bengaluru (Citywide 25km)")
    else:
        data = fetch_s5p_gas(
            gas=gas,
            custom_lat=loc["lat"],
            custom_lon=loc["lon"],
            custom_radius_km=radius_km,
        )

    unusual = [r for r in data["series"] if r.get("is_unusual")]
    sources.append(f"Sentinel-5P {gas} (GEE)")
    return {
        "gas": data["gas"],
        "name": data["name"],
        "unit": data["unit"],
        "collection": data["collection"],
        "area": data["preset_name"],
        "radius_km": data["radius_km"],
        "latest_observation_date_utc": data["latest_observation_date"],
        "latest_valid_date_utc": data["latest_valid_date"],
        "latest_valid_column_value": data["latest_valid_val"],
        "map_30d_window": f"{data['map_window_start']} to {data['map_window_end']}",
        "map_30d_mean_value": data["map_mean_val"],
        "map_30d_spatial_peak": data["map_max_val"],
        "peak_coordinates": {"lat": data["peak_lat"], "lon": data["peak_lon"]},
        "map_valid_pixel_coverage_pct": round(float(data["map_valid_coverage_pct"]), 1),
        "unusual_days_in_12m_mad": data["unusual_days_count"],
        "recent_unusual_dates": [u["date"] for u in unusual[-5:]],
        "disclaimer": GASES_DISCLAIMER,
    }


def _tool_check_industrial_leaks(
    args: Dict[str, Any], ui_context: Dict[str, Any], sources: List[str]
) -> Dict[str, Any]:
    loc = resolve_location(args.get("location"), ui_context)
    run_ai = bool(args.get("run_plume_ai", True))

    ch4_scr = fetch_s5p_point_map(
        lat=loc["lat"],
        lon=loc["lon"],
        site_name=loc["name"],
        gas="CH4",
        radius_m=12000,
    )
    sources.append("Sentinel-5P CH4 Screening (GEE)")

    out: Dict[str, Any] = {
        "area": loc["name"],
        "lat": loc["lat"],
        "lon": loc["lon"],
        "regional_s5p_ch4_screening": {
            "window": f"{ch4_scr['map_window_start']} to {ch4_scr['map_window_end']}",
            "latest_valid_date": ch4_scr["latest_valid_date"],
            "latest_valid_ppb": ch4_scr["latest_valid_val"],
            "spatial_peak_12km_ppb": ch4_scr["map_max_val"],
            "peak_coords": {"lat": ch4_scr["peak_lat"], "lon": ch4_scr["peak_lon"]},
            "enhancement_over_p05_ppb": ch4_scr["enhancement_over_p05"],
            "mad_z_score": ch4_scr["latest_mad_z"],
            "is_elevated": ch4_scr["is_elevated"],
            "screening_status": ch4_scr["screening_status"],
        },
        "disclaimer": GASES_DISCLAIMER,
    }

    # Include NO2 industrial tracer when specifically asking about industrial leaks
    try:
        no2_scr = fetch_s5p_point_map(
            lat=loc["lat"],
            lon=loc["lon"],
            site_name=loc["name"],
            gas="NO2",
            radius_m=12000,
        )
        out["regional_s5p_no2_tracer"] = {
            "latest_valid_date": no2_scr["latest_valid_date"],
            "latest_valid_mol_m2": no2_scr["latest_valid_val"],
            "spatial_peak_12km_mol_m2": no2_scr["map_max_val"],
            "is_elevated": no2_scr["is_elevated"],
            "screening_status": no2_scr["screening_status"],
        }
        sources.append("Sentinel-5P NO2 Tracer (GEE)")
    except Exception:
        pass

    if run_ai:
        try:
            res = run_recent_methane_scan(
                site_name=loc["name"],
                lat=loc["lat"],
                lon=loc["lon"],
                lookback_days=90,
                max_cloud_pct=25,
                use_cache=True,
                force_refresh=False,
            )
            rm = res["recent_scan_meta"]
            sources.append("MARS-S2L (Sentinel-2 L1C)")
            out["mars_s2l_point_plume_ai"] = {
                "verdict": res["verdict"],
                "is_plume": res["is_plume"],
                "scene_score": res["scene_score"],
                "cutoff": 0.50,
                "plume_area_m2": res["plume_area_m2"],
                "acquisition_ist": rm["acquisition_ist"],
                "image_age": rm["image_age"],
                "note": "Sentinel-2 L1C satellite pass. Automated plume flags require ground verification.",
            }
        except Exception as exc:
            out["mars_s2l_point_plume_ai"] = {
                "error": f"Could not run Sentinel-2 MARS-S2L scene scan: {exc}"
            }

    return out


def _tool_find_best_tree_planting_sites(
    args: Dict[str, Any], ui_context: Dict[str, Any], sources: List[str]
) -> Dict[str, Any]:
    radius_km = int(float(args.get("radius_km") or 15))
    radius_km = max(10, min(20, radius_km))
    focus = str(args.get("focus_area") or "").strip()

    res = rank_cooling_sites(lat=12.9716, lon=77.5946, radius_m=radius_km * 1000, top_n=10)
    cached_snaps = aq_service._cache_get("city_snapshots")
    snaps = cached_snaps[0] if cached_snaps else None
    enriched = enrich_tree_planting_context(res, snapshots=snaps)
    sites = enriched.get("sites") or []

    # Optionally re-sort by proximity if user specifically asked about a neighbourhood
    if focus:
        loc = resolve_location(focus, ui_context)
        sites = sorted(
            sites,
            key=lambda s: spatial.haversine_km(loc["lat"], loc["lon"], float(s["lat"]), float(s["lon"])),
        )

    compact_sites = [
        {
            "rank": s["rank"],
            "label": s["label"],
            "lat": s["lat"],
            "lon": s["lon"],
            "nearest_locality": s.get("nearest_locality"),
            "mean_lst_c": s["mean_lst_c"],
            "pop_500m": s["pop_500m"],
            "area_ha": s["area_ha"],
            "est_trees_capacity": s.get("est_trees_capacity"),
            "score_pct": s["score_pct"],
            "est_pm25": s.get("est_pm25"),
            "est_aqi": s.get("est_aqi"),
            "reason": s["reason"],
        }
        for s in sites[:5]
    ]
    sources.append("Landsat Heat + Dynamic World + OSM Overpass + WorldPop")
    return {
        "best_spot_for_trees": compact_sites[0] if compact_sites else None,
        "top_candidates": compact_sites,
        "worldpop_year": enriched.get("worldpop_year"),
        "weights": enriched.get("weights"),
        "tree_density_note": enriched.get("tree_density_note"),
        "disclaimer": "All locations are labeled 'Candidate site, needs ground check' pending soil/ownership inspection.",
    }


def _tool_get_app_guide(args: Dict[str, Any], _ui: Dict[str, Any], sources: List[str]) -> Dict[str, Any]:
    sources.append("VayuNetra Docs")
    return {
        "modules": {
            "Air Quality": "Live OpenAQ v3 Bengaluru stations + Chronos-Bolt 48h PM2.5/PM10 forecast + CPCB PM-based AQI + rolling 48h backtest vs Same-Hour-Yesterday baseline.",
            "Hyperlocal Map": "Inverse Distance Weighted (IDW) PM2.5/PM10 & 48h forecast at unmonitored neighbourhoods, distance-to-nearest-sensor confidence, hotspot leaderboard, and monitoring blind spots.",
            "Weather & Plan": "Open-Meteo hourly weather & 48h forecast, stagnation/dispersion risk, best 3h outdoor window, worst exposure window, and 30-day rush-hour profile.",
            "Satellite View": "Most recent clear Sentinel-2 L2A Surface Reflectance true-color image from Google Earth Engine.",
            "Trace Gases": "Sentinel-5P NO2, CO, SO2, CH4 12-month column history, KDE spectral plume map, click-to-scan custom circles (3–35 km), valid-pixel coverage, and MAD z-score anomalies. Never converted to surface AQI.",
            "Methane Plumes": "UNEP IMEO MARS-S2L detection across Verified benchmark scenes, user GeoTIFF upload, and Recent Sentinel-2 L1C + Sentinel-5P industrial screening.",
        }
    }


TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_air_quality_for_location",
            "description": (
                "Get real current & 48-hour forecasted PM2.5, PM10, CPCB PM-based AQI, best 3-hour outdoor window, "
                "or citywide Bengaluru station hotspot ranking for any Bengaluru neighbourhood, station, or coordinates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "Neighbourhood, monitoring station, 'citywide', 'this area', or 'lat, lon'.",
                    }
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather_for_location",
            "description": (
                "Get current and next-24h Open-Meteo temperature, humidity, rain, wind speed/direction, "
                "and atmospheric pollution dispersion/stagnation risk for a Bengaluru area."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "Neighbourhood, station, 'Bengaluru', or 'lat, lon'.",
                    }
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_satellite_gas_for_location",
            "description": (
                "Fetch Sentinel-5P orbital column density (mol/m² or CH4 ppb), 30-day spatial peak, "
                "and MAD unusual days for NO2 (nitrogen dioxide), SO2 (sulfur dioxide), CO (carbon monoxide), or CH4 (methane)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "Neighbourhood, industrial zone, 'citywide', 'this area', or 'lat, lon'.",
                    },
                    "gas": {
                        "type": "string",
                        "enum": ["NO2", "SO2", "CO", "CH4"],
                        "description": "Target Sentinel-5P gas species.",
                    },
                    "radius_km": {
                        "type": "number",
                        "description": "Optional circle radius in km (3 to 35, default 10).",
                    },
                },
                "required": ["location", "gas"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_industrial_leaks_and_methane",
            "description": (
                "Check an industrial zone or area for elevated Sentinel-5P CH4/NO2 signals and run "
                "MARS-S2L AI methane point-plume detection on Sentinel-2 L1C imagery."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "Industrial site, landfill, neighbourhood, or 'lat, lon'.",
                    },
                    "run_plume_ai": {
                        "type": "boolean",
                        "description": "Set true to also run high-res Sentinel-2 MARS-S2L point-plume detection.",
                    },
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_best_tree_planting_sites",
            "description": (
                "Find the best spots to plant trees and cool urban heat in Bengaluru using Landsat March-May LST (50%), "
                "WorldPop 500m population exposure (30%), open Dynamic World bare/grass/shrub area >=0.5 ha (20%), "
                "and OpenStreetMap Overpass exclusions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "focus_area": {
                        "type": "string",
                        "description": "Optional Bengaluru neighbourhood to prioritize nearest top candidate sites.",
                    },
                    "radius_km": {
                        "type": "number",
                        "description": "Search radius around Bengaluru in km (10, 15, or 20).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_app_guide",
            "description": "Explain VayuNetra features, models, tabs, or how metrics are calculated.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "App feature or metric topic."}
                },
            },
        },
    },
]

_TOOL_DISPATCH = {
    "get_air_quality_for_location": _tool_get_air_quality,
    "get_weather_for_location": _tool_get_weather,
    "get_satellite_gas_for_location": _tool_get_trace_gas,
    "check_industrial_leaks_and_methane": _tool_check_industrial_leaks,
    "find_best_tree_planting_sites": _tool_find_best_tree_planting_sites,
    "get_app_guide": _tool_get_app_guide,
}


def _call_nvidia_nim(
    api_key: str,
    messages: List[Dict[str, Any]],
    model: str,
    use_tools: bool = True,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 1400,
    }
    if use_tools:
        payload["tools"] = TOOLS_SCHEMA
        payload["tool_choice"] = "auto"

    try:
        resp = requests.post(
            NVIDIA_CHAT_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json=payload,
            timeout=60,
        )
        if resp.status_code >= 400:
            try:
                err_detail = resp.json()
            except Exception:
                err_detail = resp.text[:400]
            raise ChatbotAPIError(f"NVIDIA API returned HTTP {resp.status_code}: {err_detail}")
        return resp.json()
    except ChatbotAPIError:
        raise
    except Exception as exc:
        raise ChatbotAPIError(f"NVIDIA API request failed: {exc}") from exc


def run_chat_turn(
    user_message: str,
    history: Optional[List[Dict[str, str]]] = None,
    ui_context: Optional[Dict[str, Any]] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one grounded multi-step tool-calling conversation turn with NVIDIA NIM."""
    msg_clean = (user_message or "").strip()
    if not msg_clean:
        raise ValueError("Message cannot be empty.")

    api_key = get_nvidia_api_key()
    ui_context = ui_context or {}
    model_name = (model or os.getenv("NVIDIA_MODEL") or DEFAULT_NVIDIA_MODEL).strip()

    ctx_note = ""
    if ui_context:
        ctx_note = (
            f"\n[Active UI Context: tab={ui_context.get('active_view', 'station')}, "
            f"focus_name={ui_context.get('focus_name', 'Bengaluru')}, "
            f"focus_lat={ui_context.get('focus_lat')}, focus_lon={ui_context.get('focus_lon')}, "
            f"selected_station_id={ui_context.get('selected_station_id')}]"
        )

    messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for item in (history or [])[-8:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": str(content)})
    messages.append({"role": "user", "content": msg_clean + ctx_note})

    sources_used: List[str] = []
    tools_executed: List[str] = []

    for _ in range(4):
        completion = _call_nvidia_nim(api_key, messages, model=model_name, use_tools=True)
        choices = completion.get("choices") or []
        if not choices:
            raise ChatbotAPIError("NVIDIA API returned empty choices.")

        assistant_msg = choices[0].get("message") or {}
        tool_calls = assistant_msg.get("tool_calls") or []
        if not tool_calls:
            reply_text = (assistant_msg.get("content") or "").strip()
            if not reply_text:
                reply_text = "I queried the available data, please try rephrasing your question."
            dedup_sources = list(dict.fromkeys(sources_used))
            return {
                "reply": reply_text,
                "model": model_name,
                "sources": dedup_sources,
                "tools_used": tools_executed,
            }

        messages.append(
            {
                "role": "assistant",
                "content": assistant_msg.get("content") or "",
                "tool_calls": tool_calls,
            }
        )

        for tc in tool_calls:
            fn_info = tc.get("function") or {}
            fn_name = fn_info.get("name", "")
            raw_args = fn_info.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                parsed_args = {}

            handler = _TOOL_DISPATCH.get(fn_name)
            if handler is None:
                tool_out: Dict[str, Any] = {"error": f"Unknown tool '{fn_name}'."}
            else:
                tools_executed.append(fn_name)
                try:
                    tool_out = handler(parsed_args, ui_context, sources_used)
                except Exception as exc:
                    tool_out = {"error": f"{fn_name} failed: {exc}"}

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id", fn_name),
                    "content": json.dumps(tool_out, default=str),
                }
            )

    # Final synthesis pass if 4 tool rounds reached
    final_completion = _call_nvidia_nim(api_key, messages, model=model_name, use_tools=False)
    reply_text = ((final_completion.get("choices") or [{}])[0].get("message") or {}).get("content", "")
    return {
        "reply": (reply_text or "").strip(),
        "model": model_name,
        "sources": list(dict.fromkeys(sources_used)),
        "tools_used": tools_executed,
    }
