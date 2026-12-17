"""Hyperlocal IDW estimation, Bengaluru hotspot ranking, and actionable advisories."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from chronos import BaseChronosPipeline

from aqi import (
    MIN_HOURS_FOR_24H_AVG,
    compute_pm_aqi,
    eligible_24h_average,
)
import fetch
from fetch import IST_TZ, UTC_TZ, format_ist
from predict import InsufficientDataError, add_predicted_aqi, forecast_pm, load_pipeline

# Real GPS coordinates for key unmonitored Bengaluru neighbourhoods
BENGALURU_NEIGHBOURHOODS: Dict[str, Tuple[float, float]] = {
    "Indiranagar": (12.9784, 77.6408),
    "Koramangala": (12.9352, 77.6245),
    "Whitefield": (12.9698, 77.7500),
    "Electronic City": (12.8452, 77.6602),
    "HSR Layout": (12.9121, 77.6446),
    "Malleswaram": (13.0031, 77.5643),
    "Yelahanka": (13.1007, 77.5963),
    "Marathahalli": (12.9591, 77.6974),
    "Rajajinagar": (12.9982, 77.5530),
    "Banashankari": (12.9255, 77.5468),
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 points."""
    r_km = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_km * math.asin(math.sqrt(min(1.0, a)))


def sensor_confidence_badge(nearest_km: float) -> Dict[str, str]:
    """Classify spatial estimation confidence based on distance to nearest sensor."""
    if nearest_km <= 3.0:
        return {
            "label": "High Confidence",
            "color": "#166534",
            "bg": "#DCFCE7",
            "note": f"Nearest active monitor is {nearest_km:.1f} km away (within 3 km).",
        }
    if nearest_km <= 7.0:
        return {
            "label": "Moderate Confidence",
            "color": "#92400E",
            "bg": "#FEF3C7",
            "note": f"Nearest active monitor is {nearest_km:.1f} km away (3–7 km range).",
        }
    return {
        "label": "Low Confidence — Monitoring Blind Spot",
        "color": "#991B1B",
        "bg": "#FEE2E2",
        "note": (
            f"Nearest active monitor is {nearest_km:.1f} km away (>7 km). "
            "Candidate priority zone for new hyperlocal sensors."
        ),
    }


def collect_city_station_snapshots(
    stations: List[Dict[str, Any]],
    force_refresh: bool = False,
    pipeline: Optional[BaseChronosPipeline] = None,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """Load real data and 48h Chronos-Bolt forecasts for all active Bengaluru stations.

    Returns (snapshots_list, hotspots_df).
    """
    pipe = pipeline or load_pipeline()
    now_utc = pd.Timestamp.now(tz=UTC_TZ)
    snapshots: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []

    for st_info in stations:
        lat = st_info.get("latitude")
        lon = st_info.get("longitude")
        if lat is None or lon is None:
            continue

        try:
            df, meta = fetch.fetch_station_hourly(
                st_info,
                days=30,
                force_refresh=force_refresh,
                use_cache_on_error=True,
            )
        except Exception as exc:
            rows.append(
                {
                    "Station": st_info.get("name"),
                    "As Of (IST)": "Unavailable",
                    "PM2.5 (µg/m³)": None,
                    "PM10 (µg/m³)": None,
                    "AQI (est.)": None,
                    "Category": f"Fetch error: {exc}",
                    "48h Peak AQI": None,
                    "48h Peak Category": "N/A",
                    "_sort_aqi": -1,
                    "_sort_peak": -1,
                }
            )
            continue

        valid_pm25 = df["pm25"].dropna()
        valid_pm10 = df["pm10"].dropna()
        last_ts = max(
            [
                t
                for t in (
                    valid_pm25.index.max() if not valid_pm25.empty else None,
                    valid_pm10.index.max() if not valid_pm10.empty else None,
                )
                if t is not None and not pd.isna(t)
            ],
            default=None,
        )

        curr_pm25 = float(valid_pm25.iloc[-1]) if not valid_pm25.empty else None
        curr_pm10 = float(valid_pm10.iloc[-1]) if not valid_pm10.empty else None

        if last_ts is not None:
            recent_24h = df.loc[last_ts - pd.Timedelta(hours=23) : last_ts]
        else:
            recent_24h = df.iloc[-24:]

        avg24_pm25 = eligible_24h_average(recent_24h["pm25"], MIN_HOURS_FOR_24H_AVG)
        avg24_pm10 = eligible_24h_average(recent_24h["pm10"], MIN_HOURS_FOR_24H_AVG)
        aqi_info = compute_pm_aqi(avg24_pm25, avg24_pm10)

        fc_with_aqi: Optional[pd.DataFrame] = None
        peak_48h_aqi: Optional[int] = None
        peak_48h_cat = "Insufficient data"
        peak_48h_ts = None

        try:
            fc = forecast_pm(df, horizon=48, pipeline=pipe)
            fc_with_aqi = add_predicted_aqi(df, fc)
            valid_pred = fc_with_aqi["predicted_aqi"].dropna()
            if not valid_pred.empty:
                peak_idx = valid_pred.idxmax()
                peak_48h_aqi = int(valid_pred.loc[peak_idx])
                peak_48h_cat = str(fc_with_aqi.loc[peak_idx, "predicted_category"])
                peak_48h_ts = peak_idx
        except InsufficientDataError:
            pass

        age_hours = (
            (now_utc - last_ts).total_seconds() / 3600.0 if last_ts is not None else None
        )

        snap = {
            "id": int(st_info["id"]),
            "name": st_info.get("name", f"Station {st_info['id']}"),
            "provider": st_info.get("provider", ""),
            "latitude": float(lat),
            "longitude": float(lon),
            "last_reading_utc": last_ts,
            "age_hours": age_hours,
            "curr_pm25": curr_pm25,
            "curr_pm10": curr_pm10,
            "avg24_pm25": avg24_pm25,
            "avg24_pm10": avg24_pm10,
            "aqi_info": aqi_info,
            "peak_48h_aqi": peak_48h_aqi,
            "peak_48h_category": peak_48h_cat,
            "peak_48h_time_utc": peak_48h_ts,
            "forecast_df": fc_with_aqi,
            "meta": meta,
        }
        snapshots.append(snap)

        aqi_display = aqi_info["aqi"]
        cat_display = aqi_info["category"] if aqi_display is not None else "Insufficient data"
        rows.append(
            {
                "Station": snap["name"],
                "As Of (IST)": format_ist(last_ts),
                "PM2.5 (µg/m³)": round(curr_pm25, 1) if curr_pm25 is not None else None,
                "PM10 (µg/m³)": round(curr_pm10, 1) if curr_pm10 is not None else None,
                "AQI (est.)": aqi_display,
                "Category": cat_display,
                "48h Peak AQI": peak_48h_aqi,
                "48h Peak Category": peak_48h_cat,
                "_sort_aqi": aqi_display if aqi_display is not None else -1,
                "_sort_peak": peak_48h_aqi if peak_48h_aqi is not None else -1,
            }
        )

    hotspots_df = pd.DataFrame(rows)
    if not hotspots_df.empty:
        hotspots_df = hotspots_df.sort_values(
            by=["_sort_aqi", "_sort_peak"], ascending=False
        ).drop(columns=["_sort_aqi", "_sort_peak"])
        hotspots_df.insert(0, "Hotspot Rank", range(1, len(hotspots_df) + 1))

    return snapshots, hotspots_df


def estimate_hyperlocal_idw(
    target_lat: float,
    target_lon: float,
    snapshots: List[Dict[str, Any]],
    power: float = 2.0,
) -> Dict[str, Any]:
    """Estimate current & 48h forecasted air quality at an unmonitored location via IDW."""
    if not snapshots:
        raise ValueError("No active station snapshots available for spatial IDW.")

    weighted_stations: List[Dict[str, Any]] = []
    for snap in snapshots:
        d_km = haversine_km(target_lat, target_lon, snap["latitude"], snap["longitude"])
        raw_w = 1.0 / (max(d_km, 0.25) ** power)
        weighted_stations.append(
            {
                "snap": snap,
                "distance_km": d_km,
                "raw_weight": raw_w,
            }
        )

    weighted_stations.sort(key=lambda x: x["distance_km"])
    nearest = weighted_stations[0]
    nearest_km = float(nearest["distance_km"])
    confidence = sensor_confidence_badge(nearest_km)

    total_w = sum(item["raw_weight"] for item in weighted_stations)
    for item in weighted_stations:
        item["weight"] = item["raw_weight"] / total_w if total_w > 0 else 0.0

    def _weighted_avg(field: str, nested_aqi: bool = False) -> Optional[float]:
        num, den = 0.0, 0.0
        for item in weighted_stations:
            s = item["snap"]
            val = s["aqi_info"].get(field) if nested_aqi else s.get(field)
            if val is not None and not pd.isna(val):
                num += item["weight"] * float(val)
                den += item["weight"]
        return (num / den) if den > 0 else None

    est_curr_pm25 = _weighted_avg("curr_pm25")
    est_curr_pm10 = _weighted_avg("curr_pm10")
    est_24_pm25 = _weighted_avg("avg24_pm25")
    est_24_pm10 = _weighted_avg("avg24_pm10")
    est_aqi = compute_pm_aqi(est_24_pm25, est_24_pm10)

    # Interpolate 48-hour forecast across stations on future hourly grid from now
    now_hr = pd.Timestamp.now(tz=UTC_TZ).floor("h")
    future_idx = pd.date_range(
        start=now_hr + pd.Timedelta(hours=1),
        periods=48,
        freq="1h",
        tz=UTC_TZ,
        name="timestamp_utc",
    )

    fc_cols = [
        "pm25_q10",
        "pm25_q50",
        "pm25_q90",
        "pm10_q10",
        "pm10_q50",
        "pm10_q90",
        "predicted_aqi",
    ]
    fc_data: Dict[str, List[Optional[float]]] = {c: [] for c in fc_cols}

    for ts in future_idx:
        for col in fc_cols:
            num, den = 0.0, 0.0
            for item in weighted_stations:
                fdf = item["snap"].get("forecast_df")
                if fdf is not None and ts in fdf.index:
                    v = fdf.loc[ts, col]
                    if pd.notna(v):
                        num += item["weight"] * float(v)
                        den += item["weight"]
            fc_data[col].append((num / den) if den > 0 else None)

    fc_df = pd.DataFrame(fc_data, index=future_idx)
    # Recompute consistent CPCB AQI & category from interpolated 24h forecast when possible
    # (using interpolated predicted_aqi rounded if available)
    fc_df["predicted_aqi_rounded"] = fc_df["predicted_aqi"].apply(
        lambda v: int(round(v)) if v is not None and pd.notna(v) else None
    )

    weights_df = pd.DataFrame(
        [
            {
                "Station": item["snap"]["name"],
                "Distance (km)": round(item["distance_km"], 2),
                "IDW Weight (%)": round(item["weight"] * 100.0, 1),
                "Station PM2.5": round(item["snap"]["curr_pm25"], 1)
                if item["snap"]["curr_pm25"] is not None
                else None,
                "Station PM10": round(item["snap"]["curr_pm10"], 1)
                if item["snap"]["curr_pm10"] is not None
                else None,
                "Station AQI": item["snap"]["aqi_info"]["aqi"],
            }
            for item in weighted_stations
        ]
    )

    return {
        "target_lat": float(target_lat),
        "target_lon": float(target_lon),
        "nearest_station": nearest["snap"]["name"],
        "nearest_distance_km": round(nearest_km, 2),
        "confidence": confidence,
        "est_curr_pm25": est_curr_pm25,
        "est_curr_pm10": est_curr_pm10,
        "est_24h_pm25": est_24_pm25,
        "est_24h_pm10": est_24_pm10,
        "aqi_info": est_aqi,
        "forecast_df": fc_df,
        "weights_df": weights_df,
    }


def rank_monitoring_blind_spots(
    snapshots: List[Dict[str, Any]],
    neighbourhoods: Dict[str, Tuple[float, float]] = BENGALURU_NEIGHBOURHOODS,
) -> pd.DataFrame:
    """Rank unmonitored Bengaluru neighbourhoods by distance to the nearest sensor."""
    rows: List[Dict[str, Any]] = []
    for name, (lat, lon) in neighbourhoods.items():
        idw = estimate_hyperlocal_idw(lat, lon, snapshots)
        rows.append(
            {
                "Neighbourhood": name,
                "Nearest Monitor": idw["nearest_station"],
                "Distance to Sensor (km)": idw["nearest_distance_km"],
                "Confidence": idw["confidence"]["label"],
                "Est. PM2.5 (µg/m³)": round(idw["est_curr_pm25"], 1)
                if idw["est_curr_pm25"] is not None
                else None,
                "Est. PM10 (µg/m³)": round(idw["est_curr_pm10"], 1)
                if idw["est_curr_pm10"] is not None
                else None,
                "Est. AQI": idw["aqi_info"]["aqi"],
                "Category": idw["aqi_info"]["category"]
                if idw["aqi_info"]["aqi"] is not None
                else "Insufficient data",
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(by="Distance to Sensor (km)", ascending=False).reset_index(
            drop=True
        )
    return out


def compute_actionable_advisories(
    history_df: pd.DataFrame,
    forecast_with_aqi: pd.DataFrame,
    now_utc: Optional[pd.Timestamp] = None,
) -> Dict[str, Any]:
    """Compute resident best/worst 3h outdoor windows and planner diurnal peak profile."""
    ref_now = now_utc or pd.Timestamp.now(tz=UTC_TZ)
    future_fc = forecast_with_aqi[forecast_with_aqi.index > ref_now].copy()
    if len(future_fc) < 3:
        future_fc = forecast_with_aqi.copy()

    # Composite normalized PM load to find cleanest & worst 3-hour windows
    best_window = None
    worst_window = None
    if len(future_fc) >= 3:
        roll_25 = future_fc["pm25_q50"].rolling(3).mean()
        roll_10 = future_fc["pm10_q50"].rolling(3).mean()
        # CPCB-scaled burden (PM2.5/60 + PM10/100)
        load_score = (roll_25 / 60.0) + (roll_10 / 100.0)
        valid_load = load_score.dropna()
        if not valid_load.empty:
            best_end = valid_load.idxmin()
            best_start = best_end - pd.Timedelta(hours=2)
            best_slice = future_fc.loc[best_start:best_end]
            best_window = {
                "start_ist": format_ist(best_start),
                "end_ist": format_ist(best_end + pd.Timedelta(hours=1)),
                "avg_pm25": round(float(best_slice["pm25_q50"].mean()), 1),
                "avg_pm10": round(float(best_slice["pm10_q50"].mean()), 1),
            }

            worst_end = valid_load.idxmax()
            worst_start = worst_end - pd.Timedelta(hours=2)
            worst_slice = future_fc.loc[worst_start:worst_end]
            worst_window = {
                "start_ist": format_ist(worst_start),
                "end_ist": format_ist(worst_end + pd.Timedelta(hours=1)),
                "avg_pm25": round(float(worst_slice["pm25_q50"].mean()), 1),
                "avg_pm10": round(float(worst_slice["pm10_q50"].mean()), 1),
            }

    # 30-day real diurnal profile grouped by IST hour (0..23) for city planners
    diurnal_df = pd.DataFrame()
    peak_hours_ist: List[int] = []
    if not history_df.empty:
        ist_df = history_df[["pm25", "pm10"]].copy()
        ist_df["hour_ist"] = ist_df.index.tz_convert(IST_TZ).hour
        diurnal_df = (
            ist_df.groupby("hour_ist")[["pm25", "pm10"]]
            .mean()
            .reindex(range(24))
        )
        diurnal_df.index.name = "hour_ist"
        valid_diurnal = diurnal_df["pm25"].dropna()
        if not valid_diurnal.empty:
            peak_hours_ist = [
                int(h) for h in valid_diurnal.sort_values(ascending=False).head(3).index
            ]

    return {
        "best_outdoor_window": best_window,
        "worst_exposure_window": worst_window,
        "diurnal_profile": diurnal_df,
        "peak_hours_ist": peak_hours_ist,
    }


def _offset_latlon_km(lat: float, lon: float, dx_east_km: float, dy_north_km: float) -> Tuple[float, float]:
    """Offset WGS84 coordinate by east/north kilometers."""
    dlat = dy_north_km / 111.32
    dlon = dx_east_km / (111.32 * max(0.1, math.cos(math.radians(lat))))
    return round(lat + dlat, 6), round(lon + dlon, 6)


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Clockwise bearing from North (0..360) from point 1 to point 2."""
    dx = (lon2 - lon1) * max(0.1, math.cos(math.radians((lat1 + lat2) * 0.5)))
    dy = lat2 - lat1
    return (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0


def compute_downwind_cone(
    origin_lat: float,
    origin_lon: float,
    origin_name: str = "Hotspot",
    wind_speed_kmh: Optional[float] = None,
    wind_from_deg: Optional[float] = None,
    wind_u_ms: Optional[float] = None,
    wind_v_ms: Optional[float] = None,
    hours_ahead: float = 4.0,
    half_angle_deg: float = 22.0,
    neighbourhoods: Dict[str, Tuple[float, float]] = BENGALURU_NEIGHBOURHOODS,
) -> Dict[str, Any]:
    """Build a downwind dispersion cone polygon and identify exposed downwind neighbourhoods."""
    if wind_u_ms is not None and wind_v_ms is not None:
        spd_ms = math.hypot(float(wind_u_ms), float(wind_v_ms))
        speed_kmh = spd_ms * 3.6
        to_bearing = (math.degrees(math.atan2(float(wind_u_ms), float(wind_v_ms))) + 360.0) % 360.0
    elif wind_speed_kmh is not None and wind_from_deg is not None:
        speed_kmh = float(wind_speed_kmh)
        # Meteorological direction is FROM; plume blows TOWARD +180 deg
        to_bearing = (float(wind_from_deg) + 180.0) % 360.0
    else:
        return {"available": False, "reason": "Wind vector unavailable."}

    hrs = max(1.0, min(8.0, float(hours_ahead)))
    # Calm wind still diffuses locally (~2.5 km floor); cap visual cone at 28 km
    reach_km = max(2.5, min(28.0, speed_kmh * hrs))

    cone_lats: List[float] = [float(origin_lat)]
    cone_lons: List[float] = [float(origin_lon)]
    steps = 16
    for i in range(steps + 1):
        az = to_bearing - half_angle_deg + (2.0 * half_angle_deg) * (i / steps)
        rad = math.radians(az)
        la, lo = _offset_latlon_km(origin_lat, origin_lon, reach_km * math.sin(rad), reach_km * math.cos(rad))
        cone_lats.append(la)
        cone_lons.append(lo)
    cone_lats.append(float(origin_lat))
    cone_lons.append(float(origin_lon))

    rad_c = math.radians(to_bearing)
    end_lat, end_lon = _offset_latlon_km(
        origin_lat, origin_lon, reach_km * math.sin(rad_c), reach_km * math.cos(rad_c)
    )

    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    toward_compass = dirs[int(((to_bearing % 360.0) + 22.5) // 45.0) % 8]

    exposed: List[Dict[str, Any]] = []
    for name, (nlat, nlon) in neighbourhoods.items():
        d_km = haversine_km(origin_lat, origin_lon, nlat, nlon)
        if d_km < 0.3 or d_km > reach_km * 1.05:
            continue
        brg = _bearing_deg(origin_lat, origin_lon, nlat, nlon)
        diff = abs(((brg - to_bearing + 180.0) % 360.0) - 180.0)
        if diff <= half_angle_deg:
            eta_h = d_km / max(speed_kmh, 2.0)
            exposed.append(
                {
                    "neighbourhood": name,
                    "distance_km": round(d_km, 1),
                    "eta_hours": round(eta_h, 1),
                }
            )
    exposed.sort(key=lambda x: x["distance_km"])

    return {
        "available": True,
        "origin_name": origin_name,
        "origin_lat": float(origin_lat),
        "origin_lon": float(origin_lon),
        "wind_speed_kmh": round(speed_kmh, 1),
        "toward_deg": round(to_bearing, 1),
        "toward_compass": toward_compass,
        "hours_ahead": hrs,
        "reach_km": round(reach_km, 1),
        "cone_lats": cone_lats,
        "cone_lons": cone_lons,
        "centerline_lats": [float(origin_lat), end_lat],
        "centerline_lons": [float(origin_lon), end_lon],
        "exposed_neighbourhoods": exposed,
    }


def compare_neighbourhoods(
    areas: List[str],
    snapshots: List[Dict[str, Any]],
    neighbourhoods: Dict[str, Tuple[float, float]] = BENGALURU_NEIGHBOURHOODS,
) -> List[Dict[str, Any]]:
    """Side-by-side comparison of current and 48h forecasted IDW exposure across 2–3 neighbourhoods."""
    out: List[Dict[str, Any]] = []
    seen = set()
    for name in areas[:4]:
        if name not in neighbourhoods or name in seen:
            continue
        seen.add(name)
        lat, lon = neighbourhoods[name]
        idw = estimate_hyperlocal_idw(lat, lon, snapshots)
        fc = idw["forecast_df"]
        adv = compute_actionable_advisories(pd.DataFrame(), fc)
        aqi_info = idw["aqi_info"]
        peak_aqi = (
            int(round(float(fc["predicted_aqi"].max())))
            if "predicted_aqi" in fc.columns and fc["predicted_aqi"].notna().any()
            else None
        )
        peak_pm25 = (
            round(float(fc["pm25_q50"].max()), 1)
            if "pm25_q50" in fc.columns and fc["pm25_q50"].notna().any()
            else None
        )
        best_win = adv.get("best_outdoor_window")
        out.append(
            {
                "neighbourhood": name,
                "lat": lat,
                "lon": lon,
                "est_pm25": None if idw["est_curr_pm25"] is None else round(float(idw["est_curr_pm25"]), 1),
                "est_pm10": None if idw["est_curr_pm10"] is None else round(float(idw["est_curr_pm10"]), 1),
                "est_aqi": aqi_info.get("aqi"),
                "category": aqi_info.get("category") if aqi_info.get("aqi") is not None else "Insufficient data",
                "peak_48h_pm25": peak_pm25,
                "peak_48h_aqi": peak_aqi,
                "best_3h_window": (
                    f"{best_win['start_ist']}–{best_win['end_ist'][-9:]}"
                    if best_win
                    else "N/A"
                ),
                "nearest_sensor": idw["nearest_station"],
                "distance_km": idw["nearest_distance_km"],
                "confidence": idw["confidence"]["label"],
            }
        )
    return out


def analyze_clean_air_route(
    origin_name: str,
    dest_name: str,
    snapshots: List[Dict[str, Any]],
    n_waypoints: int = 7,
    neighbourhoods: Dict[str, Tuple[float, float]] = BENGALURU_NEIGHBOURHOODS,
) -> Dict[str, Any]:
    """Sample IDW exposure along a Bengaluru corridor and find the cleanest departure window."""
    if origin_name not in neighbourhoods or dest_name not in neighbourhoods:
        raise ValueError("Unknown origin or destination neighbourhood.")
    o_lat, o_lon = neighbourhoods[origin_name]
    d_lat, d_lon = neighbourhoods[dest_name]
    total_km = round(haversine_km(o_lat, o_lon, d_lat, d_lon), 2)

    pts_n = max(3, int(n_waypoints))
    waypoints: List[Dict[str, Any]] = []
    pm25_frames: List[pd.Series] = []
    pm10_frames: List[pd.Series] = []

    for i in range(pts_n):
        t = i / (pts_n - 1)
        wlat = o_lat + t * (d_lat - o_lat)
        wlon = o_lon + t * (d_lon - o_lon)
        idw = estimate_hyperlocal_idw(wlat, wlon, snapshots)
        fc = idw["forecast_df"]
        if "pm25_q50" in fc.columns:
            pm25_frames.append(fc["pm25_q50"].rename(f"wp_{i}"))
        if "pm10_q50" in fc.columns:
            pm10_frames.append(fc["pm10_q50"].rename(f"wp_{i}"))
        waypoints.append(
            {
                "step": i + 1,
                "label": origin_name if i == 0 else (dest_name if i == pts_n - 1 else f"Midpoint {i}"),
                "lat": round(wlat, 4),
                "lon": round(wlon, 4),
                "est_pm25": None if idw["est_curr_pm25"] is None else round(float(idw["est_curr_pm25"]), 1),
                "est_pm10": None if idw["est_curr_pm10"] is None else round(float(idw["est_curr_pm10"]), 1),
                "est_aqi": idw["aqi_info"].get("aqi"),
                "nearest_station": idw["nearest_station"],
            }
        )

    valid_pm25 = [w["est_pm25"] for w in waypoints if w["est_pm25"] is not None]
    valid_pm10 = [w["est_pm10"] for w in waypoints if w["est_pm10"] is not None]
    valid_aqi = [w["est_aqi"] for w in waypoints if w["est_aqi"] is not None]

    corridor_fc = pd.DataFrame()
    best_dep = None
    worst_dep = None
    hourly_series: List[Dict[str, Any]] = []
    if pm25_frames and pm10_frames:
        avg_25 = pd.concat(pm25_frames, axis=1).mean(axis=1)
        avg_10 = pd.concat(pm10_frames, axis=1).mean(axis=1)
        corridor_fc = pd.DataFrame({"pm25_q50": avg_25, "pm10_q50": avg_10})
        adv = compute_actionable_advisories(pd.DataFrame(), corridor_fc)
        best_dep = adv.get("best_outdoor_window")
        worst_dep = adv.get("worst_exposure_window")
        for ts, row in corridor_fc.iterrows():
            hourly_series.append(
                {
                    "time_ist": format_ist(ts),
                    "pm25": None if pd.isna(row["pm25_q50"]) else round(float(row["pm25_q50"]), 1),
                    "pm10": None if pd.isna(row["pm10_q50"]) else round(float(row["pm10_q50"]), 1),
                }
            )

    return {
        "origin": origin_name,
        "destination": dest_name,
        "distance_km": total_km,
        "waypoints": waypoints,
        "current_avg_pm25": round(float(np.mean(valid_pm25)), 1) if valid_pm25 else None,
        "current_avg_pm10": round(float(np.mean(valid_pm10)), 1) if valid_pm10 else None,
        "current_avg_aqi": int(round(float(np.mean(valid_aqi)))) if valid_aqi else None,
        "best_departure_window": best_dep,
        "worst_departure_window": worst_dep,
        "hourly_corridor": hourly_series,
    }


if __name__ == "__main__":
    from fetch import find_bengaluru_stations

    stations, _ = find_bengaluru_stations()
    snaps, hotspots = collect_city_station_snapshots(stations)
    print("Hotspots Leaderboard:")
    print(hotspots[["Hotspot Rank", "Station", "PM2.5 (µg/m³)", "PM10 (µg/m³)", "AQI (est.)", "48h Peak AQI"]])
    print("\nBlind-Spot Ranking:")
    print(rank_monitoring_blind_spots(snaps)[["Neighbourhood", "Nearest Monitor", "Distance to Sensor (km)", "Confidence", "Est. AQI"]])
