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


if __name__ == "__main__":
    from fetch import find_bengaluru_stations

    stations, _ = find_bengaluru_stations()
    snaps, hotspots = collect_city_station_snapshots(stations)
    print("Hotspots Leaderboard:")
    print(hotspots[["Hotspot Rank", "Station", "PM2.5 (µg/m³)", "PM10 (µg/m³)", "AQI (est.)", "48h Peak AQI"]])
    print("\nBlind-Spot Ranking:")
    print(rank_monitoring_blind_spots(snaps)[["Neighbourhood", "Nearest Monitor", "Distance to Sensor (km)", "Confidence", "Est. AQI"]])
