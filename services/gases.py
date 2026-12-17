"""Sentinel-5P trace gas analysis via Google Earth Engine (NO2, CO, SO2, CH4).

All Sentinel-5P measurements are atmospheric column concentrations/mixing ratios
from COPERNICUS/S5P/OFFL/L3_* and are never converted to surface AQI.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import ee
import numpy as np
import pandas as pd
import requests

from services.earth_engine import (
    CACHE_DIR,
    EarthEngineConfigError,
    SATELLITE_PRESETS,
    init_earth_engine,
)

UTC_TZ = timezone.utc
IST_TZ = ZoneInfo("Asia/Kolkata")

GASES_DISCLAIMER = (
    "Sentinel-5P measures vertical atmospheric columns from orbit (mol/m² or dry-air ppb), "
    "not ground-level breathing concentration — never converted to surface AQI."
)

# Official GEE Sentinel-5P OFFL L3 dataset definitions
S5P_GASES: Dict[str, Dict[str, Any]] = {
    "NO2": {
        "name": "Nitrogen Dioxide (NO2)",
        "collection": "COPERNICUS/S5P/OFFL/L3_NO2",
        "band": "tropospheric_NO2_column_number_density",
        "unit": "mol/m²",
        "description": "Tropospheric vertical column number density of NO2.",
        "qa_note": "GEE L3 HARP pre-filtered (tropospheric NO2 qa_value > 0.75).",
        "vis_min": 0.0,
        "vis_max": 0.00015,
        "palette": ["#0f172a", "#1e3a8a", "#2563eb", "#06b6d4", "#eab308", "#f97316", "#dc2626"],
    },
    "CO": {
        "name": "Carbon Monoxide (CO)",
        "collection": "COPERNICUS/S5P/OFFL/L3_CO",
        "band": "CO_column_number_density",
        "unit": "mol/m²",
        "description": "Vertically integrated atmospheric column density of CO.",
        "qa_note": "GEE L3 HARP pre-filtered (qa_value > 0.50).",
        "vis_min": 0.02,
        "vis_max": 0.06,
        "palette": ["#0f172a", "#1d4ed8", "#06b6d4", "#10b981", "#facc15", "#f97316", "#dc2626"],
    },
    "SO2": {
        "name": "Sulfur Dioxide (SO2)",
        "collection": "COPERNICUS/S5P/OFFL/L3_SO2",
        "band": "SO2_column_number_density",
        "unit": "mol/m²",
        "description": "SO2 vertical column density at ground level (DOAS retrieval).",
        "qa_note": (
            "GEE L3 HARP pre-filtered (qa_value > 0.50). "
            "Small negative values occur physically from DOAS retrieval noise near the detection limit."
        ),
        "vis_min": -0.0001,
        "vis_max": 0.0005,
        "palette": ["#1e293b", "#38bdf8", "#a7f3d0", "#fde047", "#fb923c", "#ef4444"],
    },
    "CH4": {
        "name": "Methane (CH4)",
        "collection": "COPERNICUS/S5P/OFFL/L3_CH4",
        "band": "CH4_column_volume_mixing_ratio_dry_air_bias_corrected",
        "unit": "ppb",
        "description": "Column-averaged dry-air mixing ratio of methane (XCH4, bias-corrected).",
        "qa_note": "GEE L3 HARP pre-filtered (qa_value > 0.50). Sparse during monsoon/cloudy periods.",
        "vis_min": 1850.0,
        "vis_max": 2020.0,
        "palette": ["#0f172a", "#1e40af", "#0ea5e9", "#22c55e", "#facc15", "#f97316", "#dc2626"],
    },
}

GAS_PRESETS: Dict[str, Tuple[float, float, int]] = {
    "Bengaluru (Citywide 25km)": (12.9716, 77.5946, 25000),
    "Peenya Industrial Zone (10km)": (13.0285, 77.5197, 10000),
    "Whitefield Corridor (10km)": (12.9698, 77.7500, 10000),
    "Silk Board Junction (10km)": (12.9177, 77.6238, 10000),
}


class GasDataError(RuntimeError):
    """Raised when Sentinel-5P data cannot be retrieved from Earth Engine."""


def compute_mad_anomalies(
    df: pd.DataFrame,
    window_days: int = 30,
    z_thresh: float = 2.5,
    min_baseline_days: int = 5,
) -> pd.DataFrame:
    """Flag unusual days using rolling median and scaled MAD over strictly prior days.

    Parameters
    ----------
    df : DataFrame
        Must contain columns ``date`` (datetime-like), ``val`` (float or NaN), ``coverage_pct``.
    window_days : int
        Lookback window length in calendar days strictly before the current day.
    z_thresh : float
        Threshold on ``|z_score|`` above which a day is marked unusual.
    min_baseline_days : int
        Minimum number of valid prior observations required before computing z-score.
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").reset_index(drop=True)

    baseline_medians: List[float] = []
    baseline_mads: List[float] = []
    z_scores: List[float] = []
    is_unusual: List[bool] = []
    directions: List[str] = []

    dates = out["date"].to_list()
    vals = pd.to_numeric(out["val"], errors="coerce").to_numpy(dtype=float)

    for idx, (cur_dt, cur_val) in enumerate(zip(dates, vals)):
        if not np.isfinite(cur_val):
            baseline_medians.append(np.nan)
            baseline_mads.append(np.nan)
            z_scores.append(np.nan)
            is_unusual.append(False)
            directions.append("No Reading")
            continue

        start_dt = cur_dt - timedelta(days=window_days)
        hist_vals = [
            vals[j]
            for j in range(idx)
            if dates[j] >= start_dt and dates[j] < cur_dt and np.isfinite(vals[j])
        ]

        if len(hist_vals) < min_baseline_days:
            baseline_medians.append(np.nan)
            baseline_mads.append(np.nan)
            z_scores.append(np.nan)
            is_unusual.append(False)
            directions.append("Insufficient Baseline")
            continue

        arr = np.asarray(hist_vals, dtype=float)
        med = float(np.median(arr))
        raw_mad = float(np.median(np.abs(arr - med)))
        scaled_mad = 1.4826 * raw_mad

        baseline_medians.append(med)
        baseline_mads.append(scaled_mad)

        if scaled_mad <= 1e-12 or not np.isfinite(scaled_mad):
            z_scores.append(0.0 if abs(cur_val - med) <= 1e-12 else np.nan)
            is_unusual.append(False)
            directions.append("Normal")
            continue

        z = float((cur_val - med) / scaled_mad)
        unusual = abs(z) >= z_thresh
        z_scores.append(z)
        is_unusual.append(unusual)
        if not unusual:
            directions.append("Normal")
        elif z > 0:
            directions.append("High Spike")
        else:
            directions.append("Unusually Low")

    out["baseline_median"] = baseline_medians
    out["baseline_scaled_mad"] = baseline_mads
    out["mad_z_score"] = z_scores
    out["is_unusual"] = is_unusual
    out["anomaly_status"] = directions
    return out


def _bbox_for_point(lat: float, lon: float, half_km: float = 40.0) -> Tuple[float, float, float, float]:
    """Return (west, south, east, north) degree bounds centered on (lat, lon)."""
    dlat = half_km / 111.32
    dlon = half_km / (111.32 * max(0.1, math.cos(math.radians(lat))))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def _fetch_daily_series_chunk(
    col: ee.ImageCollection,
    band: str,
    roi: ee.Geometry,
    start_date: datetime,
    num_days: int,
) -> List[Dict[str, Any]]:
    """Query daily ROI mean and valid-pixel fraction in GEE for a day chunk."""
    start_ee = ee.Date(start_date.strftime("%Y-%m-%d"))
    days = ee.List.sequence(0, num_days - 1)

    def per_day(d_offset):
        d0 = start_ee.advance(d_offset, "day")
        d1 = d0.advance(1, "day")
        day_col = col.filterDate(d0, d1)

        def when_present():
            img = day_col.mean()
            cov_band = img.mask().unmask(0).rename("cov")
            stats = img.addBands(cov_band).reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=roi,
                scale=3000,
                bestEffort=True,
                maxPixels=1_000_000,
            )
            return ee.Feature(
                None,
                {
                    "date": d0.format("YYYY-MM-dd"),
                    "val": stats.get(band),
                    "cov": stats.get("cov"),
                },
            )

        empty = ee.Feature(None, {"date": d0.format("YYYY-MM-dd"), "val": None, "cov": 0.0})
        return ee.Algorithms.If(day_col.size().gt(0), when_present(), empty)

    fc = ee.FeatureCollection(days.map(per_day))
    features = fc.getInfo().get("features", [])
    return [f.get("properties", {}) for f in features]


def fetch_s5p_gas(
    gas: str = "NO2",
    preset_name: str = "Bengaluru (Citywide 25km)",
    months: int = 12,
    baseline_days: int = 30,
    z_thresh: float = 2.5,
    map_window_days: int = 30,
    force_refresh: bool = False,
    custom_lat: Optional[float] = None,
    custom_lon: Optional[float] = None,
    custom_radius_km: Optional[float] = None,
) -> Dict[str, Any]:
    """Fetch 12-month Sentinel-5P time series, valid-pixel coverage, spatial composite, and MAD anomalies."""
    if gas not in S5P_GASES:
        raise ValueError(f"Unsupported gas '{gas}'. Expected one of {list(S5P_GASES.keys())}.")

    if custom_lat is not None and custom_lon is not None:
        lat = float(custom_lat)
        lon = float(custom_lon)
        if not (-85.0 <= lat <= 85.0) or not (-180.0 <= lon <= 180.0):
            raise ValueError(f"Custom coordinates out of range: lat={lat}, lon={lon}.")
        rad_km = 10.0 if custom_radius_km is None else float(custom_radius_km)
        if not (2.0 <= rad_km <= 50.0):
            raise ValueError(f"Custom radius must be between 2 and 50 km (got {rad_km}).")
        radius_m = int(round(rad_km * 1000.0))
        preset_name = f"Custom Circle ({lat:.4f}, {lon:.4f} • {rad_km:.0f}km)"
        slug = f"custom_{lat:.4f}_{lon:.4f}_{radius_m}"
    else:
        if preset_name not in GAS_PRESETS:
            raise ValueError(f"Unknown preset '{preset_name}'. Expected one of {list(GAS_PRESETS.keys())}.")
        lat, lon, radius_m = GAS_PRESETS[preset_name]
        slug = preset_name.lower().replace(" ", "_").replace("(", "").replace(")", "")

    cfg = S5P_GASES[gas]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE_DIR / f"s5p_{gas.lower()}_{slug}_{months}m_v3.json"
    map_png_path = CACHE_DIR / f"s5p_{gas.lower()}_{slug}_map_v3.png"

    if not force_refresh and meta_path.exists() and map_png_path.exists():
        try:
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
            cached_ts = datetime.fromisoformat(cached["fetched_at_utc"])
            if datetime.now(UTC_TZ) - cached_ts < timedelta(hours=6):
                cached["map_image_path"] = str(map_png_path)
                return cached
        except Exception:
            pass

    init_earth_engine()

    roi = ee.Geometry.Point([lon, lat]).buffer(radius_m)
    col = ee.ImageCollection(cfg["collection"]).select(cfg["band"])

    now_utc = datetime.now(UTC_TZ)
    search_start = (now_utc - timedelta(days=45)).strftime("%Y-%m-%d")
    search_end = (now_utc + timedelta(days=2)).strftime("%Y-%m-%d")
    latest_ms = (
        col.filterDate(search_start, search_end)
        .aggregate_max("system:time_start")
        .getInfo()
    )
    if latest_ms is None:
        raise GasDataError(
            f"No recent {gas} observations found in {cfg['collection']} near {preset_name}."
        )

    latest_dt_utc = datetime.fromtimestamp(float(latest_ms) / 1000.0, tz=UTC_TZ)
    end_day_utc = datetime(latest_dt_utc.year, latest_dt_utc.month, latest_dt_utc.day, tzinfo=UTC_TZ)

    display_days = int(round(months * 30.4375))
    total_days = display_days + baseline_days
    start_day_utc = end_day_utc - timedelta(days=total_days - 1)

    rows = _fetch_daily_series_chunk(
        col=col,
        band=cfg["band"],
        roi=roi,
        start_date=start_day_utc,
        num_days=total_days,
    )

    df_all = pd.DataFrame(rows)
    if df_all.empty:
        raise GasDataError(f"Earth Engine returned empty time series for {gas}.")

    df_all["date"] = pd.to_datetime(df_all["date"])
    df_all["val"] = pd.to_numeric(df_all["val"], errors="coerce")
    df_all["coverage_pct"] = pd.to_numeric(df_all["cov"], errors="coerce").fillna(0.0) * 100.0
    df_all = compute_mad_anomalies(
        df_all[["date", "val", "coverage_pct"]],
        window_days=baseline_days,
        z_thresh=z_thresh,
    )

    display_cutoff = pd.Timestamp(end_day_utc - timedelta(days=display_days - 1)).tz_localize(None)
    df_display = df_all[df_all["date"] >= display_cutoff].copy().reset_index(drop=True)

    # Spatial composite over recent map_window_days ending at latest observation day (inclusive)
    map_start = end_day_utc - timedelta(days=map_window_days - 1)
    map_end_excl = end_day_utc + timedelta(days=1)
    map_col = col.filterDate(map_start.strftime("%Y-%m-%d"), map_end_excl.strftime("%Y-%m-%d"))
    composite = map_col.mean()
    cov_composite = composite.mask().unmask(0).rename("cov")
    roi_map_stats = (
        composite.addBands(cov_composite)
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=roi,
            scale=1500,
            bestEffort=True,
            maxPixels=1_000_000,
        )
        .getInfo()
    )

    rad_km_val = radius_m / 1000.0
    half_km = max(rad_km_val * 1.35, rad_km_val + 3.0)
    west, south, east, north = _bbox_for_point(lat, lon, half_km=half_km)
    map_region = ee.Geometry.Rectangle([west, south, east, north])

    # Locally stretch map colors (p05..p98) strictly inside the selected ROI circle
    vis_min = float(cfg["vis_min"])
    vis_max = float(cfg["vis_max"])
    try:
        pcts = composite.reduceRegion(
            reducer=ee.Reducer.percentile([5, 98]),
            geometry=roi,
            scale=1500,
            bestEffort=True,
            maxPixels=1_000_000,
        ).getInfo()
        p5 = pcts.get(f"{cfg['band']}_p5")
        p98 = pcts.get(f"{cfg['band']}_p98")
        if p5 is not None and p98 is not None and float(p98) > float(p5):
            vis_min = float(p5)
            vis_max = float(p98)
    except Exception:
        pass

    peak_lat: Optional[float] = None
    peak_lon: Optional[float] = None
    map_max_val: Optional[float] = None
    try:
        peak_stats = (
            composite.addBands(ee.Image.pixelLonLat())
            .reduceRegion(
                reducer=ee.Reducer.max(3),
                geometry=roi,
                scale=1500,
                bestEffort=True,
                maxPixels=1_000_000,
            )
            .getInfo()
        )
        if peak_stats.get("max") is not None:
            map_max_val = float(peak_stats["max"])
            peak_lon = float(peak_stats["max1"])
            peak_lat = float(peak_stats["max2"])
    except Exception:
        pass

    thumb_url = composite.clip(map_region).getThumbURL(
        {
            "min": vis_min,
            "max": vis_max,
            "palette": cfg["palette"],
            "dimensions": 720,
            "region": map_region,
            "format": "png",
        }
    )
    resp = requests.get(thumb_url, timeout=60)
    resp.raise_for_status()
    map_png_path.write_bytes(resp.content)

    # Summary statistics over the 12-month display window
    valid_mask = df_display["val"].notna()
    days_with_valid = int(valid_mask.sum())
    mean_coverage_pct = float(df_display["coverage_pct"].mean()) if not df_display.empty else 0.0
    latest_valid_row = df_display[valid_mask].iloc[-1] if days_with_valid > 0 else None
    unusual_df = df_display[df_display["is_unusual"]].copy()

    # Format DataFrame records safely for JSON caching (None instead of NaN)
    records = []
    for _, r in df_display.iterrows():
        records.append(
            {
                "date": r["date"].strftime("%Y-%m-%d"),
                "val": None if pd.isna(r["val"]) else float(r["val"]),
                "coverage_pct": float(r["coverage_pct"]),
                "baseline_median": None
                if pd.isna(r["baseline_median"])
                else float(r["baseline_median"]),
                "baseline_scaled_mad": None
                if pd.isna(r["baseline_scaled_mad"])
                else float(r["baseline_scaled_mad"]),
                "mad_z_score": None if pd.isna(r["mad_z_score"]) else float(r["mad_z_score"]),
                "is_unusual": bool(r["is_unusual"]),
                "anomaly_status": str(r["anomaly_status"]),
            }
        )

    result: Dict[str, Any] = {
        "gas": gas,
        "name": cfg["name"],
        "collection": cfg["collection"],
        "band": cfg["band"],
        "unit": cfg["unit"],
        "description": cfg["description"],
        "qa_note": cfg["qa_note"],
        "disclaimer": GASES_DISCLAIMER,
        "preset_name": preset_name,
        "center_lat": lat,
        "center_lon": lon,
        "radius_km": radius_m / 1000.0,
        "bbox": [west, south, east, north],
        "vis_min": vis_min,
        "vis_max": vis_max,
        "palette": cfg["palette"],
        "latest_observation_utc": latest_dt_utc.isoformat(),
        "latest_observation_date": end_day_utc.strftime("%Y-%m-%d"),
        "display_start_date": display_cutoff.strftime("%Y-%m-%d"),
        "display_end_date": end_day_utc.strftime("%Y-%m-%d"),
        "map_window_start": map_start.strftime("%Y-%m-%d"),
        "map_window_end": end_day_utc.strftime("%Y-%m-%d"),
        "map_mean_val": roi_map_stats.get(cfg["band"]),
        "map_max_val": map_max_val,
        "peak_lat": peak_lat,
        "peak_lon": peak_lon,
        "map_valid_coverage_pct": float(roi_map_stats.get("cov") or 0.0) * 100.0,
        "latest_valid_date": None
        if latest_valid_row is None
        else latest_valid_row["date"].strftime("%Y-%m-%d"),
        "latest_valid_val": None if latest_valid_row is None else float(latest_valid_row["val"]),
        "latest_valid_coverage_pct": None
        if latest_valid_row is None
        else float(latest_valid_row["coverage_pct"]),
        "display_total_days": int(len(df_display)),
        "display_valid_days": days_with_valid,
        "mean_valid_coverage_pct": mean_coverage_pct,
        "unusual_days_count": int(len(unusual_df)),
        "z_thresh": float(z_thresh),
        "baseline_days": int(baseline_days),
        "series": records,
        "map_image_path": str(map_png_path),
        "fetched_at_utc": datetime.now(UTC_TZ).isoformat(),
    }

    meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def fetch_s5p_point_map(
    lat: float,
    lon: float,
    site_name: str = "Industrial Zone",
    gas: str = "CH4",
    radius_m: int = 12000,
    lookback_days: int = 75,
    map_window_days: int = 30,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Fetch fast Sentinel-5P satellite-map composite + MAD emission screening for any (lat, lon) site."""
    if gas not in S5P_GASES:
        raise ValueError(f"Unsupported gas '{gas}'. Expected one of {list(S5P_GASES.keys())}.")

    cfg = S5P_GASES[gas]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_site = (
        site_name.lower()
        .replace(" ", "_")
        .replace("—", "")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
    )
    slug = f"{safe_site}_{lat:.4f}_{lon:.4f}_{radius_m}"
    meta_path = CACHE_DIR / f"s5p_site_{gas.lower()}_{slug}.json"
    map_png_path = CACHE_DIR / f"s5p_site_{gas.lower()}_{slug}.png"

    if not force_refresh and meta_path.exists() and map_png_path.exists():
        try:
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
            cached_ts = datetime.fromisoformat(cached["fetched_at_utc"])
            if datetime.now(UTC_TZ) - cached_ts < timedelta(hours=6):
                cached["map_image_path"] = str(map_png_path)
                return cached
        except Exception:
            pass

    init_earth_engine()
    roi = ee.Geometry.Point([lon, lat]).buffer(radius_m)
    col = ee.ImageCollection(cfg["collection"]).select(cfg["band"])

    now_utc = datetime.now(UTC_TZ)
    search_start = (now_utc - timedelta(days=45)).strftime("%Y-%m-%d")
    search_end = (now_utc + timedelta(days=2)).strftime("%Y-%m-%d")
    latest_ms = (
        col.filterDate(search_start, search_end)
        .aggregate_max("system:time_start")
        .getInfo()
    )
    if latest_ms is None:
        raise GasDataError(
            f"No recent {gas} observations found in {cfg['collection']} near {site_name}."
        )

    latest_dt_utc = datetime.fromtimestamp(float(latest_ms) / 1000.0, tz=UTC_TZ)
    end_day_utc = datetime(latest_dt_utc.year, latest_dt_utc.month, latest_dt_utc.day, tzinfo=UTC_TZ)
    start_day_utc = end_day_utc - timedelta(days=lookback_days - 1)

    rows = _fetch_daily_series_chunk(
        col=col,
        band=cfg["band"],
        roi=roi,
        start_date=start_day_utc,
        num_days=lookback_days,
    )
    df_all = pd.DataFrame(rows)
    df_all["date"] = pd.to_datetime(df_all["date"])
    df_all["val"] = pd.to_numeric(df_all["val"], errors="coerce")
    df_all["coverage_pct"] = pd.to_numeric(df_all["cov"], errors="coerce").fillna(0.0) * 100.0
    df_all = compute_mad_anomalies(
        df_all[["date", "val", "coverage_pct"]],
        window_days=30,
        z_thresh=2.0,
    )

    map_start = end_day_utc - timedelta(days=map_window_days - 1)
    map_end_excl = end_day_utc + timedelta(days=1)
    composite = col.filterDate(
        map_start.strftime("%Y-%m-%d"), map_end_excl.strftime("%Y-%m-%d")
    ).mean()
    cov_composite = composite.mask().unmask(0).rename("cov")
    roi_map_stats = (
        composite.addBands(cov_composite)
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=roi,
            scale=1200,
            bestEffort=True,
            maxPixels=1_000_000,
        )
        .getInfo()
    )

    half_km = max(14.0, (radius_m / 1000.0) * 1.55)
    west, south, east, north = _bbox_for_point(lat, lon, half_km=half_km)
    map_region = ee.Geometry.Rectangle([west, south, east, north])

    vis_min = float(cfg["vis_min"])
    vis_max = float(cfg["vis_max"])
    try:
        pcts = composite.reduceRegion(
            reducer=ee.Reducer.percentile([5, 98]),
            geometry=roi,
            scale=1200,
            bestEffort=True,
            maxPixels=1_000_000,
        ).getInfo()
        p5 = pcts.get(f"{cfg['band']}_p5")
        p98 = pcts.get(f"{cfg['band']}_p98")
        if p5 is not None and p98 is not None and float(p98) > float(p5):
            vis_min = float(p5)
            vis_max = float(p98)
    except Exception:
        pass

    peak_lat: Optional[float] = None
    peak_lon: Optional[float] = None
    map_max_val: Optional[float] = None
    try:
        peak_stats = (
            composite.addBands(ee.Image.pixelLonLat())
            .reduceRegion(
                reducer=ee.Reducer.max(3),
                geometry=roi,
                scale=1200,
                bestEffort=True,
                maxPixels=1_000_000,
            )
            .getInfo()
        )
        if peak_stats.get("max") is not None:
            map_max_val = float(peak_stats["max"])
            peak_lon = float(peak_stats["max1"])
            peak_lat = float(peak_stats["max2"])
    except Exception:
        pass

    thumb_url = composite.clip(map_region).getThumbURL(
        {
            "min": vis_min,
            "max": vis_max,
            "palette": cfg["palette"],
            "dimensions": 720,
            "region": map_region,
            "format": "png",
        }
    )
    resp = requests.get(thumb_url, timeout=60)
    resp.raise_for_status()
    map_png_path.write_bytes(resp.content)

    valid_rows = df_all[df_all["val"].notna()]
    latest_valid = valid_rows.iloc[-1] if not valid_rows.empty else None
    recent_unusual_count = int(df_all.tail(map_window_days)["is_unusual"].sum())
    latest_z = (
        None
        if latest_valid is None or pd.isna(latest_valid["mad_z_score"])
        else float(latest_valid["mad_z_score"])
    )
    enhancement = (
        None
        if map_max_val is None
        else float(map_max_val) - float(vis_min)
    )

    is_elevated = bool(
        (latest_z is not None and latest_z >= 2.0)
        or (gas == "CH4" and enhancement is not None and enhancement >= 45.0)
        or (recent_unusual_count >= 2)
    )
    screening_status = (
        f"Elevated {gas} column signal — verify site"
        if is_elevated
        else f"Normal regional {gas} column (no strong S5P anomaly)"
    )

    result: Dict[str, Any] = {
        "gas": gas,
        "name": cfg["name"],
        "collection": cfg["collection"],
        "band": cfg["band"],
        "unit": cfg["unit"],
        "qa_note": cfg["qa_note"],
        "disclaimer": GASES_DISCLAIMER,
        "preset_name": site_name,
        "center_lat": float(lat),
        "center_lon": float(lon),
        "radius_km": radius_m / 1000.0,
        "bbox": [west, south, east, north],
        "vis_min": vis_min,
        "vis_max": vis_max,
        "palette": cfg["palette"],
        "latest_observation_date": end_day_utc.strftime("%Y-%m-%d"),
        "map_window_start": map_start.strftime("%Y-%m-%d"),
        "map_window_end": end_day_utc.strftime("%Y-%m-%d"),
        "map_mean_val": roi_map_stats.get(cfg["band"]),
        "map_max_val": map_max_val,
        "peak_lat": peak_lat,
        "peak_lon": peak_lon,
        "enhancement_over_p05": enhancement,
        "map_valid_coverage_pct": float(roi_map_stats.get("cov") or 0.0) * 100.0,
        "latest_valid_date": None
        if latest_valid is None
        else latest_valid["date"].strftime("%Y-%m-%d"),
        "latest_valid_val": None if latest_valid is None else float(latest_valid["val"]),
        "latest_mad_z": latest_z,
        "recent_unusual_days": recent_unusual_count,
        "is_elevated": is_elevated,
        "screening_status": screening_status,
        "map_image_path": str(map_png_path),
        "fetched_at_utc": datetime.now(UTC_TZ).isoformat(),
    }
    meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
