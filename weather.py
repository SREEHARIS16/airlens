"""Fetch live and 48h forecasted meteorological context from Open-Meteo (no API key)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import requests

from fetch import CACHE_DIR, UTC_TZ

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_LAT = 12.9716
DEFAULT_LON = 77.5946


class WeatherError(RuntimeError):
    """Raised when Open-Meteo weather fetching fails without a cache fallback."""


def compass_direction(degrees: Optional[float]) -> str:
    """Convert wind direction in degrees (0-360) to 8-point compass direction."""
    if degrees is None or pd.isna(degrees):
        return "N/A"
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int(((float(degrees) % 360.0) + 22.5) // 45.0) % 8
    return dirs[idx]


def assess_dispersion_risk(
    wind_speed_kmh: Optional[float],
    humidity_pct: Optional[float],
    precip_mm: Optional[float],
) -> Dict[str, str]:
    """Classify particulate stagnation vs. dispersion risk from weather parameters."""
    if wind_speed_kmh is None or pd.isna(wind_speed_kmh):
        return {
            "level": "Unknown",
            "color": "#64748B",
            "bg": "#F1F5F9",
            "summary": "Weather data unavailable for dispersion assessment.",
        }

    wind = float(wind_speed_kmh)
    hum = float(humidity_pct) if humidity_pct is not None and not pd.isna(humidity_pct) else 60.0
    rain = float(precip_mm) if precip_mm is not None and not pd.isna(precip_mm) else 0.0

    if rain >= 0.5:
        return {
            "level": "Washout / Good Dispersion",
            "color": "#166534",
            "bg": "#DCFCE7",
            "summary": (
                f"Precipitation ({rain:.1f} mm/h) helps wash out airborne PM2.5/PM10."
            ),
        }
    if wind < 6.0:
        hum_note = (
            f" and high humidity ({hum:.0f}%)" if hum >= 75.0 else ""
        )
        return {
            "level": "High Stagnation Risk",
            "color": "#991B1B",
            "bg": "#FEE2E2",
            "summary": (
                f"Calm winds ({wind:.1f} km/h){hum_note} restrict dispersion and "
                "can trap local traffic/construction particulates."
            ),
        }
    if wind < 12.0:
        return {
            "level": "Moderate Dispersion",
            "color": "#92400E",
            "bg": "#FEF3C7",
            "summary": (
                f"Light breeze ({wind:.1f} km/h) provides partial mixing; local "
                "rush-hour spikes can still accumulate."
            ),
        }
    return {
        "level": "Good Dispersion",
        "color": "#166534",
        "bg": "#DCFCE7",
        "summary": (
            f"Stronger winds ({wind:.1f} km/h) actively disperse particulate buildup."
        ),
    }


def _cache_paths(lat: float, lon: float) -> Tuple[Path, Path]:
    key = f"{round(lat, 2)}_{round(lon, 2)}".replace(".", "p")
    return (
        CACHE_DIR / f"weather_{key}.csv",
        CACHE_DIR / f"weather_{key}_meta.json",
    )


def fetch_weather_hourly(
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
    force_refresh: bool = False,
    use_cache_on_error: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch past 7 days + next 48h+ hourly weather from Open-Meteo in UTC."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    csv_path, meta_path = _cache_paths(lat, lon)

    if not force_refresh and csv_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        fetched_at = pd.to_datetime(meta.get("fetched_at_utc"), utc=True, errors="coerce")
        if pd.notna(fetched_at) and (
            pd.Timestamp.now(tz=UTC_TZ) - fetched_at
        ) < pd.Timedelta(minutes=30):
            df = pd.read_csv(csv_path)
            df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
            df = df.set_index("timestamp_utc").sort_index()
            meta["source"] = "cache_fresh"
            return df, meta

    params = {
        "latitude": round(float(lat), 4),
        "longitude": round(float(lon), 4),
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m",
        "past_days": 7,
        "forecast_days": 3,
        "timezone": "UTC",
    }

    try:
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        hourly = payload.get("hourly") or {}
        times = hourly.get("time") or []
        if not times:
            raise WeatherError("Open-Meteo returned empty hourly weather data.")

        df = pd.DataFrame(
            {
                "temperature_2m": hourly.get("temperature_2m"),
                "relative_humidity_2m": hourly.get("relative_humidity_2m"),
                "precipitation": hourly.get("precipitation"),
                "wind_speed_10m": hourly.get("wind_speed_10m"),
                "wind_direction_10m": hourly.get("wind_direction_10m"),
            },
            index=pd.to_datetime(times, utc=True),
        )
        df.index.name = "timestamp_utc"
        df = df.sort_index()

        now_utc = pd.Timestamp.now(tz=UTC_TZ)
        meta: Dict[str, Any] = {
            "source": "live",
            "fetched_at_utc": now_utc.isoformat(),
            "latitude": round(float(lat), 4),
            "longitude": round(float(lon), 4),
            "error": None,
        }

        csv_df = df.reset_index()
        csv_df["timestamp_utc"] = csv_df["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        csv_df.to_csv(csv_path, index=False)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return df, meta

    except Exception as exc:
        if use_cache_on_error and csv_path.exists() and meta_path.exists():
            df = pd.read_csv(csv_path)
            df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
            df = df.set_index("timestamp_utc").sort_index()
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["source"] = "cache_fallback"
            meta["error"] = str(exc)
            return df, meta
        raise WeatherError(f"Failed to fetch Open-Meteo weather: {exc}") from exc


if __name__ == "__main__":
    w_df, w_meta = fetch_weather_hourly(force_refresh=True)
    print(f"Weather rows: {len(w_df)} | source={w_meta['source']}")
    now_hr = pd.Timestamp.now(tz=UTC_TZ).floor("h")
    cur = w_df.loc[:now_hr].iloc[-1]
    print("Current Bengaluru weather:", dict(cur))
    print("Dispersion:", assess_dispersion_risk(cur["wind_speed_10m"], cur["relative_humidity_2m"], cur["precipitation"]))
