"""CPCB India National Air Quality Index (NAQI) calculation for PM2.5 and PM10."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

AQI_LABEL = "PM-based AQI (estimated)"
MIN_HOURS_FOR_24H_AVG = 16

# Official CPCB 24-hour particulate breakpoints: (BP_Lo, BP_Hi, I_Lo, I_Hi)
# Includes 1-unit transition segments (e.g., 30-31 -> 50-51) so decimal 24h averages
# stay continuous while preserving exact CPCB integer boundary values.
PM25_BREAKPOINTS: List[Tuple[float, float, int, int]] = [
    (0.0, 30.0, 0, 50),
    (30.0, 31.0, 50, 51),
    (31.0, 60.0, 51, 100),
    (60.0, 61.0, 100, 101),
    (61.0, 90.0, 101, 200),
    (90.0, 91.0, 200, 201),
    (91.0, 120.0, 201, 300),
    (120.0, 121.0, 300, 301),
    (121.0, 250.0, 301, 400),
    (250.0, 251.0, 400, 401),
    (251.0, 500.0, 401, 500),
]

PM10_BREAKPOINTS: List[Tuple[float, float, int, int]] = [
    (0.0, 50.0, 0, 50),
    (50.0, 51.0, 50, 51),
    (51.0, 100.0, 51, 100),
    (100.0, 101.0, 100, 101),
    (101.0, 250.0, 101, 200),
    (250.0, 251.0, 200, 201),
    (251.0, 350.0, 201, 300),
    (350.0, 351.0, 300, 301),
    (351.0, 430.0, 301, 400),
    (430.0, 431.0, 400, 401),
    (431.0, 500.0, 401, 500),
]

CATEGORY_METADATA: List[Dict[str, Any]] = [
    {
        "min": 0,
        "max": 50,
        "category": "Good",
        "color": "#00B050",
        "text_color": "#FFFFFF",
        "health_advice": "Air quality is satisfactory with minimal health impact.",
    },
    {
        "min": 51,
        "max": 100,
        "category": "Satisfactory",
        "color": "#92D050",
        "text_color": "#111827",
        "health_advice": "Minor breathing discomfort may occur for sensitive people.",
    },
    {
        "min": 101,
        "max": 200,
        "category": "Moderate",
        "color": "#FACC15",
        "text_color": "#111827",
        "health_advice": (
            "Breathing discomfort likely for people with lung/heart disease, "
            "children, and older adults."
        ),
    },
    {
        "min": 201,
        "max": 300,
        "category": "Poor",
        "color": "#FF9900",
        "text_color": "#111827",
        "health_advice": (
            "Breathing discomfort to most people on prolonged exposure. "
            "Reduce prolonged or heavy outdoor exertion."
        ),
    },
    {
        "min": 301,
        "max": 400,
        "category": "Very Poor",
        "color": "#FF0000",
        "text_color": "#FFFFFF",
        "health_advice": (
            "Respiratory illness likely on prolonged exposure. Avoid outdoor "
            "exercise; sensitive groups should stay indoors and use N95 masks outdoors."
        ),
    },
    {
        "min": 401,
        "max": 500,
        "category": "Severe",
        "color": "#7E0023",
        "text_color": "#FFFFFF",
        "health_advice": (
            "Health emergency: affects healthy people and seriously impacts those "
            "with existing diseases. Avoid all outdoor physical activity."
        ),
    },
]


def calculate_sub_index(
    concentration: Optional[float], pollutant: str
) -> Optional[int]:
    """Compute CPCB sub-index for 24-hour average PM2.5 or PM10 (ug/m^3)."""
    if concentration is None:
        return None
    val = float(concentration)
    if math.isnan(val):
        return None
    if val < 0:
        raise ValueError(f"Concentration must be non-negative, got {val}")

    key = pollutant.lower().strip()
    if key in ("pm25", "pm2.5", "pm2_5"):
        breakpoints = PM25_BREAKPOINTS
    elif key == "pm10":
        breakpoints = PM10_BREAKPOINTS
    else:
        raise ValueError(f"Unsupported pollutant '{pollutant}'. Expected 'pm25' or 'pm10'.")

    max_bp = breakpoints[-1][1]
    if val >= max_bp:
        return 500

    for bp_lo, bp_hi, i_lo, i_hi in breakpoints:
        if bp_lo <= val <= bp_hi:
            ip = ((i_hi - i_lo) / (bp_hi - bp_lo)) * (val - bp_lo) + i_lo
            return int(round(ip))

    return 500


def get_aqi_category_info(aqi: Optional[float]) -> Dict[str, Any]:
    """Return CPCB category, color, and health advice for an AQI value."""
    if aqi is None or math.isnan(float(aqi)):
        return {
            "category": "Unavailable",
            "color": "#6B7280",
            "text_color": "#FFFFFF",
            "health_advice": "Insufficient data to compute PM-based AQI.",
        }
    val = max(0, min(500, int(round(float(aqi)))))
    for entry in CATEGORY_METADATA:
        if entry["min"] <= val <= entry["max"]:
            return {
                "category": entry["category"],
                "color": entry["color"],
                "text_color": entry["text_color"],
                "health_advice": entry["health_advice"],
            }
    last = CATEGORY_METADATA[-1]
    return {
        "category": last["category"],
        "color": last["color"],
        "text_color": last["text_color"],
        "health_advice": last["health_advice"],
    }


def get_aqi_category(aqi: float) -> str:
    """Return the CPCB category name for an AQI value."""
    return get_aqi_category_info(aqi)["category"]


def compute_pm_aqi(
    pm25_24h: Optional[float], pm10_24h: Optional[float]
) -> Dict[str, Any]:
    """Compute PM-based AQI (estimated) from 24-hour average PM2.5 and PM10.

    Official CPCB AQI requires at least 3 pollutants; this function takes the
    higher of the PM2.5 and PM10 sub-indices and labels the result accordingly.
    """
    sub_pm25 = calculate_sub_index(pm25_24h, "pm25")
    sub_pm10 = calculate_sub_index(pm10_24h, "pm10")

    candidates: Dict[str, int] = {}
    if sub_pm25 is not None:
        candidates["PM2.5"] = sub_pm25
    if sub_pm10 is not None:
        candidates["PM10"] = sub_pm10

    if not candidates:
        info = get_aqi_category_info(None)
        return {
            "aqi": None,
            "label": AQI_LABEL,
            "category": info["category"],
            "dominant_pollutant": None,
            "pm25_sub_index": None,
            "pm10_sub_index": None,
            "color": info["color"],
            "text_color": info["text_color"],
            "health_advice": info["health_advice"],
        }

    dominant = max(candidates, key=lambda k: candidates[k])
    aqi_val = candidates[dominant]
    info = get_aqi_category_info(aqi_val)

    return {
        "aqi": aqi_val,
        "label": AQI_LABEL,
        "category": info["category"],
        "dominant_pollutant": dominant,
        "pm25_sub_index": sub_pm25,
        "pm10_sub_index": sub_pm10,
        "color": info["color"],
        "text_color": info["text_color"],
        "health_advice": info["health_advice"],
    }


def eligible_24h_average(
    series: pd.Series, min_hours: int = MIN_HOURS_FOR_24H_AVG
) -> Optional[float]:
    """Return 24h mean only if at least `min_hours` (16/24) readings are valid."""
    if series is None or series.empty:
        return None
    valid = pd.to_numeric(series, errors="coerce").dropna()
    if len(valid) < min_hours:
        return None
    return float(valid.mean())
