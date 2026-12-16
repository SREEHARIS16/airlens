"""Google Earth Engine initialization and Sentinel-2 true-color retrieval."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from zoneinfo import ZoneInfo

import ee
import requests
from dotenv import load_dotenv

IST_TZ = ZoneInfo("Asia/Kolkata")
UTC_TZ = timezone.utc
CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"

S2_SR_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"

# Presets: (latitude, longitude, buffer_meters)
SATELLITE_PRESETS: Dict[str, Tuple[float, float, int]] = {
    "Bengaluru (Citywide)": (12.9716, 77.5946, 15000),
    "Peenya": (13.0285, 77.5197, 4000),
    "Whitefield": (12.9698, 77.7500, 4000),
    "Silk Board": (12.9177, 77.6238, 4000),
}

_EE_INITIALIZED_PROJECT: Optional[str] = None


class EarthEngineConfigError(RuntimeError):
    """Raised when GEE_PROJECT is missing or Earth Engine authentication fails."""


class EarthEngineNoSceneError(RuntimeError):
    """Raised when no Sentinel-2 scene satisfies the cloud/date filter."""


def get_gee_project() -> str:
    """Read GEE_PROJECT from .env or environment without hardcoding."""
    load_dotenv()
    project = os.getenv("GEE_PROJECT", "").strip()
    if not project:
        raise EarthEngineConfigError(
            "GEE_PROJECT is not set in .env. Add GEE_PROJECT=your_registered_cloud_project "
            "to d:\\Project\\Air\\.env to use Google Earth Engine."
        )
    return project


def init_earth_engine(force: bool = False) -> str:
    """Initialize Earth Engine with the configured GEE_PROJECT."""
    global _EE_INITIALIZED_PROJECT
    project = get_gee_project()
    if _EE_INITIALIZED_PROJECT == project and not force:
        return project

    try:
        ee.Initialize(project=project)
        _EE_INITIALIZED_PROJECT = project
        return project
    except Exception as exc:
        raise EarthEngineConfigError(
            f"Earth Engine initialization failed for project '{project}': {exc}"
        ) from exc


def _format_age(acq_utc: datetime, now_utc: datetime) -> str:
    """Return human-readable image age (e.g. '4 days, 6 hours old')."""
    delta = max(timedelta(0), now_utc - acq_utc)
    days = delta.days
    hours = delta.seconds // 3600
    if days == 0:
        return f"{hours} hours old"
    if days == 1:
        return f"1 day, {hours} hours old"
    return f"{days} days, {hours} hours old"


def fetch_sentinel2_true_color(
    preset_name: str = "Bengaluru (Citywide)",
    max_cloud_pct: int = 20,
    lookback_days: int = 90,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Fetch the most recent clear COPERNICUS/S2_SR_HARMONIZED true-color PNG and metadata."""
    if preset_name not in SATELLITE_PRESETS:
        raise ValueError(f"Unknown satellite preset: {preset_name}")

    lat, lon, radius_m = SATELLITE_PRESETS[preset_name]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = preset_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    img_path = CACHE_DIR / f"s2_{slug}_c{max_cloud_pct}.png"
    meta_path = CACHE_DIR / f"s2_{slug}_c{max_cloud_pct}_meta.json"

    if not force_refresh and img_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        fetched_at = datetime.fromisoformat(meta["fetched_at_utc"])
        if (datetime.now(UTC_TZ) - fetched_at) < timedelta(minutes=60):
            meta["image_path"] = str(img_path)
            meta["source"] = "cache_fresh"
            return meta

    project = init_earth_engine()
    now_utc = datetime.now(UTC_TZ)
    start_utc = now_utc - timedelta(days=lookback_days)

    roi = ee.Geometry.Point([lon, lat]).buffer(radius_m).bounds()
    collection = (
        ee.ImageCollection(S2_SR_COLLECTION)
        .filterBounds(roi)
        .filterDate(start_utc.strftime("%Y-%m-%d"), (now_utc + timedelta(days=1)).strftime("%Y-%m-%d"))
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud_pct))
        .sort("system:time_start", False)
    )

    count = int(collection.size().getInfo())
    if count == 0:
        raise EarthEngineNoSceneError(
            f"No {S2_SR_COLLECTION} scenes found for {preset_name} in the last "
            f"{lookback_days} days with cloud cover < {max_cloud_pct}%. "
            "Try increasing the max cloud cover slider."
        )

    image = ee.Image(collection.first())
    props = image.toDictionary(
        ["system:time_start", "CLOUDY_PIXEL_PERCENTAGE", "MGRS_TILE", "PRODUCT_ID"]
    ).getInfo()
    scene_id = image.get("system:index").getInfo()

    ts_ms = props.get("system:time_start")
    if ts_ms is None:
        raise EarthEngineNoSceneError("Matched Sentinel-2 image is missing system:time_start.")

    acq_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC_TZ)
    acq_ist = acq_utc.astimezone(IST_TZ)

    vis_params = {
        "bands": ["B4", "B3", "B2"],
        "min": 0,
        "max": 3000,
        "gamma": 1.35,
        "region": roi,
        "dimensions": 900,
        "format": "png",
    }
    thumb_url = image.getThumbURL(vis_params)
    resp = requests.get(thumb_url, timeout=45)
    resp.raise_for_status()
    img_path.write_bytes(resp.content)

    meta = {
        "source": "earth_engine",
        "project": project,
        "dataset": S2_SR_COLLECTION,
        "preset": preset_name,
        "center_lat": lat,
        "center_lon": lon,
        "radius_m": radius_m,
        "scene_id": scene_id,
        "product_id": props.get("PRODUCT_ID", scene_id),
        "mgrs_tile": props.get("MGRS_TILE", "N/A"),
        "cloud_pct": round(float(props.get("CLOUDY_PIXEL_PERCENTAGE", 0.0)), 2),
        "acquisition_utc": acq_utc.isoformat(),
        "acquisition_ist": acq_ist.strftime("%Y-%m-%d %H:%M IST"),
        "image_age": _format_age(acq_utc, now_utc),
        "fetched_at_utc": now_utc.isoformat(),
        "image_path": str(img_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
