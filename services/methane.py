"""Unified MARS-S2L methane plume inference service (runs isolated .venv_marss2l subprocess)."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import requests

from services.earth_engine import EarthEngineConfigError, get_gee_project

ROOT_DIR = Path(__file__).resolve().parent.parent
MARSS2L_PYTHON = ROOT_DIR / ".venv_marss2l" / "Scripts" / "python.exe"
WORKER_SCRIPT = ROOT_DIR / "services" / "marss2l_worker.py"
RECENT_WORKER_SCRIPT = ROOT_DIR / "services" / "marss2l_recent_worker.py"
DEFAULT_WEIGHTS = (
    ROOT_DIR / "MARS-S2L" / "trained_models" / "MARSS2L_20250326" / "best_epoch"
)
DEMO_MANIFEST = ROOT_DIR / "demo_samples" / "manifest.json"
METHANE_CACHE_DIR = ROOT_DIR / "cache" / "methane_runs"
RECENT_SCAN_DIR = ROOT_DIR / "cache" / "recent_scans"

UTC_TZ = timezone.utc
IST_TZ = ZoneInfo("Asia/Kolkata")

RECENT_SCAN_SITES: Dict[str, Tuple[float, float]] = {
    "Bengaluru — Peenya Industrial Area": (13.0285, 77.5197),
    "Bengaluru — Bommasandra Industrial Area": (12.8165, 77.6941),
    "Bengaluru — Bellandur / Mandur Waste Corridor": (13.0772, 77.7375),
    "Bengaluru — Mavallipura Landfill": (13.1538, 77.5236),
    "Bengaluru — Whitefield": (12.9698, 77.7500),
}


class MethaneValidationError(ValueError):
    """Raised when uploaded or provided inputs fail GeoTIFF/CRS/band/size checks."""


class MethaneInferenceError(RuntimeError):
    """Raised when the isolated MARS-S2L subprocess fails."""


class MethaneRecentScanError(RuntimeError):
    """Raised when Sentinel-2 L1C Recent Scan preparation fails."""


def get_verified_scenes() -> List[Dict[str, Any]]:
    """Return the 6 prepared benchmark test scenes (3 plume, 3 no-plume) with metadata."""
    if not DEMO_MANIFEST.exists():
        return []
    return json.loads(DEMO_MANIFEST.read_text(encoding="utf-8"))


def _compute_run_key(
    current_path: Path,
    background_path: Path,
    cloudmask_path: Path,
    wind_u: float,
    wind_v: float,
    ground_truth_path: Optional[Path],
) -> str:
    h = hashlib.sha256()
    for p in (current_path, background_path, cloudmask_path, ground_truth_path):
        if p is not None and p.exists():
            st = p.stat()
            h.update(f"{p.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
        else:
            h.update(b"none")
    h.update(f"{wind_u:.6f}:{wind_v:.6f}".encode("utf-8"))
    return h.hexdigest()[:16]


def run_methane_inference(
    current_path: str | Path,
    background_path: str | Path,
    cloudmask_path: str | Path,
    wind_u: float,
    wind_v: float,
    ground_truth_path: Optional[str | Path] = None,
    weights_path: str | Path = DEFAULT_WEIGHTS,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Single shared inference entry point for Verified, Upload, and Recent modes.

    Validates GeoTIFF bands/size/CRS and invokes the isolated .venv_marss2l worker.
    """
    cur_p = Path(current_path)
    bg_p = Path(background_path)
    cm_p = Path(cloudmask_path)
    gt_p = Path(ground_truth_path) if ground_truth_path else None
    w_p = Path(weights_path)

    # Fast extension check before spawning subprocess (worker also enforces full rasterio checks)
    for role, p in (
        ("Current Sentinel-2 image", cur_p),
        ("Background Sentinel-2 image", bg_p),
        ("Cloud mask", cm_p),
        *([("Ground-truth plume mask", gt_p)] if gt_p is not None else []),
    ):
        if not p.exists():
            raise MethaneValidationError(f"{role} file not found: {p}")
        if p.suffix.lower() not in (".tif", ".tiff"):
            raise MethaneValidationError(
                f"{role} '{p.name}' is not a GeoTIFF (.tif/.tiff). "
                "Standard JPG/PNG images cannot be used because MARS-S2L requires "
                "6 multispectral TOA bands (B02, B03, B04, B08, B11, B12) with CRS."
            )

    if not MARSS2L_PYTHON.exists():
        raise MethaneInferenceError(
            f"Isolated marss2l Python environment not found at {MARSS2L_PYTHON}."
        )
    if not w_p.exists():
        raise MethaneInferenceError(
            f"MARS-S2L pretrained weights not found at {w_p}."
        )

    run_key = _compute_run_key(cur_p, bg_p, cm_p, wind_u, wind_v, gt_p)
    out_dir = METHANE_CACHE_DIR / run_key
    result_json = out_dir / "result.json"
    result_npz = out_dir / "result.npz"

    if use_cache and result_json.exists() and result_npz.exists():
        summary = json.loads(result_json.read_text(encoding="utf-8"))
        if summary.get("ok"):
            summary["cached"] = True
            return _attach_arrays(summary, result_npz)

    cmd = [
        str(MARSS2L_PYTHON),
        str(WORKER_SCRIPT),
        "--current",
        str(cur_p),
        "--background",
        str(bg_p),
        "--cloudmask",
        str(cm_p),
        "--wind-u",
        str(float(wind_u)),
        "--wind-v",
        str(float(wind_v)),
        "--weights",
        str(w_p),
        "--out-dir",
        str(out_dir),
    ]
    if gt_p is not None:
        cmd.extend(["--ground-truth", str(gt_p)])

    proc = subprocess.run(
        cmd,
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        timeout=180,
    )

    if result_json.exists():
        payload = json.loads(result_json.read_text(encoding="utf-8"))
    else:
        payload = None

    if proc.returncode != 0 or not payload or not payload.get("ok"):
        err_msg = (
            payload.get("error")
            if isinstance(payload, dict) and payload.get("error")
            else (proc.stderr.strip() or proc.stdout.strip() or f"Exit code {proc.returncode}")
        )
        # Surface GeoTIFF/band/size/CRS errors as MethaneValidationError
        validation_markers = (
            "band",
            "CRS",
            "GeoTIFF",
            "dimensions",
            "Minimum spatial size",
            "finite",
            "JPG/PNG",
        )
        if any(m.lower() in err_msg.lower() for m in validation_markers):
            raise MethaneValidationError(err_msg)
        raise MethaneInferenceError(f"MARS-S2L inference failed: {err_msg}")

    payload["cached"] = False
    return _attach_arrays(payload, result_npz)


def _attach_arrays(summary: Dict[str, Any], npz_path: Path) -> Dict[str, Any]:
    with np.load(str(npz_path)) as data:
        arrays = {k: data[k] for k in data.files}
    summary["arrays"] = arrays
    return summary


def _format_image_age(acq_utc: datetime, now_utc: Optional[datetime] = None) -> str:
    now = now_utc or datetime.now(UTC_TZ)
    delta = max(timedelta(0), now - acq_utc)
    days = delta.days
    hours = delta.seconds // 3600
    if days == 0:
        return f"{hours} hours old"
    if days == 1:
        return f"1 day, {hours} hours old"
    return f"{days} days, {hours} hours old"


def _fetch_openmeteo_wind_uv(lat: float, lon: float, acq_utc: datetime) -> Tuple[float, float, str]:
    """Fetch real 10m wind speed & direction from Open-Meteo at acquisition UTC hour and convert to (u, v)."""
    day_str = acq_utc.astimezone(UTC_TZ).strftime("%Y-%m-%d")
    target_hour = (acq_utc.astimezone(UTC_TZ) + timedelta(minutes=30)).replace(
        minute=0, second=0, microsecond=0
    )
    target_iso = target_hour.strftime("%Y-%m-%dT%H:00")

    age_days = (datetime.now(UTC_TZ) - acq_utc.astimezone(UTC_TZ)).days
    if age_days <= 25:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "wind_speed_10m,wind_direction_10m",
            "wind_speed_unit": "ms",
            "timezone": "UTC",
            "start_date": day_str,
            "end_date": day_str,
        }
        source_label = f"Open-Meteo Forecast/Reanalysis ({target_iso}Z)"
    else:
        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "wind_speed_10m,wind_direction_10m",
            "wind_speed_unit": "ms",
            "timezone": "UTC",
            "start_date": day_str,
            "end_date": day_str,
        }
        source_label = f"Open-Meteo Historical Archive ({target_iso}Z)"

    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    hourly = resp.json().get("hourly", {})
    times = hourly.get("time", [])
    speeds = hourly.get("wind_speed_10m", [])
    dirs = hourly.get("wind_direction_10m", [])
    if target_iso not in times:
        raise MethaneRecentScanError(
            f"Open-Meteo returned no 10m wind entry for {target_iso}Z."
        )
    idx = times.index(target_iso)
    ws = speeds[idx]
    wd = dirs[idx]
    if ws is None or wd is None:
        raise MethaneRecentScanError(
            f"Open-Meteo wind missing for {target_iso}Z."
        )
    # Meteorological direction (degrees from North clockwise): u = -ws*sin(wd), v = -ws*cos(wd)
    rad = math.radians(float(wd))
    u = -float(ws) * math.sin(rad)
    v = -float(ws) * math.cos(rad)
    return u, v, source_label


def run_recent_methane_scan(
    site_name: str,
    lat: float,
    lon: float,
    lookback_days: int = 90,
    max_cloud_pct: int = 20,
    weights_path: str | Path = DEFAULT_WEIGHTS,
    use_cache: bool = True,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Fetch recent Sentinel-2 L1C + background + cloud mask + wind, then run run_methane_inference()."""
    if not MARSS2L_PYTHON.exists():
        raise MethaneInferenceError(
            f"Isolated marss2l Python environment not found at {MARSS2L_PYTHON}."
        )
    gee_project = get_gee_project()

    slug = (
        f"{site_name}_{lat:.4f}_{lon:.4f}_{lookback_days}d_{max_cloud_pct}c"
        .lower()
        .replace(" ", "_")
        .replace("—", "")
        .replace("/", "_")
    )
    scan_dir = RECENT_SCAN_DIR / slug
    meta_path = scan_dir / "scan_metadata.json"

    need_fetch = force_refresh or not use_cache or not meta_path.exists()
    if not need_fetch:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            fetched_age_ok = all(
                Path(meta[k]).exists()
                for k in ("current_tif", "background_tif", "cloudmask_tif")
            )
            if not fetched_age_ok or not meta.get("ok"):
                need_fetch = True
        except Exception:
            need_fetch = True

    if need_fetch:
        cmd = [
            str(MARSS2L_PYTHON),
            str(RECENT_WORKER_SCRIPT),
            "--site-name",
            site_name,
            "--lat",
            str(float(lat)),
            "--lon",
            str(float(lon)),
            "--gee-project",
            gee_project,
            "--out-dir",
            str(scan_dir),
            "--lookback-days",
            str(int(lookback_days)),
            "--max-cloud-pct",
            str(float(max_cloud_pct)),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=300,
        )
        if not meta_path.exists():
            raise MethaneRecentScanError(
                f"Recent Scan worker failed: {proc.stderr.strip() or proc.stdout.strip() or proc.returncode}"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if proc.returncode != 0 or not meta.get("ok"):
            raise MethaneRecentScanError(
                meta.get("error") or proc.stderr.strip() or "Unknown Earth Engine scan failure"
            )
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    acq_utc = datetime.fromisoformat(meta["acquisition_utc"]).astimezone(UTC_TZ)
    bg_utc = datetime.fromisoformat(meta["background_utc"]).astimezone(UTC_TZ)

    wind_u = meta.get("wind_u")
    wind_v = meta.get("wind_v")
    wind_source = meta.get("wind_source")
    if wind_u is None or wind_v is None:
        wind_u, wind_v, wind_source = _fetch_openmeteo_wind_uv(lat=lat, lon=lon, acq_utc=acq_utc)
        meta["wind_u"] = wind_u
        meta["wind_v"] = wind_v
        meta["wind_source"] = wind_source
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Call the exact same unified inference function used by Verified and Upload modes
    result = run_methane_inference(
        current_path=meta["current_tif"],
        background_path=meta["background_tif"],
        cloudmask_path=meta["cloudmask_tif"],
        wind_u=float(wind_u),
        wind_v=float(wind_v),
        ground_truth_path=None,
        weights_path=weights_path,
        use_cache=use_cache and not force_refresh,
    )

    result["recent_scan_meta"] = {
        "site_name": site_name,
        "lat": float(lat),
        "lon": float(lon),
        "dataset": meta["dataset"],
        "target_tile": meta["target_tile"],
        "target_satellite": meta["target_satellite"],
        "acquisition_utc": acq_utc.isoformat(),
        "acquisition_ist": acq_utc.astimezone(IST_TZ).strftime("%Y-%m-%d %H:%M IST"),
        "image_age": _format_image_age(acq_utc),
        "percentage_clear": float(meta["percentage_clear"]),
        "background_tile": meta["background_tile"],
        "background_date_utc": bg_utc.strftime("%Y-%m-%d"),
        "wind_u": float(wind_u),
        "wind_v": float(wind_v),
        "wind_source": str(wind_source),
    }
    return result
