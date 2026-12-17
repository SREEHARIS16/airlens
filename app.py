"""VayuNetra (AirLens) Starlette web backend serving the HTML/CSS/JS dashboard & REST APIs."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from fetch import UTC_TZ
from predict import InsufficientDataError, get_device
import spatial
import weather
from services import air_quality as aq_service
from services.cooling import (
    CANDIDATE_SITE_LABEL,
    COMFORT_WEIGHTS,
    CoolingPipelineError,
    SCORE_WEIGHTS,
    compute_bengaluru_comfort_zones,
    enrich_tree_planting_context,
    rank_cooling_sites,
)
from services.earth_engine import (
    S2_SR_COLLECTION,
    SATELLITE_PRESETS,
    EarthEngineConfigError,
    EarthEngineNoSceneError,
    fetch_sentinel2_true_color,
    get_gee_project,
)
from services.gases import (
    GAS_PRESETS,
    GASES_DISCLAIMER,
    S5P_GASES,
    GasDataError,
    fetch_s5p_gas,
    fetch_s5p_point_map,
)
from services.methane import (
    RECENT_SCAN_SITES,
    ROOT_DIR,
    MethaneInferenceError,
    MethaneRecentScanError,
    MethaneValidationError,
    get_verified_scenes,
    run_methane_inference,
    run_recent_methane_scan,
)
from services.plot_builders import (
    build_cooling_sites_map_fig,
    build_gas_figures_json,
    build_methane_result_payload,
    build_s5p_satellite_map_fig,
)
from services.chatbot import (
    ChatbotAPIError,
    ChatbotConfigError,
    DEFAULT_NVIDIA_MODEL,
    get_nvidia_api_key,
    run_chat_turn,
)

STATIC_DIR = ROOT_DIR / "static"
TEMPLATES_DIR = ROOT_DIR / "templates"


def _error_json(message: str, status_code: int = 400, detail: Optional[str] = None) -> JSONResponse:
    return JSONResponse(
        {"ok": False, "error": message, "detail": detail},
        status_code=status_code,
    )


async def index(request: Request) -> HTMLResponse:
    html_path = TEMPLATES_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


async def api_health(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "ok": True,
            "device": get_device().upper(),
            "timezone": "Asia/Kolkata",
        }
    )


async def api_aq_stations(request: Request) -> JSONResponse:
    force_refresh = request.query_params.get("refresh") == "1"
    try:
        stations, meta = await run_in_threadpool(aq_service.get_stations, force_refresh)
        return JSONResponse({"ok": True, "stations": stations, "meta": meta})
    except Exception as exc:
        return _error_json(
            f"Could not fetch Bengaluru stations from OpenAQ v3: {exc}",
            status_code=502,
            detail="Add your OPENAQ_API_KEY inside .env and click Refresh.",
        )


async def api_aq_station(request: Request) -> JSONResponse:
    sid_raw = request.query_params.get("station_id")
    station_id = int(sid_raw) if sid_raw and sid_raw.isdigit() else None
    force_refresh = request.query_params.get("refresh") == "1"
    include_backtest = request.query_params.get("include_backtest", "1") != "0"
    try:
        payload = await run_in_threadpool(
            aq_service.get_station_forecast_payload,
            station_id,
            force_refresh,
            include_backtest,
        )
        return JSONResponse({"ok": True, **payload})
    except InsufficientDataError as exc:
        return _error_json(str(exc), status_code=422)
    except Exception as exc:
        return _error_json(f"Failed to compute station forecast: {exc}", status_code=500)


async def api_aq_backtest(request: Request) -> JSONResponse:
    sid_raw = request.query_params.get("station_id")
    station_id = int(sid_raw) if sid_raw and sid_raw.isdigit() else None
    force_refresh = request.query_params.get("refresh") == "1"
    try:
        bt = await run_in_threadpool(
            aq_service.get_station_backtest_payload, station_id, force_refresh
        )
        return JSONResponse({"ok": True, "backtest": bt})
    except Exception as exc:
        return JSONResponse({"ok": True, "backtest": {"ok": False, "error": str(exc)}})


async def api_aq_hyperlocal(request: Request) -> JSONResponse:
    area = request.query_params.get("area")
    lat_raw = request.query_params.get("lat")
    lon_raw = request.query_params.get("lon")
    cone_raw = request.query_params.get("cone_hours")
    custom_lat = float(lat_raw) if lat_raw else None
    custom_lon = float(lon_raw) if lon_raw else None
    cone_hours = float(cone_raw) if cone_raw else 4.0
    force_refresh = request.query_params.get("refresh") == "1"
    try:
        payload = await run_in_threadpool(
            aq_service.get_hyperlocal_payload,
            area,
            custom_lat,
            custom_lon,
            cone_hours,
            force_refresh,
        )
        return JSONResponse(payload)
    except Exception as exc:
        return _error_json(f"Hyperlocal spatial computation failed: {exc}", status_code=500)


async def api_aq_route_compare(request: Request) -> JSONResponse:
    body = await request.json()
    areas = body.get("areas") or ["Indiranagar", "Whitefield", "Electronic City"]
    origin = str(body.get("origin") or "Indiranagar")
    destination = str(body.get("destination") or "Whitefield")
    force_refresh = bool(body.get("force_refresh", False))
    try:
        payload = await run_in_threadpool(
            aq_service.get_route_compare_payload,
            areas,
            origin,
            destination,
            force_refresh,
        )
        return JSONResponse(payload)
    except ValueError as exc:
        return _error_json(str(exc), status_code=400)
    except Exception as exc:
        return _error_json(f"Route & comparison failed: {exc}", status_code=500)


async def api_aq_weather(request: Request) -> JSONResponse:
    sid_raw = request.query_params.get("station_id")
    station_id = int(sid_raw) if sid_raw and sid_raw.isdigit() else None
    force_refresh = request.query_params.get("refresh") == "1"
    try:
        payload = await run_in_threadpool(
            aq_service.get_weather_payload, station_id, force_refresh
        )
        return JSONResponse({"ok": True, **payload})
    except Exception as exc:
        return _error_json(f"Weather & advisories failed: {exc}", status_code=500)


async def api_satellite_config(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "ok": True,
            "dataset": S2_SR_COLLECTION,
            "presets": list(SATELLITE_PRESETS.keys()),
            "lookbacks": [30, 60, 90, 180],
        }
    )


async def api_satellite_run(request: Request) -> JSONResponse:
    body = await request.json()
    preset = str(body.get("preset") or "Bengaluru (Citywide)")
    max_cloud = int(body.get("max_cloud_pct") or 20)
    lookback = int(body.get("lookback_days") or 90)
    force_refresh = bool(body.get("force_refresh", False))
    try:
        meta = await run_in_threadpool(
            fetch_sentinel2_true_color,
            preset,
            max_cloud,
            lookback,
            force_refresh,
        )
        img_path = Path(meta["image_path"])
        img_b64 = ""
        if img_path.exists():
            img_b64 = "data:image/png;base64," + base64.b64encode(img_path.read_bytes()).decode(
                "ascii"
            )
        return JSONResponse(
            {
                "ok": True,
                "data": {**meta, "gee_project": get_gee_project(), "image_data_uri": img_b64},
            }
        )
    except (EarthEngineConfigError, EarthEngineNoSceneError, ValueError) as exc:
        return _error_json(f"Earth Engine could not load Sentinel-2 imagery: {exc}", status_code=400)
    except Exception as exc:
        return _error_json(f"Satellite retrieval error: {exc}", status_code=500)


async def api_gases_config(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "ok": True,
            "disclaimer": GASES_DISCLAIMER,
            "gases": {
                k: {
                    "name": v["name"],
                    "collection": v["collection"],
                    "band": v["band"],
                    "unit": v["unit"],
                    "description": v["description"],
                }
                for k, v in S5P_GASES.items()
            },
            "presets": list(GAS_PRESETS.keys()),
        }
    )


async def api_gases_run(request: Request) -> JSONResponse:
    body = await request.json()
    gas = str(body.get("gas") or "NO2")
    preset = str(body.get("preset") or list(GAS_PRESETS.keys())[0])
    z_thresh = float(body.get("z_thresh") or 2.5)
    force_refresh = bool(body.get("force_refresh", False))
    raw_lat = body.get("custom_lat")
    raw_lon = body.get("custom_lon")
    raw_rad = body.get("custom_radius_km")
    custom_lat = float(raw_lat) if raw_lat not in (None, "") else None
    custom_lon = float(raw_lon) if raw_lon not in (None, "") else None
    custom_rad = float(raw_rad) if raw_rad not in (None, "") else None
    try:
        data = await run_in_threadpool(
            fetch_s5p_gas,
            gas,
            preset,
            12,
            30,
            z_thresh,
            30,
            force_refresh,
            custom_lat,
            custom_lon,
            custom_rad,
        )
        figs = await run_in_threadpool(build_gas_figures_json, data)
        unusual_rows = [row for row in data["series"] if row.get("is_unusual")]
        summary = {k: v for k, v in data.items() if k not in ("series", "palette")}
        return JSONResponse(
            {
                "ok": True,
                "data": summary,
                "unusual_rows": unusual_rows,
                **figs,
            }
        )
    except (EarthEngineConfigError, GasDataError, ValueError) as exc:
        return _error_json(f"Could not load Sentinel-5P {gas} data: {exc}", status_code=400)
    except Exception as exc:
        return _error_json(f"Gas analysis error: {exc}", status_code=500)


async def api_methane_config(request: Request) -> JSONResponse:
    scenes = await run_in_threadpool(get_verified_scenes)
    return JSONResponse(
        {
            "ok": True,
            "verified_scenes": scenes,
            "recent_sites": {
                k: {"lat": v[0], "lon": v[1]} for k, v in RECENT_SCAN_SITES.items()
            },
        }
    )


async def api_methane_verified(request: Request) -> JSONResponse:
    body = await request.json()
    slug = str(body.get("slug") or "")
    scenes = get_verified_scenes()
    scene = next((s for s in scenes if s["slug"] == slug), None)
    if scene is None:
        return _error_json(f"Unknown verified scene '{slug}'.", status_code=404)
    try:
        res = await run_in_threadpool(
            run_methane_inference,
            ROOT_DIR / scene["current_tif"],
            ROOT_DIR / scene["background_tif"],
            ROOT_DIR / scene["cloudmask_tif"],
            float(scene["wind_u"]),
            float(scene["wind_v"]),
            ROOT_DIR / scene["ground_truth_tif"],
        )
        label = f"{scene['country']} ({scene['location_name']}, {scene['tile_date'][:10]})"
        payload = await run_in_threadpool(build_methane_result_payload, res, label)
        return JSONResponse({"ok": True, "result": payload})
    except (MethaneValidationError, MethaneInferenceError) as exc:
        return _error_json(str(exc), status_code=400)
    except Exception as exc:
        return _error_json(f"Verified inference failed: {exc}", status_code=500)


async def api_methane_upload(request: Request) -> JSONResponse:
    form = await request.form()
    up_cur = form.get("current")
    up_bg = form.get("background")
    up_cm = form.get("cloudmask")
    up_gt = form.get("ground_truth")
    if up_cur is None or up_bg is None or up_cm is None:
        return _error_json(
            "Please upload all 3 required files: Current image, Background image, and Cloud mask.",
            status_code=400,
        )

    try:
        wind_u = float(form.get("wind_u") or 0.0)
        wind_v = float(form.get("wind_v") or 0.0)
    except ValueError:
        return _error_json("Wind U and Wind V must be numeric values (m/s).", status_code=400)

    tmp_dir = Path(tempfile.mkdtemp(prefix="vayunetra_upload_"))

    async def _save(upload_obj, default_name: str) -> Path:
        fname = Path(getattr(upload_obj, "filename", "") or default_name).name
        dest = tmp_dir / fname
        dest.write_bytes(await upload_obj.read())
        return dest

    cur_p = await _save(up_cur, "current.tif")
    bg_p = await _save(up_bg, "background.tif")
    cm_p = await _save(up_cm, "cloudmask.tif")
    gt_p = await _save(up_gt, "ground_truth.tif") if up_gt is not None else None

    try:
        res = await run_in_threadpool(
            run_methane_inference,
            cur_p,
            bg_p,
            cm_p,
            wind_u,
            wind_v,
            gt_p,
        )
        label = f"Uploaded Scene ({cur_p.name})"
        payload = await run_in_threadpool(build_methane_result_payload, res, label)
        return JSONResponse({"ok": True, "result": payload})
    except MethaneValidationError as exc:
        return _error_json(f"Validation Error: {exc}", status_code=400)
    except MethaneInferenceError as exc:
        return _error_json(str(exc), status_code=500)
    except Exception as exc:
        return _error_json(f"Upload inference error: {exc}", status_code=500)


async def api_methane_recent(request: Request) -> JSONResponse:
    body = await request.json()
    site_name = str(body.get("site_name") or list(RECENT_SCAN_SITES.keys())[0])
    lat = float(body.get("lat") or 13.0285)
    lon = float(body.get("lon") or 77.5197)
    lookback = int(body.get("lookback_days") or 90)
    max_cloud = int(body.get("max_cloud_pct") or 25)
    force_refresh = bool(body.get("force_refresh", False))
    try:
        res = await run_in_threadpool(
            run_recent_methane_scan,
            site_name,
            lat,
            lon,
            lookback,
            max_cloud,
            use_cache=True,
            force_refresh=force_refresh,
        )
        rmeta = res["recent_scan_meta"]
        label = f"{rmeta['site_name']} — Acquired {rmeta['acquisition_ist']} ({rmeta['image_age']})"
        payload = await run_in_threadpool(build_methane_result_payload, res, label)
        return JSONResponse({"ok": True, "result": payload})
    except (MethaneRecentScanError, MethaneValidationError, MethaneInferenceError) as exc:
        return _error_json(f"Recent Scan could not complete: {exc}", status_code=400)
    except Exception as exc:
        return _error_json(f"Recent Scan error: {exc}", status_code=500)


async def api_methane_screening(request: Request) -> JSONResponse:
    body = await request.json()
    site_name = str(body.get("site_name") or list(RECENT_SCAN_SITES.keys())[0])
    lat = float(body.get("lat") or 13.0285)
    lon = float(body.get("lon") or 77.5197)
    gas = str(body.get("gas") or "CH4")
    cone_hours = float(body.get("cone_hours") or 4.0)
    force_refresh = bool(body.get("force_refresh", False))
    try:
        data = await run_in_threadpool(
            fetch_s5p_point_map,
            lat,
            lon,
            site_name,
            gas,
            12000,
            75,
            30,
            force_refresh,
        )

        downwind_cone: Dict[str, Any] = {"available": False}
        try:
            origin_lat = float(data["peak_lat"]) if data.get("peak_lat") is not None else lat
            origin_lon = float(data["peak_lon"]) if data.get("peak_lon") is not None else lon
            origin_lbl = f"{site_name} Peak" if data.get("peak_lat") is not None else site_name
            w_df, _ = await run_in_threadpool(weather.fetch_weather_hourly, origin_lat, origin_lon, False)
            now_hr = pd.Timestamp.now(tz=UTC_TZ).floor("h")
            w_slice = w_df.loc[:now_hr]
            cur_w = w_slice.iloc[-1] if not w_slice.empty else w_df.iloc[-1]
            downwind_cone = spatial.compute_downwind_cone(
                origin_lat=origin_lat,
                origin_lon=origin_lon,
                origin_name=origin_lbl,
                wind_speed_kmh=float(cur_w["wind_speed_10m"]),
                wind_from_deg=float(cur_w["wind_direction_10m"]),
                hours_ahead=cone_hours,
            )
        except Exception:
            downwind_cone = {"available": False}

        fig_map = await run_in_threadpool(
            build_s5p_satellite_map_fig, data, 2.0, downwind_cone
        )
        summary = {k: v for k, v in data.items() if k != "palette"}
        return JSONResponse(
            {"ok": True, "screening": summary, "downwind_cone": downwind_cone, "fig_map": fig_map}
        )
    except (EarthEngineConfigError, GasDataError, ValueError) as exc:
        return _error_json(f"Industrial gas screening map error: {exc}", status_code=400)
    except Exception as exc:
        return _error_json(f"Screening map failed: {exc}", status_code=500)


async def api_cooling_config(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "ok": True,
            "label": CANDIDATE_SITE_LABEL,
            "weights": SCORE_WEIGHTS,
            "comfort_weights": COMFORT_WEIGHTS,
            "radii_km": [10, 15, 20],
            "default_radius_km": 15,
            "gee_project": get_gee_project(),
        }
    )


async def api_cooling_run(request: Request) -> JSONResponse:
    body = await request.json()
    radius_km = int(body.get("radius_km") or 15)
    radius_km = max(5, min(25, radius_km))
    force_refresh = bool(body.get("force_refresh", False))
    try:
        res = await run_in_threadpool(
            rank_cooling_sites,
            12.9716,
            77.5946,
            radius_km * 1000,
            10,
            force_refresh,
        )
        snaps = None
        try:
            snaps, _ = await run_in_threadpool(aq_service.get_city_snapshots, False)
        except Exception:
            cached_snaps = aq_service._cache_get("city_snapshots")
            snaps = cached_snaps[0] if cached_snaps else None

        res = await run_in_threadpool(enrich_tree_planting_context, res, snaps)
        comfort_zones = await run_in_threadpool(
            compute_bengaluru_comfort_zones, res, snaps, force_refresh
        )
        res["comfort_zones"] = comfort_zones
        res["comfort_weights"] = COMFORT_WEIGHTS
        default_zone = next(
            (z for z in comfort_zones if z.get("comfort_score") is not None and (z.get("nearby_count") or 0) > 0),
            None,
        ) or next((z for z in comfort_zones if z.get("comfort_score") is not None), None)
        res["default_zone_id"] = (
            default_zone["zone_id"] if default_zone else (comfort_zones[0]["zone_id"] if comfort_zones else None)
        )
        fig_map = await run_in_threadpool(build_cooling_sites_map_fig, res)
        return JSONResponse({"ok": True, "cooling": res, "fig_map": fig_map})
    except (EarthEngineConfigError, CoolingPipelineError, ValueError) as exc:
        return _error_json(f"Cooling Sites pipeline error: {exc}", status_code=400)
    except Exception as exc:
        return _error_json(f"Cooling Sites failed: {exc}", status_code=500)


async def api_chat_config(request: Request) -> JSONResponse:
    configured = True
    err = None
    try:
        get_nvidia_api_key()
    except ChatbotConfigError as exc:
        configured = False
        err = str(exc)
    return JSONResponse(
        {
            "ok": True,
            "configured": configured,
            "model": DEFAULT_NVIDIA_MODEL,
            "error": err,
        }
    )


async def api_chat(request: Request) -> JSONResponse:
    body = await request.json()
    message = str(body.get("message") or "").strip()
    history = body.get("history") or []
    ui_context = body.get("ui_context") or {}
    if not message:
        return _error_json("Please enter a question for VayuNetra AI.", status_code=400)
    try:
        res = await run_in_threadpool(
            run_chat_turn,
            message,
            history,
            ui_context,
        )
        return JSONResponse({"ok": True, **res})
    except ChatbotConfigError as exc:
        return _error_json(str(exc), status_code=400)
    except ValueError as exc:
        return _error_json(str(exc), status_code=400)
    except ChatbotAPIError as exc:
        return _error_json(str(exc), status_code=502)
    except Exception as exc:
        return _error_json(f"Chatbot failed: {exc}", status_code=500)


async def favicon(request: Request) -> Response:
    return Response(status_code=204)


@asynccontextmanager
async def _lifespan(_app: Starlette):
    threading.Thread(target=aq_service.prewarm_defaults, daemon=True).start()
    yield


routes = [
    Route("/", endpoint=index, methods=["GET"]),
    Route("/favicon.ico", endpoint=favicon, methods=["GET"]),
    Route("/api/health", endpoint=api_health, methods=["GET"]),
    Route("/api/air-quality/stations", endpoint=api_aq_stations, methods=["GET"]),
    Route("/api/air-quality/station", endpoint=api_aq_station, methods=["GET"]),
    Route("/api/air-quality/backtest", endpoint=api_aq_backtest, methods=["GET"]),
    Route("/api/air-quality/hyperlocal", endpoint=api_aq_hyperlocal, methods=["GET"]),
    Route("/api/air-quality/route-compare", endpoint=api_aq_route_compare, methods=["POST"]),
    Route("/api/air-quality/weather", endpoint=api_aq_weather, methods=["GET"]),
    Route("/api/cooling/config", endpoint=api_cooling_config, methods=["GET"]),
    Route("/api/cooling/run", endpoint=api_cooling_run, methods=["POST"]),
    Route("/api/satellite/config", endpoint=api_satellite_config, methods=["GET"]),
    Route("/api/satellite/run", endpoint=api_satellite_run, methods=["POST"]),
    Route("/api/gases/config", endpoint=api_gases_config, methods=["GET"]),
    Route("/api/gases/run", endpoint=api_gases_run, methods=["POST"]),
    Route("/api/methane/config", endpoint=api_methane_config, methods=["GET"]),
    Route("/api/methane/verified", endpoint=api_methane_verified, methods=["POST"]),
    Route("/api/methane/upload", endpoint=api_methane_upload, methods=["POST"]),
    Route("/api/methane/recent", endpoint=api_methane_recent, methods=["POST"]),
    Route("/api/methane/screening", endpoint=api_methane_screening, methods=["POST"]),
    Route("/api/chat/config", endpoint=api_chat_config, methods=["GET"]),
    Route("/api/chat", endpoint=api_chat, methods=["POST"]),
    Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
app = Starlette(debug=False, routes=routes, lifespan=_lifespan)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8501)
