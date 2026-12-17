"""API and HTML/CSS UI smoke tests for Starlette app.py using deterministic fixtures."""

import numpy as np
import pandas as pd
from starlette.testclient import TestClient

import app as web_app
import fetch
from services import air_quality as aq_service
import weather


def _mock_weather_df(now_utc: pd.Timestamp) -> pd.DataFrame:
    idx = pd.date_range(
        start=now_utc.floor("h") - pd.Timedelta(days=2),
        periods=120,
        freq="1h",
        tz="UTC",
    )
    return pd.DataFrame(
        {
            "temperature_2m": [26.0] * len(idx),
            "relative_humidity_2m": [55.0] * len(idx),
            "precipitation": [0.0] * len(idx),
            "wind_speed_10m": [7.5] * len(idx),
            "wind_direction_10m": [90.0] * len(idx),
        },
        index=idx,
    )


def test_html_shell_and_static_assets():
    client = TestClient(web_app.app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "VayuNetra" in r_home.text
    assert "Air Quality" in r_home.text
    assert "Hyperlocal Map" in r_home.text
    assert "Satellite View" in r_home.text
    assert "Trace Gases" in r_home.text
    assert "Methane Plumes" in r_home.text
    assert "aqi-gauge-arc" in r_home.text
    assert "48h history" in r_home.text
    assert "7d history" in r_home.text
    assert "Latest reading (PM2.5)" in r_home.text
    assert r_home.text.find("pm-charts-grid") < r_home.text.find("Data completeness &amp; outlook")
    assert "Cooling Sites" in r_home.text
    assert "view-cooling" in r_home.text
    assert "hyp-route-btn" in r_home.text
    assert "data-hyp-cone" in r_home.text

    r_css = client.get("/static/styles.css")
    assert r_css.status_code == 200
    assert "--bg-canvas" in r_css.text

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "loadStationForecast" in r_js.text


def test_air_quality_endpoints_render_full_payload(monkeypatch):
    aq_service.clear_caches()
    now_utc = pd.Timestamp.now(tz="UTC").floor("h")
    end_utc = now_utc - pd.Timedelta(hours=5)
    idx = pd.date_range(end=end_utc, periods=24 * 12, freq="1h", tz="UTC")
    hrs = np.arange(len(idx), dtype=float)
    pm25 = 105.0 + 15.0 * np.sin(2 * np.pi * hrs / 24.0)
    pm10 = 200.0 + 25.0 * np.sin(2 * np.pi * hrs / 24.0)
    df = pd.DataFrame(
        {
            "pm25": pm25,
            "pm10": pm10,
            "pm25_raw": pm25,
            "pm10_raw": pm10,
            "pm25_interpolated": False,
            "pm10_interpolated": False,
        },
        index=idx,
    )

    stations = [
        {
            "id": 9999,
            "name": "Bengaluru Test Station",
            "locality": "Bengaluru",
            "provider": "CPCB",
            "latitude": 12.9716,
            "longitude": 77.5946,
            "pm25_sensor_id": 1,
            "pm10_sensor_id": 2,
            "last_reported_utc": end_utc.isoformat(),
        }
    ]
    stations_meta = {"source": "live", "fetched_at_utc": now_utc.isoformat(), "error": None}
    data_meta = {
        "station_id": 9999,
        "station_name": "Bengaluru Test Station",
        "source": "live",
        "fetched_at_utc": now_utc.isoformat(),
        "range_start_utc": idx[0].isoformat(),
        "range_end_utc": idx[-1].isoformat(),
        "last_pm25_utc": end_utc.isoformat(),
        "last_pm10_utc": end_utc.isoformat(),
        "total_hours": len(df),
        "valid_pm25_hours": len(df),
        "valid_pm10_hours": len(df),
        "valid_both_hours": len(df),
        "insufficient_data": False,
        "gaps": {
            "pm25": {"interpolated_hours": 0, "remaining_gap_hours": 0, "remaining_gap_intervals": []},
            "pm10": {"interpolated_hours": 0, "remaining_gap_hours": 0, "remaining_gap_intervals": []},
        },
        "error": None,
    }

    monkeypatch.setattr(fetch, "find_bengaluru_stations", lambda **kw: (stations, stations_meta))
    monkeypatch.setattr(fetch, "fetch_station_hourly", lambda *a, **kw: (df, data_meta))
    w_df = _mock_weather_df(now_utc)
    monkeypatch.setattr(
        weather,
        "fetch_weather_hourly",
        lambda **kw: (w_df, {"source": "live", "fetched_at_utc": now_utc.isoformat(), "error": None}),
    )

    client = TestClient(web_app.app)
    r_st = client.get("/api/air-quality/station?station_id=9999")
    assert r_st.status_code == 200
    d = r_st.json()
    assert d["ok"] is True
    assert d["freshness"]["is_stale"] is True
    assert "AQI as of" in d["current_aqi_card"]["title"]
    assert d["current_aqi_card"]["aqi_label"] == "PM-based AQI (estimated)"
    assert d["early_warning_alert"] is not None
    assert d["backtest"]["ok"] is True
    assert len(d["fig_pm25"]["data"]) >= 3
    assert len(d["fig_pm10"]["data"]) >= 3
    for fig in (d["fig_pm25"], d["fig_pm10"]):
        assert fig["layout"]["height"] == 350
        assert fig["layout"]["legend"]["orientation"] == "h"
        ranges = fig["layout"]["meta"]["hist_ranges"]
        assert fig["layout"]["xaxis"]["range"] == ranges["48h"]
        assert ranges["48h"][1] == ranges["7d"][1]

    r_hyp = client.get("/api/air-quality/hyperlocal")
    assert r_hyp.status_code == 200
    assert r_hyp.json()["ok"] is True
    assert r_hyp.json()["downwind_cone"]["available"] is True

    r_rc = client.post(
        "/api/air-quality/route-compare",
        json={"areas": ["Indiranagar", "Whitefield", "Electronic City"], "origin": "Indiranagar", "destination": "Whitefield"},
    )
    assert r_rc.status_code == 200
    rc = r_rc.json()
    assert rc["ok"] is True
    assert len(rc["comparison"]) == 3
    assert rc["route"]["distance_km"] > 5.0
    assert rc["fig_route"] is not None

    r_wx = client.get("/api/air-quality/weather?station_id=9999")
    assert r_wx.status_code == 200
    assert r_wx.json()["ok"] is True
    assert r_wx.json()["best_outdoor_window"] is not None


def test_app_insufficient_24h_aqi_displays_insufficient_data(monkeypatch):
    aq_service.clear_caches()
    now_utc = pd.Timestamp.now(tz="UTC").floor("h")
    end_utc = now_utc - pd.Timedelta(hours=2)
    idx = pd.date_range(end=end_utc, periods=24 * 8, freq="1h", tz="UTC")
    pm25 = np.full(len(idx), 45.0)
    pm10 = np.full(len(idx), 80.0)
    pm25[-20:-6] = np.nan
    pm10[-20:-6] = np.nan
    df = pd.DataFrame(
        {
            "pm25": pm25,
            "pm10": pm10,
            "pm25_raw": pm25,
            "pm10_raw": pm10,
            "pm25_interpolated": False,
            "pm10_interpolated": False,
        },
        index=idx,
    )
    stations = [
        {
            "id": 9998,
            "name": "Bengaluru Gap Test Station",
            "locality": "Bengaluru",
            "provider": "CPCB",
            "latitude": 12.9716,
            "longitude": 77.5946,
            "pm25_sensor_id": 1,
            "pm10_sensor_id": 2,
            "last_reported_utc": end_utc.isoformat(),
        }
    ]
    stations_meta = {"source": "live", "fetched_at_utc": now_utc.isoformat(), "error": None}
    data_meta = {
        "station_id": 9998,
        "station_name": "Bengaluru Gap Test Station",
        "source": "live",
        "fetched_at_utc": now_utc.isoformat(),
        "range_start_utc": idx[0].isoformat(),
        "range_end_utc": idx[-1].isoformat(),
        "last_pm25_utc": end_utc.isoformat(),
        "last_pm10_utc": end_utc.isoformat(),
        "total_hours": len(df),
        "valid_pm25_hours": int(df["pm25"].notna().sum()),
        "valid_pm10_hours": int(df["pm10"].notna().sum()),
        "valid_both_hours": int(df[["pm25", "pm10"]].dropna().shape[0]),
        "insufficient_data": False,
        "gaps": {
            "pm25": {"interpolated_hours": 0, "remaining_gap_hours": 14, "remaining_gap_intervals": []},
            "pm10": {"interpolated_hours": 0, "remaining_gap_hours": 14, "remaining_gap_intervals": []},
        },
        "error": None,
    }
    monkeypatch.setattr(fetch, "find_bengaluru_stations", lambda **kw: (stations, stations_meta))
    monkeypatch.setattr(fetch, "fetch_station_hourly", lambda *a, **kw: (df, data_meta))

    client = TestClient(web_app.app)
    resp = client.get("/api/air-quality/station?station_id=9998")
    assert resp.status_code == 200
    assert resp.json()["current_aqi_card"]["display_val"] == "Insufficient data"


def test_satellite_gases_and_methane_config_routes(monkeypatch):
    client = TestClient(web_app.app)
    assert client.get("/api/health").json()["ok"] is True
    assert client.get("/api/satellite/config").json()["dataset"] == "COPERNICUS/S2_SR_HARMONIZED"
    g_cfg = client.get("/api/gases/config").json()
    assert set(g_cfg["gases"].keys()) == {"NO2", "CO", "SO2", "CH4"}
    m_cfg = client.get("/api/methane/config").json()
    assert len(m_cfg["verified_scenes"]) == 6
    assert "Bengaluru — Bommasandra Industrial Area" in m_cfg["recent_sites"]

    fake_screening = {
        "gas": "CH4",
        "name": "Methane (CH4)",
        "collection": "COPERNICUS/S5P/OFFL/L3_CH4",
        "band": "CH4_column_volume_mixing_ratio_dry_air_bias_corrected",
        "unit": "ppb",
        "preset_name": "Peenya",
        "center_lat": 13.0285,
        "center_lon": 77.5197,
        "radius_km": 12.0,
        "bbox": [77.4, 12.9, 77.6, 13.1],
        "vis_min": 1900.0,
        "vis_max": 1980.0,
        "palette": ["#0f172a", "#dc2626"],
        "latest_observation_date": "2026-12-13",
        "map_window_start": "2026-11-14",
        "map_window_end": "2026-12-13",
        "map_mean_val": 1955.0,
        "map_max_val": 1970.0,
        "peak_lat": 13.03,
        "peak_lon": 77.52,
        "enhancement_over_p05": 25.0,
        "map_valid_coverage_pct": 14.0,
        "latest_valid_date": "2026-12-13",
        "latest_valid_val": 1956.0,
        "latest_mad_z": 0.4,
        "recent_unusual_days": 0,
        "is_elevated": False,
        "screening_status": "Normal regional CH4 column (no strong S5P anomaly)",
        "map_image_path": "nonexistent.png",
    }
    monkeypatch.setattr(web_app, "fetch_s5p_point_map", lambda *a, **kw: fake_screening)
    r_scr = client.post(
        "/api/methane/screening",
        json={"site_name": "Peenya", "lat": 13.0285, "lon": 77.5197, "gas": "CH4"},
    )
    assert r_scr.status_code == 200
    body = r_scr.json()
    assert body["ok"] is True
    assert "fig_map" in body
    assert any("MARS-S2L" in str(tr.get("name", "")) for tr in body["fig_map"]["data"])

    r_bad_rad = client.post(
        "/api/gases/run",
        json={"gas": "NO2", "custom_lat": 13.0, "custom_lon": 77.6, "custom_radius_km": 120.0},
    )
    assert r_bad_rad.status_code == 400
    assert "between 2 and 50 km" in r_bad_rad.json()["error"]

    c_cfg = client.get("/api/cooling/config").json()
    assert c_cfg["label"] == "Candidate site, needs ground check"
    assert c_cfg["weights"] == {"heat": 0.5, "population": 0.3, "area": 0.2}

    fake_cool = {
        "ok": True,
        "label": "Candidate site, needs ground check",
        "worldpop_year": 2026,
        "osm_status": "live",
        "raw_patch_count": 12,
        "post_osm_count": 10,
        "center_lat": 12.9716,
        "center_lon": 77.5946,
        "bbox": [77.45, 12.83, 77.74, 13.11],
        "heat_summary": {"mean_c": 40.0, "p90_c": 44.0, "season_window": "2026-03-01 to 2026-05-31", "scene_count": 6},
        "land_summary": {"candidate_area_ha": 120.0, "candidate_pct_of_roi": 1.2, "dw_scene_count": 40},
        "sites": [
            {
                "rank": 1,
                "lat": 12.97,
                "lon": 77.62,
                "area_ha": 1.2,
                "mean_lst_c": 43.1,
                "pop_500m": 8500,
                "score": 0.91,
                "score_pct": 91.0,
                "label": "Candidate site, needs ground check",
                "reason": "March–May LST 43.1 °C, 8,500 people within 500 m (WorldPop 2026), 1.20 ha",
            }
        ],
    }
    monkeypatch.setattr(web_app, "rank_cooling_sites", lambda *a, **kw: fake_cool)
    r_cool = client.post("/api/cooling/run", json={"radius_km": 15})
    assert r_cool.status_code == 200
    assert r_cool.json()["cooling"]["sites"][0]["rank"] == 1
