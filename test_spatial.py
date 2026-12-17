"""Unit tests for spatial.py IDW interpolation, blind spots, and advisories."""

import pandas as pd
import pytest

import spatial


def test_haversine_known_distance():
    # Indiranagar to Koramangala ~5.1 km
    d = spatial.haversine_km(12.9784, 77.6408, 12.9352, 77.6245)
    assert 4.5 <= d <= 5.8


def test_estimate_hyperlocal_idw_weights_and_confidence():
    now_hr = pd.Timestamp.now(tz="UTC").floor("h")
    fc_idx = pd.date_range(start=now_hr + pd.Timedelta(hours=1), periods=48, freq="1h", tz="UTC")
    fc_near = pd.DataFrame(
        {
            "pm25_q10": [30.0] * 48,
            "pm25_q50": [40.0] * 48,
            "pm25_q90": [50.0] * 48,
            "pm10_q10": [60.0] * 48,
            "pm10_q50": [80.0] * 48,
            "pm10_q90": [100.0] * 48,
            "predicted_aqi": [80.0] * 48,
        },
        index=fc_idx,
    )
    fc_far = fc_near.copy()
    fc_far["pm25_q50"] = 100.0
    fc_far["predicted_aqi"] = 230.0

    snapshots = [
        {
            "id": 1,
            "name": "Near Station",
            "latitude": 12.9784,
            "longitude": 77.6408,
            "curr_pm25": 40.0,
            "curr_pm10": 80.0,
            "avg24_pm25": 40.0,
            "avg24_pm10": 80.0,
            "aqi_info": {"aqi": 80, "category": "Satisfactory"},
            "forecast_df": fc_near,
        },
        {
            "id": 2,
            "name": "Far Station",
            "latitude": 12.8452,
            "longitude": 77.6602,  # ~15 km away
            "curr_pm25": 100.0,
            "curr_pm10": 200.0,
            "avg24_pm25": 100.0,
            "avg24_pm10": 200.0,
            "aqi_info": {"aqi": 233, "category": "Poor"},
            "forecast_df": fc_far,
        },
    ]

    # Query right next to Near Station
    res = spatial.estimate_hyperlocal_idw(12.9784, 77.6408, snapshots)
    assert res["nearest_station"] == "Near Station"
    assert res["confidence"]["label"] == "High Confidence"
    # Weight on Near Station dominates heavily (>99%)
    assert res["est_curr_pm25"] == pytest.approx(40.0, abs=0.5)
    assert res["forecast_df"]["pm25_q50"].iloc[0] == pytest.approx(40.0, abs=0.5)


def test_compute_actionable_advisories():
    now_utc = pd.Timestamp("2026-12-16T08:00:00Z")
    hist_idx = pd.date_range("2026-12-10T00:00:00Z", periods=24 * 6, freq="1h", tz="UTC")
    hist_df = pd.DataFrame(
        {
            "pm25": [30.0 + (ts.tz_convert("Asia/Kolkata").hour) for ts in hist_idx],
            "pm10": [60.0 + (ts.tz_convert("Asia/Kolkata").hour) for ts in hist_idx],
        },
        index=hist_idx,
    )
    fc_idx = pd.date_range("2026-12-16T09:00:00Z", periods=12, freq="1h", tz="UTC")
    # Hours 0..2 cleanest (10 ug/m3), hours 6..8 worst (120 ug/m3)
    pm25_vals = [10.0, 10.0, 10.0, 50.0, 50.0, 50.0, 120.0, 120.0, 120.0, 40.0, 40.0, 40.0]
    fc_df = pd.DataFrame(
        {
            "pm25_q50": pm25_vals,
            "pm10_q50": [v * 2.0 for v in pm25_vals],
        },
        index=fc_idx,
    )
    adv = spatial.compute_actionable_advisories(hist_df, fc_df, now_utc=now_utc)
    assert adv["best_outdoor_window"]["avg_pm25"] == pytest.approx(10.0)
    assert adv["worst_exposure_window"]["avg_pm25"] == pytest.approx(120.0)
    assert len(adv["diurnal_profile"]) == 24
    assert adv["peak_hours_ist"][0] == 23


def test_downwind_cone_and_route_compare():
    # Wind blowing FROM West (270 deg) at 10 km/h -> goes EAST (90 deg) from Silk Board (~Marathahalli/Whitefield)
    cone = spatial.compute_downwind_cone(
        origin_lat=12.96,
        origin_lon=77.60,
        origin_name="Test Hotspot",
        wind_speed_kmh=10.0,
        wind_from_deg=270.0,
        hours_ahead=4.0,
    )
    assert cone["available"] is True
    assert cone["toward_compass"] == "E"
    assert cone["reach_km"] == 28.0  # capped at 28 km (40 km uncapped)
    exposed_names = [e["neighbourhood"] for e in cone["exposed_neighbourhoods"]]
    assert "Whitefield" in exposed_names

    now_hr = pd.Timestamp.now(tz="UTC").floor("h")
    fc_idx = pd.date_range(start=now_hr + pd.Timedelta(hours=1), periods=12, freq="1h", tz="UTC")
    pm25_series = [15.0, 15.0, 15.0, 75.0, 75.0, 75.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0]
    fc = pd.DataFrame(
        {
            "pm25_q10": pm25_series,
            "pm25_q50": pm25_series,
            "pm25_q90": pm25_series,
            "pm10_q10": [v * 2 for v in pm25_series],
            "pm10_q50": [v * 2 for v in pm25_series],
            "pm10_q90": [v * 2 for v in pm25_series],
            "predicted_aqi": [60.0] * 12,
        },
        index=fc_idx,
    )
    snaps = [
        {
            "id": 1,
            "name": "Central",
            "latitude": 12.97,
            "longitude": 77.65,
            "curr_pm25": 45.0,
            "curr_pm10": 90.0,
            "avg24_pm25": 45.0,
            "avg24_pm10": 90.0,
            "aqi_info": {"aqi": 82, "category": "Satisfactory"},
            "forecast_df": fc,
        }
    ]
    comp = spatial.compare_neighbourhoods(["Indiranagar", "Whitefield", "Electronic City"], snaps)
    assert len(comp) == 3
    route = spatial.analyze_clean_air_route("Indiranagar", "Whitefield", snaps, n_waypoints=5)
    assert route["distance_km"] > 5.0
    assert len(route["waypoints"]) == 5
    assert route["best_departure_window"]["avg_pm25"] == pytest.approx(15.0)
