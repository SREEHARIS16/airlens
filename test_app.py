"""UI smoke tests for app.py using Streamlit AppTest with deterministic fixtures."""

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

import fetch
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


def test_app_renders_full_dashboard(monkeypatch):
    st.cache_data.clear()
    now_utc = pd.Timestamp.now(tz="UTC").floor("h")
    # Make last reading 5 hours old to verify >3h staleness warning triggers
    end_utc = now_utc - pd.Timedelta(hours=5)
    idx = pd.date_range(end=end_utc, periods=24 * 12, freq="1h", tz="UTC")
    hrs = np.arange(len(idx), dtype=float)
    # High PM2.5 values to trigger Poor+ AQI card and early warning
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

    monkeypatch.setattr(
        fetch, "find_bengaluru_stations", lambda **kw: (stations, stations_meta)
    )
    monkeypatch.setattr(
        fetch, "fetch_station_hourly", lambda *a, **kw: (df, data_meta)
    )
    w_df = _mock_weather_df(now_utc)
    monkeypatch.setattr(
        weather,
        "fetch_weather_hourly",
        lambda **kw: (w_df, {"source": "live", "fetched_at_utc": now_utc.isoformat(), "error": None}),
    )

    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()

    assert len(at.exception) == 0
    assert len(at.warning) >= 1  # >3h staleness warning rendered
    assert len(at.error) >= 1    # Poor+ early warning rendered
    assert len(at.dataframe) >= 1
    md_text = "\n".join(m.value for m in at.markdown)
    assert "AQI as of" in md_text
    assert "7d completeness" in md_text
    assert "forecast hrs elapsed" in md_text
    assert "PM-based AQI (estimated)" in md_text
    assert "Chronos PM2.5 MAE" in md_text
    assert "Hyperlocal Estimate" in md_text
    assert "Live Weather & Dispersion Risk" in md_text
    assert "Resident Action Plan" in md_text


def test_app_insufficient_24h_aqi_displays_insufficient_data(monkeypatch):
    st.cache_data.clear()
    now_utc = pd.Timestamp.now(tz="UTC").floor("h")
    end_utc = now_utc - pd.Timedelta(hours=2)
    idx = pd.date_range(end=end_utc, periods=24 * 8, freq="1h", tz="UTC")
    pm25 = np.full(len(idx), 45.0)
    pm10 = np.full(len(idx), 80.0)
    # Leave only 10 valid hours in the last 24h (< 16 threshold)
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
    monkeypatch.setattr(
        fetch, "find_bengaluru_stations", lambda **kw: (stations, stations_meta)
    )
    monkeypatch.setattr(
        fetch, "fetch_station_hourly", lambda *a, **kw: (df, data_meta)
    )
    w_df = _mock_weather_df(now_utc)
    monkeypatch.setattr(
        weather,
        "fetch_weather_hourly",
        lambda **kw: (w_df, {"source": "live", "fetched_at_utc": now_utc.isoformat(), "error": None}),
    )

    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()

    assert len(at.exception) == 0
    md_text = "\n".join(m.value for m in at.markdown)
    assert "Insufficient data" in md_text
