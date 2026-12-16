"""Unit tests for CPCB India AQI breakpoint boundaries in aqi.py."""

import pandas as pd
import pytest

from aqi import (
    AQI_LABEL,
    calculate_sub_index,
    compute_pm_aqi,
    eligible_24h_average,
    get_aqi_category,
)


@pytest.mark.parametrize(
    "pm25,expected_sub,expected_cat",
    [
        (0.0, 0, "Good"),
        (30.0, 50, "Good"),
        (30.4, 50, "Good"),
        (30.6, 51, "Satisfactory"),
        (31.0, 51, "Satisfactory"),
        (60.0, 100, "Satisfactory"),
        (61.0, 101, "Moderate"),
        (90.0, 200, "Moderate"),
        (91.0, 201, "Poor"),
        (120.0, 300, "Poor"),
        (121.0, 301, "Very Poor"),
        (250.0, 400, "Very Poor"),
        (251.0, 401, "Severe"),
        (500.0, 500, "Severe"),
        (750.0, 500, "Severe"),
    ],
)
def test_pm25_breakpoint_boundaries(pm25, expected_sub, expected_cat):
    sub = calculate_sub_index(pm25, "pm25")
    assert sub == expected_sub
    assert get_aqi_category(sub) == expected_cat


@pytest.mark.parametrize(
    "pm10,expected_sub,expected_cat",
    [
        (0.0, 0, "Good"),
        (50.0, 50, "Good"),
        (51.0, 51, "Satisfactory"),
        (100.0, 100, "Satisfactory"),
        (101.0, 101, "Moderate"),
        (250.0, 200, "Moderate"),
        (251.0, 201, "Poor"),
        (350.0, 300, "Poor"),
        (351.0, 301, "Very Poor"),
        (430.0, 400, "Very Poor"),
        (431.0, 401, "Severe"),
        (500.0, 500, "Severe"),
        (650.0, 500, "Severe"),
    ],
)
def test_pm10_breakpoint_boundaries(pm10, expected_sub, expected_cat):
    sub = calculate_sub_index(pm10, "pm10")
    assert sub == expected_sub
    assert get_aqi_category(sub) == expected_cat


def test_compute_pm_aqi_picks_higher_sub_index_and_labels():
    # PM2.5 = 91 -> 201 (Poor); PM10 = 100 -> 100 (Satisfactory)
    res = compute_pm_aqi(pm25_24h=91.0, pm10_24h=100.0)
    assert res["aqi"] == 201
    assert res["category"] == "Poor"
    assert res["dominant_pollutant"] == "PM2.5"
    assert res["label"] == AQI_LABEL == "PM-based AQI (estimated)"

    # PM2.5 = 30 -> 50 (Good); PM10 = 351 -> 301 (Very Poor)
    res2 = compute_pm_aqi(pm25_24h=30.0, pm10_24h=351.0)
    assert res2["aqi"] == 301
    assert res2["category"] == "Very Poor"
    assert res2["dominant_pollutant"] == "PM10"


def test_negative_or_invalid_inputs():
    with pytest.raises(ValueError):
        calculate_sub_index(-1.0, "pm25")
    with pytest.raises(ValueError):
        calculate_sub_index(10.0, "no2")

    res_none = compute_pm_aqi(None, None)
    assert res_none["aqi"] is None
    assert res_none["category"] == "Unavailable"


def test_eligible_24h_average_min_16_hours():
    # 15 valid + 9 NaN -> below 16 threshold -> None
    s_15 = pd.Series([50.0] * 15 + [None] * 9)
    assert eligible_24h_average(s_15) is None

    # 16 valid + 8 NaN -> meets 16 threshold -> 50.0
    s_16 = pd.Series([50.0] * 16 + [None] * 8)
    assert eligible_24h_average(s_16) == pytest.approx(50.0)
