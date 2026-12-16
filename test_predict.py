"""Unit tests for Chronos-Bolt forecasting in predict.py."""

import pandas as pd
import pytest

import predict


def test_forecast_pm_quantiles_non_negative_and_cached():
    idx = pd.date_range("2026-12-01T00:00:00Z", periods=72, freq="1h", tz="UTC")
    # Near-zero series to verify negative quantile forecasts get clipped to 0
    df = pd.DataFrame(
        {
            "pm25": [0.5 if i % 2 == 0 else 1.5 for i in range(72)],
            "pm10": [2.0 if i % 3 == 0 else 4.0 for i in range(72)],
        },
        index=idx,
    )
    p1 = predict.load_pipeline()
    p2 = predict.load_pipeline()
    assert p1 is p2  # Singleton cache works

    fc = predict.forecast_pm(df, horizon=48, pipeline=p1)
    assert len(fc) == 48
    expected_cols = {
        "pm25_q10",
        "pm25_q50",
        "pm25_q90",
        "pm10_q10",
        "pm10_q50",
        "pm10_q90",
    }
    assert set(fc.columns) == expected_cols
    assert (fc >= 0.0).all().all()
    assert fc.index[0] == idx[-1] + pd.Timedelta(hours=1)
    assert fc.index[-1] == idx[-1] + pd.Timedelta(hours=48)

    fc_aqi = predict.add_predicted_aqi(df, fc)
    assert "predicted_aqi" in fc_aqi.columns
    assert "predicted_category" in fc_aqi.columns


def test_insufficient_data_raises():
    idx = pd.date_range("2026-12-01T00:00:00Z", periods=10, freq="1h", tz="UTC")
    df = pd.DataFrame({"pm25": [20.0] * 10, "pm10": [40.0] * 10}, index=idx)
    with pytest.raises(predict.InsufficientDataError):
        predict.forecast_pm(df)
