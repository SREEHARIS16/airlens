"""Unit tests for leakage-free backtesting in evaluate.py."""

import numpy as np
import pandas as pd
import pytest

import evaluate
from predict import InsufficientDataError


def test_baseline_no_future_leakage():
    idx = pd.date_range("2026-12-01T00:00:00Z", periods=96, freq="1h", tz="UTC")
    # First 48h = 10.0, future 48h = 999.0 (should NEVER leak into baseline)
    vals = [10.0] * 48 + [999.0] * 48
    s = pd.Series(vals, index=idx)
    context = s.iloc[:48]
    future_idx = idx[48:]
    preds = evaluate._same_hour_yesterday_baseline(context, future_idx)
    assert len(preds) == 48
    assert (preds == 10.0).all()


def test_run_backtest_multiple_windows():
    idx = pd.date_range("2026-11-20T00:00:00Z", periods=24 * 14, freq="1h", tz="UTC")
    hrs = np.arange(len(idx), dtype=float)
    df = pd.DataFrame(
        {
            "pm25": 40.0 + 12.0 * np.sin(2 * np.pi * hrs / 24.0),
            "pm10": 90.0 + 20.0 * np.sin(2 * np.pi * hrs / 24.0),
        },
        index=idx,
    )
    res = evaluate.run_backtest(df, num_windows=3)
    assert res["num_windows"] == 3
    assert len(res["windows"]) == 3
    for key in (
        "chronos_pm25_mae",
        "baseline_pm25_mae",
        "chronos_pm10_mae",
        "baseline_pm10_mae",
    ):
        assert key in res["summary"]
        assert res["summary"][key] >= 0.0


def test_run_backtest_insufficient_data():
    idx = pd.date_range("2026-12-01T00:00:00Z", periods=80, freq="1h", tz="UTC")
    df = pd.DataFrame({"pm25": [30.0] * 80, "pm10": [60.0] * 80}, index=idx)
    with pytest.raises(InsufficientDataError):
        evaluate.run_backtest(df, num_windows=3)
