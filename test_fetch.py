"""Unit tests for fetch.py cleaning, interpolation, timezone, and caching logic."""

import json
import pandas as pd
import pytest

import fetch


def test_clean_sensor_hours_dedup_and_invalid():
    rows = [
        {"value": 40.0, "period": {"datetimeTo": {"utc": "2026-12-01T01:00:00Z"}}},
        {"value": 50.0, "period": {"datetimeTo": {"utc": "2026-12-01T01:00:00Z"}}},  # dup
        {"value": -5.0, "period": {"datetimeTo": {"utc": "2026-12-01T02:00:00Z"}}},  # negative invalid
        {"value": None, "period": {"datetimeTo": {"utc": "2026-12-01T03:00:00Z"}}},  # none invalid
        {"value": 2500.0, "period": {"datetimeTo": {"utc": "2026-12-01T04:00:00Z"}}},  # extreme invalid
        {"value": 60.0, "period": {"datetimeTo": {"utc": "2026-12-01T05:00:00Z"}}},
    ]
    series, stats = fetch._clean_sensor_hours(rows, "pm25")
    assert stats["invalid_dropped"] == 3
    assert stats["duplicates_merged"] == 1
    assert len(series) == 2
    assert series.iloc[0] == pytest.approx(45.0)
    assert series.iloc[1] == pytest.approx(60.0)


def test_interpolate_only_gaps_le_3_hours():
    idx = pd.date_range("2026-12-01T00:00:00Z", periods=13, freq="1h", tz="UTC")
    # Values at 0, 1 (2h gap: 2,3), 4, 5 (4h gap: 6,7,8,9), 10, 11, 12
    vals = [10.0, 20.0, None, None, 50.0, 60.0, None, None, None, None, 100.0, 110.0, 120.0]
    s = pd.Series(vals, index=idx, dtype="float64")
    filled, mask, report = fetch._interpolate_short_gaps(s, max_gap=3)

    # 2-hour gap (indices 2, 3) should be interpolated linearly: 30, 40
    assert filled.iloc[2] == pytest.approx(30.0)
    assert filled.iloc[3] == pytest.approx(40.0)
    assert bool(mask.iloc[2]) is True
    assert bool(mask.iloc[3]) is True

    # 4-hour gap (indices 6,7,8,9) must remain NaN!
    assert filled.iloc[6:10].isna().all()
    assert not mask.iloc[6:10].any()

    assert report["interpolated_hours"] == 2
    assert report["remaining_gap_hours"] == 4
    assert len(report["remaining_gap_intervals"]) == 1
    assert report["remaining_gap_intervals"][0]["hours"] == 4


def test_to_ist_and_format():
    ist = fetch.format_ist("2026-12-16T00:00:00Z")
    assert ist == "2026-12-16 05:30 IST"


def test_missing_api_key_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAQ_API_KEY", raising=False)
    monkeypatch.setattr(fetch, "load_dotenv", lambda *a, **kw: False)
    with pytest.raises(fetch.OpenAQError, match="OPENAQ_API_KEY"):
        fetch.get_api_key()
