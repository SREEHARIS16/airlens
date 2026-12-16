"""Unit tests for services/earth_engine.py configuration and helpers."""

from datetime import datetime, timedelta, timezone

import pytest

from services import earth_engine


def test_missing_gee_project_raises(monkeypatch):
    monkeypatch.delenv("GEE_PROJECT", raising=False)
    monkeypatch.setattr(earth_engine, "load_dotenv", lambda *a, **kw: False)
    with pytest.raises(earth_engine.EarthEngineConfigError, match="GEE_PROJECT"):
        earth_engine.get_gee_project()


def test_presets_cover_required_bengaluru_sites():
    for name in ("Bengaluru (Citywide)", "Peenya", "Whitefield", "Silk Board"):
        assert name in earth_engine.SATELLITE_PRESETS


def test_format_age():
    now = datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc)
    assert earth_engine._format_age(now - timedelta(hours=5), now) == "5 hours old"
    assert earth_engine._format_age(now - timedelta(days=3, hours=4), now) == "3 days, 4 hours old"
