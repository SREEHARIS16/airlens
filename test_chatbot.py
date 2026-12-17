"""Unit tests for the NVIDIA NIM grounded chatbot and /api/chat routes."""

import json
import pandas as pd
import pytest
from starlette.testclient import TestClient

import app as web_app
from services import chatbot


def test_resolve_location_variants():
    ind = chatbot.resolve_location("Indiranagar")
    assert round(ind["lat"], 3) == 12.978

    pt = chatbot.resolve_location("12.8850, 77.4500")
    assert pt["matched"] == "coords"
    assert abs(pt["lat"] - 12.8850) < 1e-4

    ctx = chatbot.resolve_location(
        "this area",
        {"focus_name": "Custom Spot", "focus_lat": 13.05, "focus_lon": 77.61},
    )
    assert ctx["matched"] == "ui_context"
    assert ctx["lat"] == 13.05


def test_missing_nvidia_key_raises_config_error(monkeypatch):
    monkeypatch.setattr(chatbot, "load_dotenv", lambda *a, **kw: None)
    monkeypatch.setenv("NVIDIA_API_KEY", "")
    client = TestClient(web_app.app)

    cfg = client.get("/api/chat/config").json()
    assert cfg["configured"] is False

    resp = client.post("/api/chat", json={"message": "How is Indiranagar weather?"})
    assert resp.status_code == 400
    assert "NVIDIA_API_KEY" in resp.json()["error"]


def test_chat_tool_loop_dispatches_gas_and_weather_tools(monkeypatch):
    monkeypatch.setattr(chatbot, "load_dotenv", lambda *a, **kw: None)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-token")

    monkeypatch.setattr(
        chatbot,
        "fetch_s5p_gas",
        lambda **kw: {
            "gas": "NO2",
            "name": "Nitrogen Dioxide (NO2)",
            "unit": "mol/m²",
            "collection": "COPERNICUS/S5P/OFFL/L3_NO2",
            "preset_name": "Custom Circle (13.0285, 77.5197 • 10km)",
            "radius_km": 10.0,
            "latest_observation_date": "2026-12-06",
            "latest_valid_date": "2026-12-04",
            "latest_valid_val": 6.1e-5,
            "map_window_start": "2026-11-07",
            "map_window_end": "2026-12-06",
            "map_mean_val": 5.8e-5,
            "map_max_val": 9.1e-5,
            "peak_lat": 13.03,
            "peak_lon": 77.52,
            "map_valid_coverage_pct": 62.5,
            "unusual_days_count": 1,
            "series": [{"date": "2026-12-01", "is_unusual": True}],
        },
    )

    calls = {"n": 0}

    def fake_nim(api_key, messages, model, use_tools=True):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_satellite_gas_for_location",
                                        "arguments": json.dumps({"location": "Peenya", "gas": "NO2"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        # Confirm second call received real tool payload before answering
        assert any(m.get("role") == "tool" and "6.1e-05" in m.get("content", "") for m in messages)
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Peenya Sentinel-5P NO2 column is 6.1e-05 mol/m² (vertical column, not AQI).",
                    }
                }
            ]
        }

    monkeypatch.setattr(chatbot, "_call_nvidia_nim", fake_nim)
    client = TestClient(web_app.app)
    r = client.post("/api/chat", json={"message": "What is nitrogen dioxide near Peenya?"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert "Sentinel-5P NO2 (GEE)" in body["sources"]
    assert "get_satellite_gas_for_location" in body["tools_used"]
    assert "6.1e-05" in body["reply"]
