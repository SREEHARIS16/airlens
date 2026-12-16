"""Unit tests for Sentinel-5P gases module (services/gases.py)."""

from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from services.earth_engine import EarthEngineConfigError
from services.gases import (
    GASES_DISCLAIMER,
    S5P_GASES,
    compute_mad_anomalies,
    fetch_s5p_gas,
)


def test_s5p_gas_catalog_and_units_no_aqi():
    assert set(S5P_GASES.keys()) == {"NO2", "CO", "SO2", "CH4"}
    assert S5P_GASES["NO2"]["collection"] == "COPERNICUS/S5P/OFFL/L3_NO2"
    assert S5P_GASES["NO2"]["band"] == "tropospheric_NO2_column_number_density"
    assert S5P_GASES["NO2"]["unit"] == "mol/m²"

    assert S5P_GASES["CO"]["collection"] == "COPERNICUS/S5P/OFFL/L3_CO"
    assert S5P_GASES["CO"]["band"] == "CO_column_number_density"
    assert S5P_GASES["CO"]["unit"] == "mol/m²"

    assert S5P_GASES["SO2"]["collection"] == "COPERNICUS/S5P/OFFL/L3_SO2"
    assert S5P_GASES["SO2"]["band"] == "SO2_column_number_density"
    assert S5P_GASES["SO2"]["unit"] == "mol/m²"

    assert S5P_GASES["CH4"]["collection"] == "COPERNICUS/S5P/OFFL/L3_CH4"
    assert S5P_GASES["CH4"]["band"] == "CH4_column_volume_mixing_ratio_dry_air_bias_corrected"
    assert S5P_GASES["CH4"]["unit"] == "ppb"

    assert "never converted to surface AQI" in GASES_DISCLAIMER


def test_mad_anomalies_detects_spike_without_future_leakage():
    base = datetime(2026, 1, 1)
    # 30 prior days alternating around 4.0e-5 with non-zero MAD (~0.2e-5)
    vals = [4.0e-5 + ((-1) ** i) * 0.2e-5 for i in range(30)]
    # Day 30: massive spike; Day 31: normal again
    vals.append(12.0e-5)
    vals.append(4.1e-5)

    df = pd.DataFrame(
        {
            "date": [base + timedelta(days=i) for i in range(len(vals))],
            "val": vals,
            "coverage_pct": [90.0] * len(vals),
        }
    )

    out = compute_mad_anomalies(df, window_days=30, z_thresh=2.5, min_baseline_days=5)

    # First 5 days do not have min_baseline_days prior readings
    assert out.loc[0, "anomaly_status"] == "Insufficient Baseline"
    assert bool(out.loc[0, "is_unusual"]) is False

    # Spike on day 30 is flagged High Spike using only days 0..29
    assert bool(out.loc[30, "is_unusual"]) is True
    assert out.loc[30, "anomaly_status"] == "High Spike"
    assert out.loc[30, "mad_z_score"] > 10.0

    # Baseline on day 31 must stay robust despite day 30 outlier (median stays ~4.0e-5)
    assert abs(out.loc[31, "baseline_median"] - 4.0e-5) < 0.3e-5
    assert bool(out.loc[31, "is_unusual"]) is False


def test_mad_anomalies_handles_zero_mad_and_nans():
    base = datetime(2026, 2, 1)
    df = pd.DataFrame(
        {
            "date": [base + timedelta(days=i) for i in range(12)],
            "val": [1.0] * 10 + [np.nan, 5.0],
            "coverage_pct": [100.0] * 10 + [0.0, 100.0],
        }
    )
    out = compute_mad_anomalies(df, window_days=30, z_thresh=2.5, min_baseline_days=5)
    assert out.loc[10, "anomaly_status"] == "No Reading"
    assert bool(out.loc[10, "is_unusual"]) is False
    # Zero MAD baseline should not divide by zero
    assert bool(out.loc[11, "is_unusual"]) is False


def test_fetch_s5p_gas_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="Unsupported gas"):
        fetch_s5p_gas(gas="O3")
    with pytest.raises(ValueError, match="Unknown preset"):
        fetch_s5p_gas(gas="NO2", preset_name="Mars Crater")


def test_fetch_s5p_gas_propagates_ee_config_error(tmp_path):
    with (
        patch("services.gases.CACHE_DIR", tmp_path),
        patch("services.gases.init_earth_engine", side_effect=EarthEngineConfigError("No project")),
    ):
        with pytest.raises(EarthEngineConfigError, match="No project"):
            fetch_s5p_gas(gas="NO2", force_refresh=True)
