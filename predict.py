"""Forecast hourly PM2.5 and PM10 for the next 48 hours using local Chronos-Bolt."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import torch
from chronos import BaseChronosPipeline

from aqi import MIN_HOURS_FOR_24H_AVG, compute_pm_aqi

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "chronos-bolt-small"
DEFAULT_HORIZON = 48
QUANTILE_LEVELS = [0.1, 0.5, 0.9]
MIN_CONTEXT_VALID_HOURS = 24
MAX_CONTEXT_HOURS = 2048

_MODEL_CACHE: Dict[Tuple[str, str], BaseChronosPipeline] = {}


class InsufficientDataError(ValueError):
    """Raised when a station lacks enough historical readings to forecast."""


def get_device() -> str:
    """Use CUDA if available, else CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_pipeline(model_dir: str | Path = DEFAULT_MODEL_DIR) -> BaseChronosPipeline:
    """Load and cache the local Chronos-Bolt pipeline."""
    resolved = str(Path(model_dir).resolve())
    device = get_device()
    cache_key = (resolved, device)
    if cache_key not in _MODEL_CACHE:
        dtype = (
            torch.bfloat16
            if (device == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )
        _MODEL_CACHE[cache_key] = BaseChronosPipeline.from_pretrained(
            resolved,
            device_map=device,
            dtype=dtype,
        )
    return _MODEL_CACHE[cache_key]


def _prepare_context_tensor(series: pd.Series, name: str) -> torch.Tensor:
    """Validate and convert a historical hourly series to a float32 tensor."""
    clean = pd.to_numeric(series, errors="coerce").astype("float32")
    if len(clean) > MAX_CONTEXT_HOURS:
        clean = clean.iloc[-MAX_CONTEXT_HOURS:]

    valid_count = int(clean.notna().sum())
    if valid_count < MIN_CONTEXT_VALID_HOURS:
        raise InsufficientDataError(
            f"Station has only {valid_count} valid hourly {name.upper()} readings "
            f"(minimum {MIN_CONTEXT_VALID_HOURS} required). Please choose another station."
        )
    return torch.tensor(clean.to_numpy(), dtype=torch.float32)


def forecast_series(
    series: pd.Series,
    horizon: int = DEFAULT_HORIZON,
    pipeline: Optional[BaseChronosPipeline] = None,
    name: str = "pm25",
) -> pd.DataFrame:
    """Forecast a single hourly UTC series for `horizon` hours (0.1, 0.5, 0.9 quantiles)."""
    if series.empty:
        raise InsufficientDataError(f"Empty {name.upper()} history; choose another station.")

    pipe = pipeline or load_pipeline()
    context = _prepare_context_tensor(series, name=name)

    quantiles, _ = pipe.predict_quantiles(
        inputs=[context],
        prediction_length=horizon,
        quantile_levels=QUANTILE_LEVELS,
    )
    # Shape: [1, horizon, 3] -> clip negative values to 0
    arr = quantiles[0].detach().cpu().numpy().clip(min=0.0)

    last_ts = pd.to_datetime(series.index.max(), utc=True)
    future_idx = pd.date_range(
        start=last_ts + pd.Timedelta(hours=1),
        periods=horizon,
        freq="1h",
        tz="UTC",
        name="timestamp_utc",
    )
    return pd.DataFrame(
        {
            "q10": arr[:, 0].astype("float64"),
            "q50": arr[:, 1].astype("float64"),
            "q90": arr[:, 2].astype("float64"),
        },
        index=future_idx,
    )


def forecast_pm(
    df: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    pipeline: Optional[BaseChronosPipeline] = None,
) -> pd.DataFrame:
    """Batch-forecast PM2.5 and PM10 for the next `horizon` hours.

    Expects a UTC-indexed DataFrame containing 'pm25' and 'pm10' columns.
    Returns a UTC-indexed DataFrame with q10, q50, q90 for both pollutants.
    """
    if df.empty or "pm25" not in df.columns or "pm10" not in df.columns:
        raise InsufficientDataError(
            "DataFrame must contain non-empty 'pm25' and 'pm10' columns."
        )

    pipe = pipeline or load_pipeline()
    ctx_pm25 = _prepare_context_tensor(df["pm25"], name="pm25")
    ctx_pm10 = _prepare_context_tensor(df["pm10"], name="pm10")

    quantiles, _ = pipe.predict_quantiles(
        inputs=[ctx_pm25, ctx_pm10],
        prediction_length=horizon,
        quantile_levels=QUANTILE_LEVELS,
    )
    arr = quantiles.detach().cpu().numpy().clip(min=0.0)

    last_ts = pd.to_datetime(df.index.max(), utc=True)
    future_idx = pd.date_range(
        start=last_ts + pd.Timedelta(hours=1),
        periods=horizon,
        freq="1h",
        tz="UTC",
        name="timestamp_utc",
    )

    return pd.DataFrame(
        {
            "pm25_q10": arr[0, :, 0].astype("float64"),
            "pm25_q50": arr[0, :, 1].astype("float64"),
            "pm25_q90": arr[0, :, 2].astype("float64"),
            "pm10_q10": arr[1, :, 0].astype("float64"),
            "pm10_q50": arr[1, :, 1].astype("float64"),
            "pm10_q90": arr[1, :, 2].astype("float64"),
        },
        index=future_idx,
    )


def add_predicted_aqi(
    history_df: pd.DataFrame, forecast_df: pd.DataFrame
) -> pd.DataFrame:
    """Compute rolling 24h PM-based AQI (estimated) across the 48h forecast."""
    tail_pm25 = history_df["pm25"].iloc[-23:] if len(history_df) else pd.Series(dtype=float)
    tail_pm10 = history_df["pm10"].iloc[-23:] if len(history_df) else pd.Series(dtype=float)

    combined_pm25 = pd.concat([tail_pm25, forecast_df["pm25_q50"]])
    combined_pm10 = pd.concat([tail_pm10, forecast_df["pm10_q50"]])

    roll_pm25 = (
        combined_pm25.rolling(window=24, min_periods=MIN_HOURS_FOR_24H_AVG)
        .mean()
        .loc[forecast_df.index]
    )
    roll_pm10 = (
        combined_pm10.rolling(window=24, min_periods=MIN_HOURS_FOR_24H_AVG)
        .mean()
        .loc[forecast_df.index]
    )

    aqi_rows = [
        compute_pm_aqi(p25, p10) for p25, p10 in zip(roll_pm25, roll_pm10)
    ]
    out = forecast_df.copy()
    out["pm25_24h_avg"] = roll_pm25.values
    out["pm10_24h_avg"] = roll_pm10.values
    out["predicted_aqi"] = [r["aqi"] for r in aqi_rows]
    out["predicted_category"] = [r["category"] for r in aqi_rows]
    out["predicted_color"] = [r["color"] for r in aqi_rows]
    out["dominant_pollutant"] = [r["dominant_pollutant"] for r in aqi_rows]
    return out


if __name__ == "__main__":
    print(f"Using device: {get_device()}")
    pipe = load_pipeline()
    print(f"Loaded pipeline: {type(pipe).__name__}")
    idx = pd.date_range("2026-12-01T00:00:00Z", periods=96, freq="1h", tz="UTC")
    # Deterministic diurnal test wave (no random data)
    hours = pd.Series(range(96), index=idx, dtype="float64")
    df_sample = pd.DataFrame(
        {
            "pm25": 45.0 + 15.0 * (hours % 24 - 12).abs() / 12.0,
            "pm10": 95.0 + 25.0 * (hours % 24 - 12).abs() / 12.0,
        },
        index=idx,
    )
    fc = forecast_pm(df_sample, horizon=48, pipeline=pipe)
    fc_aqi = add_predicted_aqi(df_sample, fc)
    print("Forecast shape:", fc_aqi.shape)
    print(fc_aqi[["pm25_q10", "pm25_q50", "pm25_q90", "predicted_aqi", "predicted_category"]].head(5))
