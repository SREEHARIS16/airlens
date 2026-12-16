"""Backtest Chronos-Bolt 48h forecasts against a 'same hour yesterday' baseline."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from chronos import BaseChronosPipeline

from predict import (
    DEFAULT_HORIZON,
    InsufficientDataError,
    MIN_CONTEXT_VALID_HOURS,
    forecast_pm,
    load_pipeline,
)

MIN_BACKTEST_CONTEXT_HOURS = 72
DEFAULT_NUM_WINDOWS = 5


def _same_hour_yesterday_baseline(
    context_series: pd.Series,
    future_index: pd.DatetimeIndex,
) -> pd.Series:
    """Predict each future hour using the most recent pre-cutoff value at that hour of day.

    For hours 1..24 ahead this equals `t - 24h`; for hours 25..48 ahead it uses the
    last observed value at that same hour of day strictly before the forecast window,
    ensuring zero data leakage.
    """
    valid = context_series.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=future_index, dtype="float64")

    # Map hour-of-day (0..23) -> most recent valid reading strictly in context
    last_by_hour: Dict[int, float] = {}
    for ts, val in valid.items():
        last_by_hour[ts.hour] = float(val)

    fallback_last = float(valid.iloc[-1])
    preds = []
    for ts in future_index:
        # Prefer exact t - 24h if present in context, else most recent reading at ts.hour
        t_minus_24 = ts - pd.Timedelta(hours=24)
        if t_minus_24 in valid.index:
            preds.append(float(valid.loc[t_minus_24]))
        else:
            preds.append(last_by_hour.get(ts.hour, fallback_last))
    return pd.Series(preds, index=future_index, dtype="float64")


def _compute_mae(y_true: pd.Series, y_pred: pd.Series) -> Optional[float]:
    """Mean Absolute Error over non-null paired observations."""
    paired = pd.concat([y_true.rename("y"), y_pred.rename("yhat")], axis=1).dropna()
    if paired.empty:
        return None
    return float(np.mean(np.abs(paired["y"] - paired["yhat"])))


def run_backtest(
    df: pd.DataFrame,
    num_windows: int = DEFAULT_NUM_WINDOWS,
    horizon: int = DEFAULT_HORIZON,
    step_hours: int = DEFAULT_HORIZON,
    min_context_hours: int = MIN_BACKTEST_CONTEXT_HOURS,
    pipeline: Optional[BaseChronosPipeline] = None,
) -> Dict[str, Any]:
    """Evaluate Chronos-Bolt vs 'same hour yesterday' over past 48h windows.

    Strictly slices `df.loc[:cutoff]` before each 48h window so no future
    data leaks into either Chronos-Bolt or the baseline.
    """
    if df.empty or "pm25" not in df.columns or "pm10" not in df.columns:
        raise InsufficientDataError("History DataFrame is missing pm25/pm10 columns.")

    df = df.sort_index()
    total_hours = len(df)
    if total_hours < min_context_hours + horizon:
        raise InsufficientDataError(
            f"Station has {total_hours} hours of history; at least "
            f"{min_context_hours + horizon} hours are needed for backtesting. "
            "Please select another station."
        )

    pipe = pipeline or load_pipeline()
    truth_pm25_col = "pm25_raw" if "pm25_raw" in df.columns else "pm25"
    truth_pm10_col = "pm10_raw" if "pm10_raw" in df.columns else "pm10"

    # Build candidate window end indices walking backwards from the end of df
    window_results: List[Dict[str, Any]] = []
    pm25_chronos_errs: List[np.ndarray] = []
    pm25_base_errs: List[np.ndarray] = []
    pm10_chronos_errs: List[np.ndarray] = []
    pm10_base_errs: List[np.ndarray] = []

    end_pos = total_hours
    attempts = 0
    max_attempts = num_windows * 3

    while (
        len(window_results) < num_windows
        and end_pos - horizon >= min_context_hours
        and attempts < max_attempts
    ):
        attempts += 1
        start_pos = end_pos - horizon
        cutoff_ts = df.index[start_pos - 1]
        context_df = df.iloc[:start_pos]
        target_df = df.iloc[start_pos:end_pos]
        end_pos -= step_hours

        # Ensure context has enough valid observations for Chronos
        if (
            context_df["pm25"].notna().sum() < MIN_CONTEXT_VALID_HOURS
            or context_df["pm10"].notna().sum() < MIN_CONTEXT_VALID_HOURS
        ):
            continue

        # Ensure target window has meaningful real ground-truth readings
        y_pm25 = target_df[truth_pm25_col]
        y_pm10 = target_df[truth_pm10_col]
        if y_pm25.notna().sum() < 12 or y_pm10.notna().sum() < 12:
            continue

        fc = forecast_pm(context_df, horizon=horizon, pipeline=pipe)
        # Reindex target onto fc.index in case there were interior missing timestamps
        y_pm25_aligned = y_pm25.reindex(fc.index)
        y_pm10_aligned = y_pm10.reindex(fc.index)

        base_pm25 = _same_hour_yesterday_baseline(context_df["pm25"], fc.index)
        base_pm10 = _same_hour_yesterday_baseline(context_df["pm10"], fc.index)

        c_pm25_mae = _compute_mae(y_pm25_aligned, fc["pm25_q50"])
        b_pm25_mae = _compute_mae(y_pm25_aligned, base_pm25)
        c_pm10_mae = _compute_mae(y_pm10_aligned, fc["pm10_q50"])
        b_pm10_mae = _compute_mae(y_pm10_aligned, base_pm10)

        if None in (c_pm25_mae, b_pm25_mae, c_pm10_mae, b_pm10_mae):
            continue

        valid_25 = y_pm25_aligned.notna()
        valid_10 = y_pm10_aligned.notna()
        pm25_chronos_errs.append(
            np.abs(y_pm25_aligned[valid_25] - fc.loc[valid_25, "pm25_q50"]).to_numpy()
        )
        pm25_base_errs.append(
            np.abs(y_pm25_aligned[valid_25] - base_pm25.loc[valid_25]).to_numpy()
        )
        pm10_chronos_errs.append(
            np.abs(y_pm10_aligned[valid_10] - fc.loc[valid_10, "pm10_q50"]).to_numpy()
        )
        pm10_base_errs.append(
            np.abs(y_pm10_aligned[valid_10] - base_pm10.loc[valid_10]).to_numpy()
        )

        window_results.append(
            {
                "window_start_utc": fc.index[0].isoformat(),
                "window_end_utc": fc.index[-1].isoformat(),
                "cutoff_utc": cutoff_ts.isoformat(),
                "context_hours": int(len(context_df)),
                "pm25_eval_hours": int(valid_25.sum()),
                "pm10_eval_hours": int(valid_10.sum()),
                "chronos_pm25_mae": round(c_pm25_mae, 2),
                "baseline_pm25_mae": round(b_pm25_mae, 2),
                "chronos_pm10_mae": round(c_pm10_mae, 2),
                "baseline_pm10_mae": round(b_pm10_mae, 2),
            }
        )

    if not window_results:
        raise InsufficientDataError(
            "Not enough contiguous ground-truth readings in past 48h windows to run "
            "backtesting for this station. Please select another station."
        )

    window_results.reverse()  # chronological order

    overall_c_pm25 = float(np.mean(np.concatenate(pm25_chronos_errs)))
    overall_b_pm25 = float(np.mean(np.concatenate(pm25_base_errs)))
    overall_c_pm10 = float(np.mean(np.concatenate(pm10_chronos_errs)))
    overall_b_pm10 = float(np.mean(np.concatenate(pm10_base_errs)))

    pm25_imp = (
        ((overall_b_pm25 - overall_c_pm25) / overall_b_pm25 * 100.0)
        if overall_b_pm25 > 1e-6
        else 0.0
    )
    pm10_imp = (
        ((overall_b_pm10 - overall_c_pm10) / overall_b_pm10 * 100.0)
        if overall_b_pm10 > 1e-6
        else 0.0
    )

    return {
        "num_windows": len(window_results),
        "horizon_hours": horizon,
        "summary": {
            "chronos_pm25_mae": round(overall_c_pm25, 2),
            "baseline_pm25_mae": round(overall_b_pm25, 2),
            "pm25_improvement_pct": round(pm25_imp, 1),
            "chronos_pm10_mae": round(overall_c_pm10, 2),
            "baseline_pm10_mae": round(overall_b_pm10, 2),
            "pm10_improvement_pct": round(pm10_imp, 1),
        },
        "windows": pd.DataFrame(window_results),
    }


if __name__ == "__main__":
    # Smoke test on deterministic diurnal synthetic wave (for module verification only)
    idx = pd.date_range("2026-11-15T00:00:00Z", periods=24 * 20, freq="1h", tz="UTC")
    hrs = np.arange(len(idx), dtype=float)
    df_test = pd.DataFrame(
        {
            "pm25": 50.0 + 18.0 * np.sin(2 * np.pi * hrs / 24.0),
            "pm10": 100.0 + 30.0 * np.sin(2 * np.pi * hrs / 24.0),
        },
        index=idx,
    )
    report = run_backtest(df_test, num_windows=4)
    print("Backtest summary:", report["summary"])
    print(report["windows"][["window_start_utc", "chronos_pm25_mae", "baseline_pm25_mae", "chronos_pm10_mae", "baseline_pm10_mae"]])
