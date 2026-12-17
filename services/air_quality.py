"""Framework-free Air Quality service layer for VayuNetra HTML/CSS web UI."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from aqi import (
    AQI_LABEL,
    MIN_HOURS_FOR_24H_AVG,
    compute_pm_aqi,
    eligible_24h_average,
    get_aqi_category_info,
)
from evaluate import run_backtest
import fetch
from fetch import IST_TZ, OpenAQError, UTC_TZ, format_ist
from predict import (
    InsufficientDataError,
    add_predicted_aqi,
    forecast_pm,
    get_device,
    load_pipeline,
)
from spatial import (
    BENGALURU_NEIGHBOURHOODS,
    analyze_clean_air_route,
    collect_city_station_snapshots,
    compare_neighbourhoods,
    compute_actionable_advisories,
    compute_downwind_cone,
    estimate_hyperlocal_idw,
    rank_monitoring_blind_spots,
)
import weather
from weather import WeatherError, assess_dispersion_risk, compass_direction

_CACHE_LOCK = threading.Lock()
_TTL_CACHE: Dict[str, Tuple[float, Any]] = {}
_PIPELINE_SINGLETON = None
CACHE_TTL_SECONDS = 1800.0


def clear_caches() -> None:
    """Clear in-memory TTL caches (used by tests and explicit refreshes)."""
    with _CACHE_LOCK:
        _TTL_CACHE.clear()


def _cache_get(key: str) -> Optional[Any]:
    with _CACHE_LOCK:
        entry = _TTL_CACHE.get(key)
        if entry is None:
            return None
        ts, val = entry
        if time.time() - ts > CACHE_TTL_SECONDS:
            _TTL_CACHE.pop(key, None)
            return None
        return val


def _cache_set(key: str, val: Any) -> Any:
    with _CACHE_LOCK:
        _TTL_CACHE[key] = (time.time(), val)
    return val


def get_cached_pipeline():
    """Load and reuse the local Chronos-Bolt pipeline singleton."""
    global _PIPELINE_SINGLETON
    if _PIPELINE_SINGLETON is None:
        _PIPELINE_SINGLETON = load_pipeline()
    return _PIPELINE_SINGLETON


def _fig_to_dict(fig: go.Figure) -> Dict[str, Any]:
    """Serialize a Plotly figure into pure JSON-compatible dict for Plotly.js."""
    return json.loads(fig.to_json())


def _df_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert DataFrame to JSON-safe list of dicts (NaN -> None)."""
    if df is None or df.empty:
        return []
    clean = df.copy()
    records: List[Dict[str, Any]] = []
    for _, row in clean.iterrows():
        rec: Dict[str, Any] = {}
        for col, val in row.items():
            if pd.isna(val):
                rec[str(col)] = None
            elif isinstance(val, (np.floating, float)):
                rec[str(col)] = round(float(val), 3)
            elif isinstance(val, (np.integer, int)):
                rec[str(col)] = int(val)
            elif isinstance(val, pd.Timestamp):
                rec[str(col)] = val.isoformat()
            else:
                rec[str(col)] = val
        records.append(rec)
    return records


def _add_missing_gap_shading(fig: go.Figure, series: pd.Series) -> bool:
    """Shade contiguous NaN periods on the observed 7-day timeline."""
    is_na = series.isna()
    if not bool(is_na.any()):
        return False

    run_id = (is_na != is_na.shift()).cumsum()
    half_hour = pd.Timedelta(minutes=30)
    shaded = False
    for _, idx_group in series.groupby(run_id).groups.items():
        if not bool(is_na.loc[idx_group[0]]):
            continue
        x0 = (idx_group[0] - half_hour).isoformat()
        x1 = (idx_group[-1] + half_hour).isoformat()
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="rgba(148, 163, 184, 0.24)",
            line_width=0,
            layer="below",
        )
        shaded = True
    return shaded


def _plot_pollutant_forecast(
    history_7d: pd.DataFrame,
    forecast_df: pd.DataFrame,
    col_hist: str,
    q10_col: str,
    q50_col: str,
    q90_col: str,
    title: str,
    line_color: str,
    band_rgba: str,
    now_utc: pd.Timestamp,
) -> go.Figure:
    hist_ist = history_7d.copy()
    hist_ist.index = hist_ist.index.tz_convert(IST_TZ).tz_localize(None)

    fc_ist = forecast_df.copy()
    fc_ist.index = fc_ist.index.tz_convert(IST_TZ).tz_localize(None)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_ist.index,
            y=hist_ist[col_hist],
            mode="lines+markers",
            marker=dict(size=3, color="#0F172A"),
            line=dict(color="#0F172A", width=2),
            name="Observed",
            connectgaps=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_ist.index,
            y=fc_ist[q90_col],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_ist.index,
            y=fc_ist[q10_col],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=band_rgba,
            name="10%–90% Band",
        )
    )

    last_valid = hist_ist[col_hist].dropna()
    if not last_valid.empty:
        x_med = [last_valid.index[-1]] + list(fc_ist.index)
        y_med = [float(last_valid.iloc[-1])] + list(fc_ist[q50_col])
    else:
        x_med = fc_ist.index
        y_med = fc_ist[q50_col]

    fig.add_trace(
        go.Scatter(
            x=x_med,
            y=y_med,
            mode="lines",
            name="Forecast Median",
            line=dict(color=line_color, width=2.8),
        )
    )

    has_gaps = _add_missing_gap_shading(fig, hist_ist[col_hist])
    if has_gaps and not hist_ist.empty:
        fig.add_trace(
            go.Scatter(
                x=[hist_ist.index[0]],
                y=[None],
                mode="markers",
                marker=dict(size=10, symbol="square", color="rgba(148, 163, 184, 0.45)"),
                name="Missing Gap",
            )
        )

    if not hist_ist.empty:
        boundary_ts = hist_ist.index[-1]
        boundary_x = boundary_ts.isoformat()
        fig.add_vline(
            x=boundary_x,
            line_width=2,
            line_dash="dash",
            line_color="#3B82F6",
        )
        fig.add_annotation(
            x=boundary_x,
            y=0.98,
            yref="paper",
            yanchor="top",
            text="Forecast Start",
            showarrow=False,
            xanchor="left",
            xshift=6,
            font=dict(size=11, color="#2563EB"),
            bgcolor="rgba(239, 246, 255, 0.92)",
        )

        now_ist = now_utc.tz_convert(IST_TZ).tz_localize(None)
        if not fc_ist.empty and boundary_ts < now_ist <= fc_ist.index[-1]:
            now_x = now_ist.isoformat()
            fig.add_vline(
                x=now_x,
                line_width=1.5,
                line_dash="dot",
                line_color="#DC2626",
            )
            fig.add_annotation(
                x=now_x,
                y=0.84,
                yref="paper",
                yanchor="top",
                text="Now",
                showarrow=False,
                xanchor="left",
                xshift=5,
                font=dict(size=11, color="#DC2626"),
                bgcolor="rgba(254, 242, 242, 0.92)",
            )

    x_end_fc = fc_ist.index[-1] if not fc_ist.empty else (hist_ist.index[-1] if not hist_ist.empty else None)
    x_start_7d = hist_ist.index[0] if not hist_ist.empty else (fc_ist.index[0] if not fc_ist.empty else None)
    if not hist_ist.empty:
        x_start_48h = max(hist_ist.index[0], hist_ist.index[-1] - pd.Timedelta(hours=48))
    else:
        x_start_48h = x_start_7d

    xaxis_cfg: Dict[str, Any] = dict(
        type="date",
        title=dict(text="Time (IST)", font=dict(size=11, color="#6B7280")),
        tickfont=dict(size=10.5, color="#6B7280"),
        showgrid=False,
        linecolor="#E5E7EB",
        zeroline=False,
    )
    hist_ranges: Dict[str, List[str]] = {}
    if x_start_48h is not None and x_start_7d is not None and x_end_fc is not None:
        range_48h = [x_start_48h.isoformat(), x_end_fc.isoformat()]
        range_7d = [x_start_7d.isoformat(), x_end_fc.isoformat()]
        xaxis_cfg["range"] = range_48h
        xaxis_cfg["autorange"] = False
        hist_ranges = {"48h": range_48h, "7d": range_7d}

    fig.update_layout(
        font=dict(color="#4B5563", family="Inter, sans-serif"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hovermode="x unified",
        height=350,
        margin=dict(l=46, r=16, t=44, b=38),
        meta={"hist_ranges": hist_ranges},
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0.0,
            tracegroupgap=8,
            font=dict(size=11, color="#4B5563"),
        ),
        xaxis=xaxis_cfg,
        yaxis=dict(
            title=dict(text="µg/m³", font=dict(size=11, color="#6B7280")),
            tickfont=dict(size=10.5, color="#6B7280"),
            gridcolor="#F1F5F9",
            griddash="dot",
            linecolor="#E5E7EB",
            zeroline=False,
            rangemode="tozero",
        ),
    )
    return fig


def _plot_bengaluru_map(
    snapshots: List[Dict[str, Any]],
    target_name: str,
    idw_result: Dict[str, Any],
    downwind_cone: Optional[Dict[str, Any]] = None,
) -> go.Figure:
    fig = go.Figure()
    if downwind_cone and downwind_cone.get("available"):
        fig.add_trace(
            go.Scattermap(
                lat=downwind_cone["cone_lats"],
                lon=downwind_cone["cone_lons"],
                mode="lines",
                fill="toself",
                fillcolor="rgba(249, 115, 22, 0.22)",
                line=dict(width=1.6, color="#ea580c"),
                name=f"Downwind Cone ({downwind_cone['hours_ahead']:.0f}h • {downwind_cone['wind_speed_kmh']} km/h → {downwind_cone['toward_compass']})",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scattermap(
                lat=downwind_cone["centerline_lats"],
                lon=downwind_cone["centerline_lons"],
                mode="lines",
                line=dict(width=2.5, color="#c2410c"),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    st_lats = [s["latitude"] for s in snapshots]
    st_lons = [s["longitude"] for s in snapshots]
    st_colors = [s["aqi_info"]["color"] for s in snapshots]
    st_hover = [
        (
            f"<b>{s['name']}</b><br>"
            f"AQI (est.): {s['aqi_info']['aqi'] if s['aqi_info']['aqi'] is not None else 'Insufficient data'} "
            f"({s['aqi_info']['category']})<br>"
            f"PM2.5: {s['curr_pm25']:.1f} µg/m³ | PM10: {s['curr_pm10']:.1f} µg/m³<br>"
            f"48h Peak AQI: {s['peak_48h_aqi'] if s['peak_48h_aqi'] is not None else 'N/A'}"
        )
        for s in snapshots
    ]
    st_labels = [
        f"{s['name'].split(',')[0].replace(' - KSPCB', '')} ({s['aqi_info']['aqi'] if s['aqi_info']['aqi'] is not None else 'N/A'})"
        for s in snapshots
    ]

    # Dashed connector from target neighbourhood to nearest active monitor
    nearest = next((s for s in snapshots if s["name"] == idw_result["nearest_station"]), None)
    if nearest is not None:
        fig.add_trace(
            go.Scattermap(
                lat=[idw_result["target_lat"], nearest["latitude"]],
                lon=[idw_result["target_lon"], nearest["longitude"]],
                mode="lines",
                line=dict(width=2, color="#2563EB"),
                name=f"Nearest ({idw_result['nearest_distance_km']} km)",
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scattermap(
            lat=st_lats,
            lon=st_lons,
            mode="markers",
            marker=dict(size=18, color="#FFFFFF"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=st_lats,
            lon=st_lons,
            mode="markers+text",
            marker=dict(size=13, color=st_colors),
            text=st_labels,
            textposition="top center",
            textfont=dict(size=10.5, color="#0F172A"),
            hovertext=st_hover,
            hoverinfo="text",
            name="Active Monitors",
        )
    )

    t_aqi = idw_result["aqi_info"]["aqi"]
    t_cat = idw_result["aqi_info"]["category"] if t_aqi is not None else "Insufficient data"
    t_pm25 = f"{idw_result['est_curr_pm25']:.1f}" if idw_result["est_curr_pm25"] is not None else "N/A"
    t_pm10 = f"{idw_result['est_curr_pm10']:.1f}" if idw_result["est_curr_pm10"] is not None else "N/A"

    # Outer white ring + inner blue pin (avoids unpkg Maki SVG CORS errors)
    fig.add_trace(
        go.Scattermap(
            lat=[idw_result["target_lat"]],
            lon=[idw_result["target_lon"]],
            mode="markers",
            marker=dict(size=22, color="#FFFFFF"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=[idw_result["target_lat"]],
            lon=[idw_result["target_lon"]],
            mode="markers+text",
            marker=dict(size=16, color="#2563EB"),
            text=[f"★ {target_name} ({t_aqi if t_aqi is not None else 'N/A'})"],
            textposition="bottom center",
            textfont=dict(size=11, color="#1D4ED8"),
            hovertext=[
                f"<b>{target_name} (Unmonitored IDW Estimate)</b><br>"
                f"Est. AQI: {t_aqi if t_aqi is not None else 'Insufficient data'} ({t_cat})<br>"
                f"Est. PM2.5: {t_pm25} µg/m³ | Est. PM10: {t_pm10} µg/m³<br>"
                f"Nearest sensor: {idw_result['nearest_station']} ({idw_result['nearest_distance_km']} km)"
            ],
            hoverinfo="text",
            name="Target Neighbourhood",
        )
    )

    fig.update_layout(
        map=dict(
            style="open-street-map",
            center=dict(lat=12.9716, lon=77.5946),
            zoom=10.3,
        ),
        paper_bgcolor="#FFFFFF",
        font=dict(color="#334155", family="Inter, sans-serif"),
        height=405,
        margin=dict(l=0, r=0, t=34, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            font=dict(size=11, color="#334155"),
        ),
    )
    return fig


def _plot_idw_forecast(idw_fc: pd.DataFrame, target_name: str) -> go.Figure:
    fc_ist = idw_fc.copy()
    fc_ist.index = fc_ist.index.tz_convert(IST_TZ).tz_localize(None)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fc_ist.index,
            y=fc_ist["pm25_q90"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_ist.index,
            y=fc_ist["pm25_q10"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(37, 99, 235, 0.16)",
            name="PM2.5 10–90% Band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_ist.index,
            y=fc_ist["pm25_q50"],
            mode="lines",
            line=dict(color="#2563EB", width=2.5),
            name="Est. PM2.5 (q50)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_ist.index,
            y=fc_ist["pm10_q50"],
            mode="lines",
            line=dict(color="#7C3AED", width=2.1, dash="dot"),
            name="Est. PM10 (q50)",
        )
    )
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#4B5563", family="Inter, sans-serif"),
        hovermode="x unified",
        height=245,
        margin=dict(l=44, r=12, t=36, b=34),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=10.5)),
        xaxis=dict(type="date", showgrid=False, linecolor="#E5E7EB", tickfont=dict(size=10, color="#6B7280")),
        yaxis=dict(
            title="µg/m³",
            rangemode="tozero",
            gridcolor="#F1F5F9",
            griddash="dot",
            tickfont=dict(size=10, color="#6B7280"),
        ),
    )
    return fig


def _plot_weather_vs_pm(
    forecast_with_aqi: pd.DataFrame, weather_df: pd.DataFrame
) -> go.Figure:
    fc_ist = forecast_with_aqi.copy()
    fc_ist.index = fc_ist.index.tz_convert(IST_TZ).tz_localize(None)

    w_aligned = weather_df.reindex(forecast_with_aqi.index).copy()
    w_aligned.index = w_aligned.index.tz_convert(IST_TZ).tz_localize(None)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=fc_ist.index,
            y=fc_ist["pm25_q50"],
            mode="lines",
            name="Predicted PM2.5 (µg/m³)",
            line=dict(color="#2563EB", width=2.5),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=w_aligned.index,
            y=w_aligned["wind_speed_10m"],
            mode="lines",
            name="Wind Speed (km/h)",
            line=dict(color="#059669", width=2.1, dash="dash"),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#4B5563", family="Inter, sans-serif"),
        hovermode="x unified",
        height=300,
        margin=dict(l=46, r=46, t=36, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=11)),
        xaxis=dict(type="date", showgrid=False, linecolor="#E5E7EB", tickfont=dict(size=10.5, color="#6B7280")),
    )
    fig.update_yaxes(
        title_text="PM2.5 (µg/m³)",
        rangemode="tozero",
        gridcolor="#E2E8F0",
        tickfont=dict(size=11, color="#475569"),
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Wind Speed (km/h)",
        rangemode="tozero",
        showgrid=False,
        tickfont=dict(size=11, color="#059669"),
        secondary_y=True,
    )
    return fig


def _plot_diurnal_profile(diurnal_df: pd.DataFrame, peak_hours: List[int]) -> go.Figure:
    colors = ["#DC2626" if int(h) in peak_hours else "#60A5FA" for h in diurnal_df.index]
    labels = [f"{int(h):02d}:00" for h in diurnal_df.index]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=diurnal_df["pm25"],
            marker_color=colors,
            name="Avg PM2.5",
        )
    )
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#4B5563", family="Inter, sans-serif"),
        height=245,
        margin=dict(l=44, r=14, t=18, b=36),
        xaxis=dict(title="Hour (IST)", showgrid=False, linecolor="#E5E7EB", tickfont=dict(size=10, color="#6B7280")),
        yaxis=dict(
            title="Avg PM2.5 (µg/m³)",
            rangemode="tozero",
            gridcolor="#F1F5F9",
            griddash="dot",
            tickfont=dict(size=10, color="#6B7280"),
        ),
    )
    return fig


def get_stations(force_refresh: bool = False) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cache_key = "stations_list"
    if not force_refresh:
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

    stations, meta = fetch.find_bengaluru_stations(hours_window=24, use_cache_on_error=True)
    enriched = []
    for s in stations:
        item = dict(s)
        item["last_reported_ist"] = format_ist(s.get("last_reported_utc"))
        short_name = str(s["name"]).split(",")[0].strip()
        item["label"] = (
            f"{short_name} ({s.get('provider') or 'OpenAQ'}) • {item['last_reported_ist']}"
        )
        enriched.append(item)
    return _cache_set(cache_key, (enriched, meta))


def _load_station_series(
    station: Dict[str, Any], force_refresh: bool = False
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    sid = int(station["id"])
    cache_key = f"station_df_{sid}"
    if not force_refresh:
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

    df, data_meta = fetch.fetch_station_hourly(
        station,
        days=30,
        force_refresh=force_refresh,
        use_cache_on_error=True,
    )
    return _cache_set(cache_key, (df, data_meta))


def get_station_forecast_payload(
    station_id: Optional[int] = None,
    force_refresh: bool = False,
    include_backtest: bool = True,
) -> Dict[str, Any]:
    stations, stations_meta = get_stations(force_refresh=force_refresh)
    if not stations:
        raise RuntimeError(
            "No Bengaluru stations reported both PM2.5 and PM10 in the last 24 hours."
        )

    selected_station = next(
        (s for s in stations if station_id is not None and int(s["id"]) == int(station_id)),
        stations[0],
    )
    df, data_meta = _load_station_series(selected_station, force_refresh=force_refresh)

    warnings_list: List[str] = []
    if stations_meta.get("source") == "cache":
        warnings_list.append(
            f"OpenAQ API error ({stations_meta.get('error')}). Showing cached station list from {format_ist(stations_meta.get('fetched_at_utc'))}."
        )
    if data_meta.get("source") == "cache_fallback":
        warnings_list.append(
            f"Live API request failed ({data_meta.get('error')}). Displaying cached real data fetched at {format_ist(data_meta.get('fetched_at_utc'))}."
        )
    if data_meta.get("insufficient_data"):
        warnings_list.append(
            f"{selected_station['name']} has limited valid data ({data_meta.get('valid_both_hours', 0)} hours with both PM2.5 & PM10). Consider selecting another station for more reliable forecasts."
        )

    valid_pm25 = df["pm25"].dropna()
    valid_pm10 = df["pm10"].dropna()
    last_pm25_ts = (
        pd.to_datetime(data_meta.get("last_pm25_utc"), utc=True)
        if data_meta.get("last_pm25_utc")
        else valid_pm25.index.max()
    )
    last_pm10_ts = (
        pd.to_datetime(data_meta.get("last_pm10_utc"), utc=True)
        if data_meta.get("last_pm10_utc")
        else valid_pm10.index.max()
    )
    last_reading_ts = max(
        [t for t in (last_pm25_ts, last_pm10_ts) if t is not None and not pd.isna(t)],
        default=None,
    )

    now_utc = pd.Timestamp.now(tz=UTC_TZ)
    age_hours = (
        (now_utc - last_reading_ts).total_seconds() / 3600.0
        if last_reading_ts is not None
        else None
    )
    if age_hours is not None and age_hours > 3.0:
        warnings_list.append(
            f"Last hourly reading from {selected_station['name']} was at {format_ist(last_reading_ts)} ({age_hours:.1f} hours ago — over 3 hours old)."
        )
    elif last_reading_ts is None:
        warnings_list.append("Timestamp of the last reading is unavailable.")

    curr_pm25 = float(valid_pm25.iloc[-1]) if not valid_pm25.empty else None
    curr_pm10 = float(valid_pm10.iloc[-1]) if not valid_pm10.empty else None
    if last_reading_ts is not None:
        recent_24h = df.loc[last_reading_ts - pd.Timedelta(hours=23) : last_reading_ts]
    else:
        recent_24h = df.iloc[-24:]

    pm25_24h_valid = int(recent_24h["pm25"].notna().sum())
    pm10_24h_valid = int(recent_24h["pm10"].notna().sum())
    avg24_pm25 = eligible_24h_average(recent_24h["pm25"], MIN_HOURS_FOR_24H_AVG)
    avg24_pm10 = eligible_24h_average(recent_24h["pm10"], MIN_HOURS_FOR_24H_AVG)
    current_aqi = compute_pm_aqi(avg24_pm25, avg24_pm10)

    pipeline = get_cached_pipeline()
    forecast_df = forecast_pm(df, horizon=48, pipeline=pipeline)
    forecast_with_aqi = add_predicted_aqi(df, forecast_df)

    history_7d = df.iloc[-(7 * 24) :]
    total_7d_slots = max(len(history_7d), 1)
    pm25_7d_pct = 100.0 * float(history_7d["pm25"].notna().sum()) / total_7d_slots
    pm10_7d_pct = 100.0 * float(history_7d["pm10"].notna().sum()) / total_7d_slots

    elapsed_fc_steps = int((forecast_with_aqi.index <= now_utc).sum())
    elapsed_fc_hours = max(
        0.0, min(48.0, (now_utc - df.index.max()).total_seconds() / 3600.0)
    )
    remaining_fc_hours = max(0.0, 48.0 - elapsed_fc_hours)
    last_ist_str = format_ist(last_reading_ts)

    elapsed_pill = (
        f"{elapsed_fc_steps}/48 forecast hrs elapsed ({elapsed_fc_hours:.1f}h passed, {remaining_fc_hours:.1f}h ahead)"
        if elapsed_fc_hours > 0
        else "0/48 forecast hrs elapsed"
    )

    fig_pm25 = _plot_pollutant_forecast(
        history_7d=history_7d,
        forecast_df=forecast_with_aqi,
        col_hist="pm25",
        q10_col="pm25_q10",
        q50_col="pm25_q50",
        q90_col="pm25_q90",
        title=f"PM2.5 Trajectory (µg/m³) — 7d completeness: {pm25_7d_pct:.1f}%",
        line_color="#16A34A",
        band_rgba="rgba(22, 163, 74, 0.14)",
        now_utc=now_utc,
    )
    fig_pm10 = _plot_pollutant_forecast(
        history_7d=history_7d,
        forecast_df=forecast_with_aqi,
        col_hist="pm10",
        q10_col="pm10_q10",
        q50_col="pm10_q50",
        q90_col="pm10_q90",
        title=f"PM10 Trajectory (µg/m³) — 7d completeness: {pm10_7d_pct:.1f}%",
        line_color="#2563EB",
        band_rgba="rgba(37, 99, 235, 0.13)",
        now_utc=now_utc,
    )

    # 7-day daily valid coverage bars for Skymetrics vertical pill widget
    h7_ist = history_7d.copy()
    h7_ist.index = h7_ist.index.tz_convert(IST_TZ)
    daily_completeness_7d: List[Dict[str, Any]] = []
    for day_dt, grp in h7_ist.groupby(h7_ist.index.normalize()):
        tot_slots = max(len(grp), 1)
        both_ok = int((grp["pm25"].notna() & grp["pm10"].notna()).sum())
        daily_completeness_7d.append(
            {
                "day": day_dt.strftime("%a"),
                "date": day_dt.strftime("%d %b"),
                "pct": round(100.0 * both_ok / tot_slots, 1),
            }
        )
    daily_completeness_7d = daily_completeness_7d[-7:]

    # Early warning computation
    valid_pred_aqi = forecast_with_aqi["predicted_aqi"].dropna()
    early_warning_alert: Optional[str] = None
    if valid_pred_aqi.empty:
        alert_card = {
            "bg": "#F1F5F9",
            "fg": "#334155",
            "title": "Predicted AQI: Insufficient data",
            "pill": "Need ≥16/24h",
            "body": "Too many recent missing hours to compute a valid 24-hour rolling AQI (CPCB requires at least 16 of 24 valid hours).",
        }
    else:
        poor_mask = forecast_with_aqi["predicted_aqi"].fillna(0) >= 201
        peak_idx = valid_pred_aqi.idxmax()
        peak_aqi = int(valid_pred_aqi.loc[peak_idx])
        peak_info = get_aqi_category_info(peak_aqi)

        if bool(poor_mask.any()):
            first_poor_ts = forecast_with_aqi[poor_mask].index[0]
            alert_card = {
                "bg": peak_info["color"],
                "fg": peak_info["text_color"],
                "title": f"Early Warning: {peak_info['category']} AQI Ahead",
                "pill": f"Peak {peak_aqi}",
                "body": (
                    f"Predicted {AQI_LABEL} crosses Poor (≥201) around {format_ist(first_poor_ts)} "
                    f"and peaks at {peak_aqi} ({format_ist(peak_idx)}). Health Advice: {peak_info['health_advice']}"
                ),
            }
            early_warning_alert = (
                f"Early Warning ({AQI_LABEL}): Forecast reaches {peak_info['category']} "
                f"({peak_aqi}) at {format_ist(peak_idx)}. {peak_info['health_advice']}"
            )
        else:
            alert_card = {
                "bg": "#FEF9C3" if peak_aqi >= 101 else "#DCFCE7",
                "fg": "#111827",
                "title": f"48h Outlook: {peak_info['category']}",
                "pill": f"Peak {peak_aqi}",
                "body": (
                    f"Predicted {AQI_LABEL} stays below Poor over the 48h window "
                    f"({elapsed_fc_steps}/48 hrs already passed; peak {peak_aqi} at {format_ist(peak_idx)}). "
                    f"Advisory: {peak_info['health_advice']}"
                ),
            }

    # Backtest (cached by station + fetched timestamp; optional for fast initial paint)
    bt_key = f"backtest_{selected_station['id']}_{data_meta.get('fetched_at_utc', '')}"
    bt_cached = None if force_refresh else _cache_get(bt_key)
    if bt_cached is not None:
        backtest_payload: Dict[str, Any] = bt_cached
    elif not include_backtest:
        backtest_payload = {"ok": False, "pending": True}
    else:
        backtest_payload = _compute_and_cache_backtest(selected_station, df, data_meta, pipeline, bt_key)

    gaps_25 = data_meta.get("gaps", {}).get("pm25", {})
    gaps_10 = data_meta.get("gaps", {}).get("pm10", {})

    return {
        "device": get_device().upper(),
        "stations": stations,
        "selected_station": selected_station,
        "warnings": warnings_list,
        "early_warning_alert": early_warning_alert,
        "freshness": {
            "is_stale": bool(age_hours is not None and age_hours > 3.0),
            "age_hours": None if age_hours is None else round(age_hours, 1),
            "last_ist": last_ist_str,
            "elapsed_steps": elapsed_fc_steps,
            "elapsed_pill": elapsed_pill,
            "pm25_7d_pct": round(pm25_7d_pct, 1),
            "pm10_7d_pct": round(pm10_7d_pct, 1),
            "daily_completeness_7d": daily_completeness_7d,
        },
        "current_aqi_card": {
            "title": f"AQI as of {last_ist_str}",
            "aqi_label": AQI_LABEL,
            "aqi": current_aqi["aqi"],
            "display_val": str(current_aqi["aqi"]) if current_aqi["aqi"] is not None else "Insufficient data",
            "category": (
                current_aqi["category"]
                if current_aqi["aqi"] is not None
                else f"Need ≥16/24h ({pm25_24h_valid}/24 PM2.5, {pm10_24h_valid}/24 PM10)"
            ),
            "bg": current_aqi["color"] if current_aqi["aqi"] is not None else "#F1F5F9",
            "fg": current_aqi["text_color"] if current_aqi["aqi"] is not None else "#0F172A",
            "dominant_pollutant": current_aqi["dominant_pollutant"] or "Insufficient data",
            "pm25_sub_index": current_aqi["pm25_sub_index"] if current_aqi["pm25_sub_index"] is not None else "N/A",
            "pm10_sub_index": current_aqi["pm10_sub_index"] if current_aqi["pm10_sub_index"] is not None else "N/A",
            "curr_pm25_str": f"{curr_pm25:.1f} µg/m³" if curr_pm25 is not None else "N/A",
            "curr_pm10_str": f"{curr_pm10:.1f} µg/m³" if curr_pm10 is not None else "N/A",
            "avg24_pm25_str": (
                f"24h avg: {avg24_pm25:.1f} µg/m³ ({pm25_24h_valid}/24h)"
                if avg24_pm25 is not None
                else f"24h avg: Insufficient data ({pm25_24h_valid}/24h)"
            ),
            "avg24_pm10_str": (
                f"24h avg: {avg24_pm10:.1f} µg/m³ ({pm10_24h_valid}/24h)"
                if avg24_pm10 is not None
                else f"24h avg: Insufficient data ({pm10_24h_valid}/24h)"
            ),
        },
        "alert_card": alert_card,
        "completeness": {
            "pm25_7d_pct": round(pm25_7d_pct, 1),
            "pm10_7d_pct": round(pm10_7d_pct, 1),
            "total_hours": int(data_meta.get("total_hours", 0)),
            "valid_pm25_hours": int(data_meta.get("valid_pm25_hours", 0)),
            "valid_pm10_hours": int(data_meta.get("valid_pm10_hours", 0)),
            "pm25_interp_3h": int(gaps_25.get("interpolated_hours", 0)),
            "pm25_gaps_gt3h": int(gaps_25.get("remaining_gap_hours", 0)),
            "pm10_interp_3h": int(gaps_10.get("interpolated_hours", 0)),
            "pm10_gaps_gt3h": int(gaps_10.get("remaining_gap_hours", 0)),
        },
        "backtest": backtest_payload,
        "fig_pm25": _fig_to_dict(fig_pm25),
        "fig_pm10": _fig_to_dict(fig_pm10),
    }


def _compute_and_cache_backtest(
    selected_station: Dict[str, Any],
    df: pd.DataFrame,
    data_meta: Dict[str, Any],
    pipeline: Any,
    bt_key: str,
) -> Dict[str, Any]:
    try:
        bt = run_backtest(df, num_windows=5, pipeline=pipeline)
        win_df = bt["windows"].copy()
        win_df["Window Start (IST)"] = win_df["window_start_utc"].apply(format_ist)
        win_df["Window End (IST)"] = win_df["window_end_utc"].apply(format_ist)
        cols = [
            "Window Start (IST)",
            "Window End (IST)",
            "chronos_pm25_mae",
            "baseline_pm25_mae",
            "chronos_pm10_mae",
            "baseline_pm10_mae",
        ]
        payload = {
            "ok": True,
            "num_windows": int(bt["num_windows"]),
            "summary": {k: round(float(v), 2) for k, v in bt["summary"].items()},
            "windows": _df_to_records(win_df[cols]),
        }
        _cache_set(bt_key, payload)
        return payload
    except InsufficientDataError as exc:
        return {"ok": False, "error": str(exc)}


def get_station_backtest_payload(
    station_id: Optional[int] = None,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    stations, _ = get_stations(force_refresh=False)
    if not stations:
        return {"ok": False, "error": "No Bengaluru stations available."}
    selected_station = next(
        (s for s in stations if station_id is not None and int(s["id"]) == int(station_id)),
        stations[0],
    )
    df, data_meta = _load_station_series(selected_station, force_refresh=False)
    bt_key = f"backtest_{selected_station['id']}_{data_meta.get('fetched_at_utc', '')}"
    cached = None if force_refresh else _cache_get(bt_key)
    if cached is not None:
        return cached
    pipeline = get_cached_pipeline()
    return _compute_and_cache_backtest(selected_station, df, data_meta, pipeline, bt_key)


def prewarm_defaults() -> None:
    """Warm local Chronos-Bolt model and first station caches on server boot."""
    try:
        get_cached_pipeline()
        stations, _ = get_stations(force_refresh=False)
        if stations:
            _load_station_series(stations[0], force_refresh=False)
    except Exception:
        pass


def get_city_snapshots(force_refresh: bool = False) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """Return cached or freshly collected Bengaluru station snapshots + hotspots table."""
    stations, _ = get_stations(force_refresh=force_refresh)
    snap_key = "city_snapshots"
    cached = None if force_refresh else _cache_get(snap_key)
    if cached is not None:
        return cached
    pipe = get_cached_pipeline()
    snapshots, hotspots_df = collect_city_station_snapshots(
        stations, force_refresh=force_refresh, pipeline=pipe
    )
    _cache_set(snap_key, (snapshots, hotspots_df))
    return snapshots, hotspots_df


def get_hyperlocal_payload(
    area: Optional[str] = None,
    custom_lat: Optional[float] = None,
    custom_lon: Optional[float] = None,
    cone_hours: float = 4.0,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    snapshots, hotspots_df = get_city_snapshots(force_refresh=force_refresh)

    neighbourhoods = list(BENGALURU_NEIGHBOURHOODS.keys())
    if area == "Custom Coordinates" and custom_lat is not None and custom_lon is not None:
        target_lat = float(custom_lat)
        target_lon = float(custom_lon)
        target_label = f"({target_lat:.4f}, {target_lon:.4f})"
    else:
        chosen = area if area in BENGALURU_NEIGHBOURHOODS else neighbourhoods[0]
        target_lat, target_lon = BENGALURU_NEIGHBOURHOODS[chosen]
        target_label = chosen

    if not snapshots:
        return {
            "ok": False,
            "error": "No active stations with GPS coordinates available for spatial interpolation.",
            "neighbourhoods": neighbourhoods,
        }

    idw = estimate_hyperlocal_idw(target_lat, target_lon, snapshots)
    idw_aqi = idw["aqi_info"]
    t_aqi = idw_aqi["aqi"]

    # Build real downwind dispersion cone from the worst current active station (or target)
    downwind_cone: Dict[str, Any] = {"available": False}
    try:
        worst_snap = max(
            snapshots,
            key=lambda s: float(s["aqi_info"]["aqi"]) if s["aqi_info"].get("aqi") is not None else -1.0,
        )
        w_df, _ = weather.fetch_weather_hourly(
            lat=float(worst_snap["latitude"]),
            lon=float(worst_snap["longitude"]),
            force_refresh=False,
        )
        now_hr = pd.Timestamp.now(tz=UTC_TZ).floor("h")
        w_slice = w_df.loc[:now_hr]
        cur_w = w_slice.iloc[-1] if not w_slice.empty else w_df.iloc[-1]
        downwind_cone = compute_downwind_cone(
            origin_lat=float(worst_snap["latitude"]),
            origin_lon=float(worst_snap["longitude"]),
            origin_name=worst_snap["name"].split(",")[0],
            wind_speed_kmh=float(cur_w["wind_speed_10m"]),
            wind_from_deg=float(cur_w["wind_direction_10m"]),
            hours_ahead=float(cone_hours),
        )
    except Exception:
        downwind_cone = {"available": False}

    fig_map = _plot_bengaluru_map(snapshots, target_label, idw, downwind_cone=downwind_cone)
    fig_idw = None
    if not idw["forecast_df"]["pm25_q50"].dropna().empty:
        fig_idw = _fig_to_dict(_plot_idw_forecast(idw["forecast_df"], target_label))

    blind_df = rank_monitoring_blind_spots(snapshots)

    return {
        "ok": True,
        "neighbourhoods": neighbourhoods,
        "target_label": target_label,
        "target_lat": round(target_lat, 4),
        "target_lon": round(target_lon, 4),
        "confidence": idw["confidence"],
        "nearest_station": idw["nearest_station"],
        "nearest_distance_km": idw["nearest_distance_km"],
        "downwind_cone": downwind_cone,
        "idw_card": {
            "aqi_label": AQI_LABEL,
            "aqi": t_aqi,
            "aqi_str": str(t_aqi) if t_aqi is not None else "Insufficient data",
            "category": idw_aqi["category"] if t_aqi is not None else "Need ≥16/24h",
            "bg": idw_aqi["color"] if t_aqi is not None else "#F1F5F9",
            "fg": idw_aqi["text_color"] if t_aqi is not None else "#0F172A",
            "est_pm25": f"{idw['est_curr_pm25']:.1f} µg/m³" if idw["est_curr_pm25"] is not None else "N/A",
            "est_pm10": f"{idw['est_curr_pm10']:.1f} µg/m³" if idw["est_curr_pm10"] is not None else "N/A",
        },
        "fig_map": _fig_to_dict(fig_map),
        "fig_idw": fig_idw,
        "weights_table": _df_to_records(idw["weights_df"]),
        "hotspots_table": _df_to_records(hotspots_df),
        "blind_spots_table": _df_to_records(blind_df),
    }


def get_weather_payload(
    station_id: Optional[int] = None,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    stations, _ = get_stations(force_refresh=force_refresh)
    selected_station = next(
        (s for s in stations if station_id is not None and int(s["id"]) == int(station_id)),
        stations[0],
    )
    df, _ = _load_station_series(selected_station, force_refresh=force_refresh)
    pipeline = get_cached_pipeline()
    forecast_df = forecast_pm(df, horizon=48, pipeline=pipeline)
    forecast_with_aqi = add_predicted_aqi(df, forecast_df)

    st_lat = float(selected_station.get("latitude") or 12.9716)
    st_lon = float(selected_station.get("longitude") or 77.5946)
    now_utc = pd.Timestamp.now(tz=UTC_TZ)

    weather_df = pd.DataFrame()
    weather_meta: Dict[str, Any] = {}
    weather_error: Optional[str] = None
    w_key = f"weather_{st_lat:.4f}_{st_lon:.4f}"
    cached_w = None if force_refresh else _cache_get(w_key)
    if cached_w is not None:
        weather_df, weather_meta = cached_w
    else:
        try:
            weather_df, weather_meta = weather.fetch_weather_hourly(
                lat=st_lat, lon=st_lon, force_refresh=force_refresh, use_cache_on_error=True
            )
            _cache_set(w_key, (weather_df, weather_meta))
        except WeatherError as exc:
            weather_error = str(exc)

    weather_block: Optional[Dict[str, Any]] = None
    fig_weather: Optional[Dict[str, Any]] = None
    if not weather_df.empty:
        now_hr = now_utc.floor("h")
        cur_w_slice = weather_df.loc[:now_hr]
        cur_w = cur_w_slice.iloc[-1] if not cur_w_slice.empty else weather_df.iloc[0]
        disp = assess_dispersion_risk(
            cur_w["wind_speed_10m"],
            cur_w["relative_humidity_2m"],
            cur_w["precipitation"],
        )
        weather_block = {
            "dispersion": disp,
            "wind_speed_kmh": round(float(cur_w["wind_speed_10m"]), 1),
            "wind_dir": compass_direction(cur_w["wind_direction_10m"]),
            "temperature_c": round(float(cur_w["temperature_2m"]), 1),
            "humidity_pct": round(float(cur_w["relative_humidity_2m"])),
            "precip_mm": round(float(cur_w["precipitation"]), 1),
            "station_short": selected_station["name"].split(",")[0],
            "cache_warning": (
                f"Open-Meteo request failed ({weather_meta.get('error')}). Using cached weather from {format_ist(weather_meta.get('fetched_at_utc'))}."
                if weather_meta.get("source") == "cache_fallback"
                else None
            ),
        }
        fig_weather = _fig_to_dict(_plot_weather_vs_pm(forecast_with_aqi, weather_df))

    advisories = compute_actionable_advisories(df, forecast_with_aqi, now_utc=now_utc)
    peak_hrs = advisories["peak_hours_ist"]
    fig_diurnal = None
    if not advisories["diurnal_profile"].empty:
        fig_diurnal = _fig_to_dict(_plot_diurnal_profile(advisories["diurnal_profile"], peak_hrs))

    return {
        "station_name": selected_station["name"],
        "station_short": selected_station["name"].split(",")[0],
        "weather_error": weather_error,
        "weather": weather_block,
        "fig_weather": fig_weather,
        "best_outdoor_window": advisories["best_outdoor_window"],
        "worst_exposure_window": advisories["worst_exposure_window"],
        "peak_hours_str": ", ".join(f"{h:02d}:00 IST" for h in peak_hrs) if peak_hrs else "N/A",
        "fig_diurnal": fig_diurnal,
    }


def _plot_corridor_exposure(route_res: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    rows = route_res.get("hourly_corridor") or []
    if not rows:
        return None
    df_r = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_r["time_ist"],
            y=df_r["pm25"],
            mode="lines",
            name="Route Avg PM2.5 (µg/m³)",
            line=dict(color="#16A34A", width=2.4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_r["time_ist"],
            y=df_r["pm10"],
            mode="lines",
            name="Route Avg PM10 (µg/m³)",
            line=dict(color="#2563EB", width=2.0, dash="dot"),
        )
    )
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=240,
        hovermode="x unified",
        margin=dict(l=44, r=14, t=34, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=10.5)),
        xaxis=dict(title="Time (IST)", tickfont=dict(size=10), showgrid=False, linecolor="#E5E7EB"),
        yaxis=dict(title="µg/m³", tickfont=dict(size=10), gridcolor="#F1F5F9", rangemode="tozero"),
    )
    return _fig_to_dict(fig)


def get_route_compare_payload(
    areas: Optional[List[str]] = None,
    origin: str = "Indiranagar",
    destination: str = "Whitefield",
    force_refresh: bool = False,
) -> Dict[str, Any]:
    stations, _ = get_stations(force_refresh=force_refresh)
    snap_key = "city_snapshots"
    cached = None if force_refresh else _cache_get(snap_key)
    if cached is not None:
        snapshots, _ = cached
    else:
        pipe = get_cached_pipeline()
        snapshots, hotspots_df = collect_city_station_snapshots(
            stations, force_refresh=force_refresh, pipeline=pipe
        )
        _cache_set(snap_key, (snapshots, hotspots_df))

    if not snapshots:
        return {"ok": False, "error": "No active stations available for route & comparison."}

    chosen_areas = areas or ["Indiranagar", "Whitefield", "Electronic City"]
    comp_rows = compare_neighbourhoods(chosen_areas, snapshots)
    route_res = analyze_clean_air_route(origin, destination, snapshots, n_waypoints=7)
    fig_route = _plot_corridor_exposure(route_res)
    return {
        "ok": True,
        "comparison": comp_rows,
        "route": {
            k: v
            for k, v in route_res.items()
            if k != "hourly_corridor"
        },
        "fig_route": fig_route,
    }
