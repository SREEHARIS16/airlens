"""Tab 1 UI: Bengaluru Air Quality Monitor, Chronos-Bolt Forecast, Hyperlocal IDW & Weather."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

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
    load_pipeline,
)
from spatial import (
    BENGALURU_NEIGHBOURHOODS,
    collect_city_station_snapshots,
    compute_actionable_advisories,
    estimate_hyperlocal_idw,
    rank_monitoring_blind_spots,
)
import weather
from weather import WeatherError, assess_dispersion_risk, compass_direction


@st.cache_resource(show_spinner="Loading local Chronos-Bolt model...")
def get_cached_pipeline():
    """Load and cache the local Chronos-Bolt model across Streamlit interactions."""
    return load_pipeline()


@st.cache_data(ttl=1800, show_spinner=False)
def get_stations_cached(_refresh_token: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    return fetch.find_bengaluru_stations(hours_window=24, use_cache_on_error=True)


@st.cache_data(ttl=1800, show_spinner=False)
def get_station_data_cached(
    station_id: int,
    station: Dict[str, Any],
    force_refresh: bool,
    _refresh_token: int,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    return fetch.fetch_station_hourly(
        station,
        days=30,
        force_refresh=force_refresh,
        use_cache_on_error=True,
    )


@st.cache_data(ttl=1800, show_spinner=False)
def get_backtest_cached(
    station_id: int,
    fetched_at_utc: str,
    _df: pd.DataFrame,
) -> Dict[str, Any]:
    pipe = get_cached_pipeline()
    return run_backtest(_df, num_windows=5, pipeline=pipe)


@st.cache_data(ttl=1800, show_spinner=False)
def get_city_snapshots_cached(
    _stations: List[Dict[str, Any]],
    force_refresh: bool,
    refresh_token: int,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    pipe = get_cached_pipeline()
    return collect_city_station_snapshots(
        _stations, force_refresh=force_refresh, pipeline=pipe
    )


@st.cache_data(ttl=1800, show_spinner=False)
def get_weather_cached(
    lat: float,
    lon: float,
    force_refresh: bool,
    refresh_token: int,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    return weather.fetch_weather_hourly(
        lat=lat, lon=lon, force_refresh=force_refresh, use_cache_on_error=True
    )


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
            fillcolor="rgba(148, 163, 184, 0.26)",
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
    """Create crisp light-themed Plotly chart of past 7 days + 48h forecast."""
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
            name="Observed (7d)",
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
            y=1.0,
            yref="paper",
            text="Forecast Start",
            showarrow=False,
            xanchor="left",
            xshift=6,
            font=dict(size=11, color="#2563EB"),
            bgcolor="rgba(239, 246, 255, 0.9)",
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
                y=0.88,
                yref="paper",
                text="Now",
                showarrow=False,
                xanchor="left",
                xshift=5,
                font=dict(size=11, color="#DC2626"),
                bgcolor="rgba(254, 242, 242, 0.9)",
            )

    fig.update_layout(
        title=dict(text=title, x=0.0, y=0.97, font=dict(size=15, color="#0F172A")),
        font=dict(color="#334155", family="Plus Jakarta Sans, sans-serif"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        hovermode="x unified",
        height=340,
        margin=dict(l=46, r=16, t=68, b=42),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0.0,
            font=dict(size=11, color="#334155"),
        ),
        xaxis=dict(
            type="date",
            title=dict(text="Time (IST)", font=dict(size=12, color="#475569")),
            tickfont=dict(size=11, color="#475569"),
            gridcolor="#E2E8F0",
            linecolor="#CBD5E1",
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text="µg/m³", font=dict(size=12, color="#475569")),
            tickfont=dict(size=11, color="#475569"),
            gridcolor="#E2E8F0",
            linecolor="#CBD5E1",
            zeroline=False,
            rangemode="tozero",
        ),
    )
    return fig


def _plot_bengaluru_map(
    snapshots: List[Dict[str, Any]],
    target_name: str,
    idw_result: Dict[str, Any],
) -> go.Figure:
    """Plot active Bengaluru monitors (colored by AQI) + unmonitored IDW target pin."""
    fig = go.Figure()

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
        f"{s['name'].split(',')[0]} ({s['aqi_info']['aqi'] if s['aqi_info']['aqi'] is not None else 'N/A'})"
        for s in snapshots
    ]

    fig.add_trace(
        go.Scattermap(
            lat=st_lats,
            lon=st_lons,
            mode="markers+text",
            marker=dict(size=16, color=st_colors),
            text=st_labels,
            textposition="top center",
            textfont=dict(size=11, color="#0F172A"),
            hovertext=st_hover,
            hoverinfo="text",
            name="Active Monitors",
        )
    )

    t_aqi = idw_result["aqi_info"]["aqi"]
    t_cat = idw_result["aqi_info"]["category"] if t_aqi is not None else "Insufficient data"
    t_pm25 = f"{idw_result['est_curr_pm25']:.1f}" if idw_result["est_curr_pm25"] is not None else "N/A"
    t_pm10 = f"{idw_result['est_curr_pm10']:.1f}" if idw_result["est_curr_pm10"] is not None else "N/A"

    fig.add_trace(
        go.Scattermap(
            lat=[idw_result["target_lat"]],
            lon=[idw_result["target_lon"]],
            mode="markers+text",
            marker=dict(size=20, color="#2563EB", symbol="star"),
            text=[f"★ {target_name} (IDW: {t_aqi if t_aqi is not None else 'N/A'})"],
            textposition="bottom center",
            textfont=dict(size=12, color="#1D4ED8"),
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
        title=dict(
            text="Bengaluru Live Hotspot & Blind-Spot Coverage Map",
            x=0.0,
            font=dict(size=15, color="#0F172A"),
        ),
        map=dict(
            style="open-street-map",
            center=dict(lat=12.9716, lon=77.5946),
            zoom=10.2,
        ),
        paper_bgcolor="#FFFFFF",
        font=dict(color="#334155", family="Plus Jakarta Sans, sans-serif"),
        height=440,
        margin=dict(l=8, r=8, t=44, b=8),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color="#334155"),
        ),
    )
    return fig


def _plot_idw_forecast(idw_fc: pd.DataFrame, target_name: str) -> go.Figure:
    """Plot 48-hour IDW forecasted PM2.5 & PM10 for an unmonitored neighbourhood."""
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
            line=dict(color="#2563EB", width=2.6),
            name="Est. PM2.5 (q50)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_ist.index,
            y=fc_ist["pm10_q50"],
            mode="lines",
            line=dict(color="#7C3AED", width=2.2, dash="dot"),
            name="Est. PM10 (q50)",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"48-Hour Hyperlocal Forecast — {target_name} (IDW)",
            x=0.0,
            font=dict(size=14, color="#0F172A"),
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#334155", family="Plus Jakarta Sans, sans-serif"),
        hovermode="x unified",
        height=270,
        margin=dict(l=44, r=14, t=54, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=10)),
        xaxis=dict(type="date", gridcolor="#E2E8F0", tickfont=dict(size=10, color="#475569")),
        yaxis=dict(
            title="µg/m³",
            rangemode="tozero",
            gridcolor="#E2E8F0",
            tickfont=dict(size=10, color="#475569"),
        ),
    )
    return fig


def _plot_weather_vs_pm(
    forecast_with_aqi: pd.DataFrame, weather_df: pd.DataFrame
) -> go.Figure:
    """Dual-axis chart showing predicted PM2.5 vs. Open-Meteo wind speed over 48h."""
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
            line=dict(color="#2563EB", width=2.6),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=w_aligned.index,
            y=w_aligned["wind_speed_10m"],
            mode="lines",
            name="Wind Speed (km/h)",
            line=dict(color="#059669", width=2.2, dash="dash"),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title=dict(
            text="48-Hour Predicted PM2.5 vs. Wind Speed (Dispersion Context)",
            x=0.0,
            font=dict(size=15, color="#0F172A"),
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#334155", family="Plus Jakarta Sans, sans-serif"),
        hovermode="x unified",
        height=310,
        margin=dict(l=46, r=46, t=58, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=11)),
        xaxis=dict(type="date", gridcolor="#E2E8F0", tickfont=dict(size=11, color="#475569")),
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
    """Bar chart of 30-day average PM2.5 by IST hour of day for city planners."""
    colors = [
        "#DC2626" if int(h) in peak_hours else "#60A5FA" for h in diurnal_df.index
    ]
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
        title=dict(
            text="30-Day Diurnal Spike Profile (IST Hour of Day — Top 3 Peak Hours Highlighted)",
            x=0.0,
            font=dict(size=14, color="#0F172A"),
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#334155", family="Plus Jakarta Sans, sans-serif"),
        height=280,
        margin=dict(l=44, r=16, t=48, b=38),
        xaxis=dict(title="Hour of Day (IST)", tickfont=dict(size=10, color="#475569")),
        yaxis=dict(
            title="Avg PM2.5 (µg/m³)",
            rangemode="tozero",
            gridcolor="#E2E8F0",
            tickfont=dict(size=10, color="#475569"),
        ),
    )
    return fig


def render_air_quality_tab() -> None:
    """Render the complete Air Quality tab (Station Forecast, Hyperlocal & Hotspots, Weather)."""
    if "refresh_token" not in st.session_state:
        st.session_state["refresh_token"] = 0
    if "force_refresh" not in st.session_state:
        st.session_state["force_refresh"] = False

    ctrl_col1, ctrl_col2 = st.columns([5, 1])
    with ctrl_col2:
        if st.button("🔄 Refresh", width="stretch"):
            st.session_state["refresh_token"] += 1
            st.session_state["force_refresh"] = True

    with st.spinner("Discovering active Bengaluru stations (last 24h)..."):
        try:
            stations, stations_meta = get_stations_cached(
                st.session_state["refresh_token"]
            )
        except Exception as exc:
            st.error(f"Could not fetch Bengaluru stations from OpenAQ v3: {exc}")
            st.info(
                "Add your `OPENAQ_API_KEY` inside `d:\\Project\\Air\\.env` and click Refresh."
            )
            return

    if stations_meta.get("source") == "cache":
        st.warning(
            f"OpenAQ API error (`{stations_meta.get('error')}`). "
            f"Showing cached station list from **{format_ist(stations_meta.get('fetched_at_utc'))}**."
        )

    if not stations:
        st.error(
            "No Bengaluru stations reported both PM2.5 and PM10 in the last 24 hours. "
            "Try refreshing later."
        )
        return

    station_labels = {
        s["id"]: (
            f"{s['name']} ({s.get('provider') or 'OpenAQ'}) — "
            f"active {format_ist(s.get('last_reported_utc'))}"
        )
        for s in stations
    }
    with ctrl_col1:
        selected_id = st.selectbox(
            "Bengaluru Monitoring Station",
            options=[s["id"] for s in stations],
            format_func=lambda sid: station_labels[sid],
            label_visibility="collapsed",
        )

    selected_station = next(s for s in stations if s["id"] == selected_id)
    force_refresh = st.session_state.pop("force_refresh", False)

    with st.spinner(f"Fetching last 30 days of hourly data for {selected_station['name']}..."):
        try:
            df, data_meta = get_station_data_cached(
                selected_id,
                selected_station,
                force_refresh,
                st.session_state["refresh_token"],
            )
        except OpenAQError as exc:
            st.error(f"Data fetch error for {selected_station['name']}: {exc}")
            st.info("Please select another Bengaluru station from the dropdown above.")
            return
        except Exception as exc:
            st.error(f"Unexpected error loading station data: {exc}")
            return

    if data_meta.get("source") == "cache_fallback":
        st.warning(
            f"Live API request failed (`{data_meta.get('error')}`). "
            f"Displaying cached real data fetched at **{format_ist(data_meta.get('fetched_at_utc'))}**."
        )

    if data_meta.get("insufficient_data"):
        st.warning(
            f"**{selected_station['name']}** has limited valid data "
            f"({data_meta.get('valid_both_hours', 0)} hours with both PM2.5 & PM10). "
            "Consider selecting another station for more reliable forecasts."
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
        st.warning(
            f"Last hourly reading from **{selected_station['name']}** was at "
            f"**{format_ist(last_reading_ts)}** ({age_hours:.1f} hours ago — over 3 hours old)."
        )
    elif last_reading_ts is None:
        st.warning("Timestamp of the last reading is unavailable.")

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

    try:
        pipeline = get_cached_pipeline()
        forecast_df = forecast_pm(df, horizon=48, pipeline=pipeline)
        forecast_with_aqi = add_predicted_aqi(df, forecast_df)
    except InsufficientDataError as exc:
        st.error(str(exc))
        return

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

    sub_station, sub_hyperlocal, sub_weather = st.tabs(
        [
            "📊 Station Forecast",
            "🗺️ Hyperlocal & Hotspots",
            "🌤️ Weather & Action Plan",
        ]
    )

    with sub_station:
        if age_hours is not None and age_hours > 3.0:
            fresh_cls = "stale"
            fresh_pill = f"Last hourly: {last_ist_str} ({age_hours:.1f}h old)"
        else:
            fresh_cls = "fresh"
            fresh_pill = f"Last hourly: {last_ist_str}"

        elapsed_pill = (
            f"{elapsed_fc_steps}/48 forecast hrs elapsed ({elapsed_fc_hours:.1f}h passed, {remaining_fc_hours:.1f}h ahead)"
            if elapsed_fc_hours > 0
            else "0/48 forecast hrs elapsed"
        )

        st.markdown(
            f"""
            <div class="section-strip">
                <div class="section-heading">7-Day History & 48-Hour Forecast — {selected_station['name']}</div>
                <div class="pill-row">
                    <span class="bento-chip {fresh_cls}">{fresh_pill}</span>
                    <span class="bento-chip">{elapsed_pill}</span>
                    <span class="bento-chip">7d completeness: PM2.5 {pm25_7d_pct:.1f}% • PM10 {pm10_7d_pct:.1f}%</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        chart_col1, chart_col2 = st.columns(2, gap="medium")
        with chart_col1:
            fig_pm25 = _plot_pollutant_forecast(
                history_7d=history_7d,
                forecast_df=forecast_with_aqi,
                col_hist="pm25",
                q10_col="pm25_q10",
                q50_col="pm25_q50",
                q90_col="pm25_q90",
                title=f"PM2.5 Trajectory (µg/m³) — 7d completeness: {pm25_7d_pct:.1f}%",
                line_color="#2563EB",
                band_rgba="rgba(37, 99, 235, 0.16)",
                now_utc=now_utc,
            )
            st.plotly_chart(fig_pm25, width="stretch")

        with chart_col2:
            fig_pm10 = _plot_pollutant_forecast(
                history_7d=history_7d,
                forecast_df=forecast_with_aqi,
                col_hist="pm10",
                q10_col="pm10_q10",
                q50_col="pm10_q50",
                q90_col="pm10_q90",
                title=f"PM10 Trajectory (µg/m³) — 7d completeness: {pm10_7d_pct:.1f}%",
                line_color="#7C3AED",
                band_rgba="rgba(124, 58, 237, 0.16)",
                now_utc=now_utc,
            )
            st.plotly_chart(fig_pm10, width="stretch")

        st.markdown('<div style="height: 8px;"></div>', unsafe_allow_html=True)
        col_left, col_mid, col_right = st.columns([1.05, 1.15, 1.1], gap="medium")

        with col_left:
            valid_pred_aqi = forecast_with_aqi["predicted_aqi"].dropna()
            gaps_25 = data_meta.get("gaps", {}).get("pm25", {})
            gaps_10 = data_meta.get("gaps", {}).get("pm10", {})

            if valid_pred_aqi.empty:
                banner_bg = "#F1F5F9"
                banner_fg = "#334155"
                alert_title = "Predicted AQI: Insufficient data"
                alert_pill = "Need ≥16/24h"
                alert_desc = (
                    "Too many recent missing hours to compute a valid 24-hour rolling AQI "
                    "(CPCB requires at least 16 of 24 valid hours)."
                )
            else:
                poor_mask = forecast_with_aqi["predicted_aqi"].fillna(0) >= 201
                peak_idx = valid_pred_aqi.idxmax()
                peak_aqi = int(valid_pred_aqi.loc[peak_idx])
                peak_info = get_aqi_category_info(peak_aqi)

                if bool(poor_mask.any()):
                    first_poor_ts = forecast_with_aqi[poor_mask].index[0]
                    banner_bg = peak_info["color"]
                    banner_fg = peak_info["text_color"]
                    alert_title = f"Early Warning: {peak_info['category']} AQI Ahead"
                    alert_pill = f"Peak {peak_aqi}"
                    alert_desc = (
                        f"Predicted {AQI_LABEL} crosses Poor (≥201) around "
                        f"<b>{format_ist(first_poor_ts)}</b> and peaks at <b>{peak_aqi}</b> "
                        f"({format_ist(peak_idx)}).<br><br>"
                        f"<b>Health Advice:</b> {peak_info['health_advice']}"
                    )
                    st.error(
                        f"Early Warning ({AQI_LABEL}): Forecast reaches {peak_info['category']} "
                        f"({peak_aqi}) at {format_ist(peak_idx)}. {peak_info['health_advice']}"
                    )
                else:
                    banner_bg = "#FEF9C3" if peak_aqi >= 101 else "#DCFCE7"
                    banner_fg = "#111827"
                    alert_title = f"48h Outlook: {peak_info['category']}"
                    alert_pill = f"Peak {peak_aqi}"
                    alert_desc = (
                        f"Predicted {AQI_LABEL} stays below Poor over the 48h window "
                        f"({elapsed_fc_steps}/48 hrs already passed; peak <b>{peak_aqi}</b> at {format_ist(peak_idx)}).<br><br>"
                        f"<b>Advisory:</b> {peak_info['health_advice']}"
                    )

            st.markdown(
                f"""
                <div class="bento-card">
                    <div class="bento-header">
                        <div class="bento-title">Early Warning & Health</div>
                        <span class="bento-pill">{elapsed_fc_steps}/48h elapsed</span>
                    </div>
                    <div class="event-highlight" style="background:{banner_bg}; color:{banner_fg};">
                        <div class="event-top">
                            <span class="event-title">{alert_title}</span>
                            <span class="event-pill">{alert_pill}</span>
                        </div>
                        <div class="event-body">{alert_desc}</div>
                    </div>
                    <div class="sub-info-card">
                        <b>Data Completeness & Gaps</b><br>
                        <b>Last 7 days:</b> PM2.5 <b>{pm25_7d_pct:.1f}%</b> • PM10 <b>{pm10_7d_pct:.1f}%</b> (missing periods shaded)<br>
                        <b>30d PM2.5:</b> {data_meta.get('valid_pm25_hours', 0)}/{data_meta.get('total_hours', 0)} hrs •
                        interp ≤3h: {gaps_25.get('interpolated_hours', 0)}h •
                        gaps &gt;3h: {gaps_25.get('remaining_gap_hours', 0)}h<br>
                        <b>30d PM10:</b> {data_meta.get('valid_pm10_hours', 0)}/{data_meta.get('total_hours', 0)} hrs •
                        interp ≤3h: {gaps_10.get('interpolated_hours', 0)}h •
                        gaps &gt;3h: {gaps_10.get('remaining_gap_hours', 0)}h
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_mid:
            if current_aqi["aqi"] is None:
                aqi_val = "Insufficient data"
                aqi_cat = f"Need ≥16/24h ({pm25_24h_valid}/24 PM2.5, {pm10_24h_valid}/24 PM10)"
                aqi_bg = "#F1F5F9"
                aqi_fg = "#0F172A"
                aqi_val_style = "font-size:1.1rem;"
            else:
                aqi_val = str(current_aqi["aqi"])
                aqi_cat = current_aqi["category"]
                aqi_bg = current_aqi["color"]
                aqi_fg = current_aqi["text_color"]
                aqi_val_style = ""

            dom_poll = current_aqi["dominant_pollutant"] or "Insufficient data"
            pm25_str = f"{curr_pm25:.1f} µg/m³" if curr_pm25 is not None else "N/A"
            pm10_str = f"{curr_pm10:.1f} µg/m³" if curr_pm10 is not None else "N/A"
            pm25_24_str = (
                f"24h avg: {avg24_pm25:.1f} µg/m³ ({pm25_24h_valid}/24h)"
                if avg24_pm25 is not None
                else f"24h avg: Insufficient data ({pm25_24h_valid}/24h)"
            )
            pm10_24_str = (
                f"24h avg: {avg24_pm10:.1f} µg/m³ ({pm10_24h_valid}/24h)"
                if avg24_pm10 is not None
                else f"24h avg: Insufficient data ({pm10_24h_valid}/24h)"
            )
            sub25 = current_aqi["pm25_sub_index"] if current_aqi["pm25_sub_index"] is not None else "N/A"
            sub10 = current_aqi["pm10_sub_index"] if current_aqi["pm10_sub_index"] is not None else "N/A"

            st.markdown(
                f"""
                <div class="bento-card">
                    <div class="bento-header">
                        <div class="bento-title">AQI as of {last_ist_str}</div>
                        <span class="bento-pill">{AQI_LABEL}</span>
                    </div>
                    <div class="tile-grid">
                        <div class="mini-tile" style="background:{aqi_bg}; color:{aqi_fg}; border-color:transparent;">
                            <div class="mini-tile-label" style="color:{aqi_fg}; opacity:0.92;">{AQI_LABEL}</div>
                            <div class="mini-tile-value" style="color:{aqi_fg}; {aqi_val_style}">{aqi_val}</div>
                            <span class="mini-tile-sub" style="color:#0F172A;">{aqi_cat}</span>
                        </div>
                        <div class="mini-tile">
                            <div class="mini-tile-label">Dominant & Sub-Indices</div>
                            <div class="mini-tile-value" style="{'font-size:1.1rem;' if dom_poll == 'Insufficient data' else ''}">{dom_poll}</div>
                            <span class="mini-tile-sub">PM2.5: {sub25} • PM10: {sub10}</span>
                        </div>
                        <div class="mini-tile">
                            <div class="mini-tile-label">PM2.5 (as of {last_ist_str})</div>
                            <div class="mini-tile-value">{pm25_str}</div>
                            <span class="mini-tile-sub">{pm25_24_str}</span>
                        </div>
                        <div class="mini-tile">
                            <div class="mini-tile-label">PM10 (as of {last_ist_str})</div>
                            <div class="mini-tile-value">{pm10_str}</div>
                            <span class="mini-tile-sub">{pm10_24_str}</span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_right:
            with st.spinner("Running leak-free 48-hour backtest windows..."):
                try:
                    bt = get_backtest_cached(
                        selected_id,
                        str(data_meta.get("fetched_at_utc", "")),
                        df,
                    )
                    summary = bt["summary"]
                    imp25 = summary["pm25_improvement_pct"]
                    imp10 = summary["pm10_improvement_pct"]
                    cls25 = "mae-delta-good" if imp25 >= 0 else "mae-delta-warn"
                    cls10 = "mae-delta-good" if imp10 >= 0 else "mae-delta-warn"

                    st.markdown(
                        f"""
                        <div class="bento-card">
                            <div class="orb-wrap">
                                <div class="blue-orb"></div>
                                <div>
                                    <div class="bento-title">Model Accuracy (Backtest)</div>
                                    <div class="brand-sub">{bt['num_windows']} × 48h windows vs. Same-Hour-Yesterday</div>
                                </div>
                            </div>
                            <div class="tile-grid">
                                <div class="mini-tile">
                                    <div class="mini-tile-label">Chronos PM2.5 MAE</div>
                                    <div class="mini-tile-value">{summary['chronos_pm25_mae']:.2f}</div>
                                    <span class="mini-tile-sub {cls25}">{imp25:+.1f}% vs baseline</span>
                                </div>
                                <div class="mini-tile">
                                    <div class="mini-tile-label">Baseline PM2.5 MAE</div>
                                    <div class="mini-tile-value">{summary['baseline_pm25_mae']:.2f}</div>
                                    <span class="mini-tile-sub">Same hour yesterday</span>
                                </div>
                                <div class="mini-tile">
                                    <div class="mini-tile-label">Chronos PM10 MAE</div>
                                    <div class="mini-tile-value">{summary['chronos_pm10_mae']:.2f}</div>
                                    <span class="mini-tile-sub {cls10}">{imp10:+.1f}% vs baseline</span>
                                </div>
                                <div class="mini-tile">
                                    <div class="mini-tile-label">Baseline PM10 MAE</div>
                                    <div class="mini-tile-value">{summary['baseline_pm10_mae']:.2f}</div>
                                    <span class="mini-tile-sub">Same hour yesterday</span>
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    win_df = bt["windows"].copy()
                    win_df["Window Start (IST)"] = win_df["window_start_utc"].apply(format_ist)
                    win_df["Window End (IST)"] = win_df["window_end_utc"].apply(format_ist)
                    display_cols = [
                        "Window Start (IST)",
                        "Window End (IST)",
                        "chronos_pm25_mae",
                        "baseline_pm25_mae",
                        "chronos_pm10_mae",
                        "baseline_pm10_mae",
                    ]
                    with st.expander(
                        f"Per-Window Backtest Breakdown ({bt['num_windows']} windows)",
                        expanded=False,
                    ):
                        st.dataframe(win_df[display_cols], width="stretch", hide_index=True)

                except InsufficientDataError as exc:
                    st.markdown(
                        """
                        <div class="bento-card">
                            <div class="orb-wrap">
                                <div class="blue-orb"></div>
                                <div>
                                    <div class="bento-title">Model Accuracy (Backtest)</div>
                                    <div class="brand-sub">Chronos-Bolt vs. Same-Hour-Yesterday</div>
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.warning(f"Backtest skipped: {exc}")

    with sub_hyperlocal:
        with st.spinner("Computing city-wide station snapshots & spatial IDW field..."):
            snapshots, hotspots_df = get_city_snapshots_cached(
                stations,
                force_refresh,
                st.session_state["refresh_token"],
            )

        if not snapshots:
            st.warning("No active stations with GPS coordinates available for spatial interpolation.")
        else:
            nb_options = list(BENGALURU_NEIGHBOURHOODS.keys()) + ["Custom Coordinates"]
            sel_col1, sel_col2, sel_col3 = st.columns([2, 1, 1])
            with sel_col1:
                chosen_area = st.selectbox(
                    "Select Unmonitored Bengaluru Neighbourhood",
                    options=nb_options,
                    index=0,
                )
            if chosen_area == "Custom Coordinates":
                with sel_col2:
                    target_lat = st.number_input("Latitude", value=12.9716, format="%.4f")
                with sel_col3:
                    target_lon = st.number_input("Longitude", value=77.5946, format="%.4f")
                target_label = f"({target_lat:.4f}, {target_lon:.4f})"
            else:
                target_lat, target_lon = BENGALURU_NEIGHBOURHOODS[chosen_area]
                target_label = chosen_area
                with sel_col2:
                    st.caption(f"Latitude: `{target_lat:.4f}`")
                with sel_col3:
                    st.caption(f"Longitude: `{target_lon:.4f}`")

            idw = estimate_hyperlocal_idw(target_lat, target_lon, snapshots)
            conf = idw["confidence"]
            idw_aqi_info = idw["aqi_info"]

            map_col, idw_col = st.columns([1.25, 1.0], gap="medium")
            with map_col:
                st.plotly_chart(
                    _plot_bengaluru_map(snapshots, target_label, idw),
                    width="stretch",
                )

            with idw_col:
                t_aqi = idw_aqi_info["aqi"]
                t_aqi_str = str(t_aqi) if t_aqi is not None else "Insufficient data"
                t_cat = idw_aqi_info["category"] if t_aqi is not None else "Need ≥16/24h"
                t_bg = idw_aqi_info["color"] if t_aqi is not None else "#F1F5F9"
                t_fg = idw_aqi_info["text_color"] if t_aqi is not None else "#0F172A"
                est25 = f"{idw['est_curr_pm25']:.1f} µg/m³" if idw["est_curr_pm25"] is not None else "N/A"
                est10 = f"{idw['est_curr_pm10']:.1f} µg/m³" if idw["est_curr_pm10"] is not None else "N/A"

                st.markdown(
                    f"""
                    <div class="bento-card">
                        <div class="bento-header">
                            <div class="bento-title">Hyperlocal Estimate: {target_label}</div>
                            <span class="bento-pill">Inverse Distance Weighting</span>
                        </div>
                        <div class="event-highlight" style="background:{conf['bg']}; color:{conf['color']};">
                            <div class="event-top">
                                <span class="event-title">{conf['label']}</span>
                                <span class="event-pill">{idw['nearest_distance_km']} km to nearest</span>
                            </div>
                            <div class="event-body">{conf['note']} Nearest active monitor: <b>{idw['nearest_station']}</b>.</div>
                        </div>
                        <div class="tile-grid">
                            <div class="mini-tile" style="background:{t_bg}; color:{t_fg}; border-color:transparent;">
                                <div class="mini-tile-label" style="color:{t_fg}; opacity:0.9;">IDW {AQI_LABEL}</div>
                                <div class="mini-tile-value" style="color:{t_fg}; {'font-size:1.05rem;' if t_aqi is None else ''}">{t_aqi_str}</div>
                                <span class="mini-tile-sub" style="color:#0F172A;">{t_cat}</span>
                            </div>
                            <div class="mini-tile">
                                <div class="mini-tile-label">Est. Particulate Levels</div>
                                <div class="mini-tile-value" style="font-size:1.12rem;">PM2.5: {est25}</div>
                                <span class="mini-tile-sub">PM10: {est10}</span>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if not idw["forecast_df"]["pm25_q50"].dropna().empty:
                    st.plotly_chart(
                        _plot_idw_forecast(idw["forecast_df"], target_label),
                        width="stretch",
                    )

            with st.expander("Spatial IDW Station Weights & Distances", expanded=False):
                st.dataframe(idw["weights_df"], width="stretch", hide_index=True)

            st.markdown('<div style="height: 8px;"></div>', unsafe_allow_html=True)
            hs_col, bs_col = st.columns(2, gap="medium")
            with hs_col:
                st.markdown(
                    """
                    <div class="section-strip">
                        <div class="section-heading">Bengaluru Hotspots Leaderboard (Live + 48h Peak)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.dataframe(hotspots_df, width="stretch", hide_index=True)

            with bs_col:
                st.markdown(
                    """
                    <div class="section-strip">
                        <div class="section-heading">Monitoring Blind-Spot Finder (For City Planners)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                blind_df = rank_monitoring_blind_spots(snapshots)
                st.dataframe(blind_df, width="stretch", hide_index=True)

    with sub_weather:
        st_lat = selected_station.get("latitude") or 12.9716
        st_lon = selected_station.get("longitude") or 77.5946

        weather_df = pd.DataFrame()
        weather_meta: Dict[str, Any] = {}
        try:
            weather_df, weather_meta = get_weather_cached(
                float(st_lat),
                float(st_lon),
                force_refresh,
                st.session_state["refresh_token"],
            )
        except WeatherError as exc:
            st.warning(f"Weather context unavailable: {exc}")

        if not weather_df.empty:
            if weather_meta.get("source") == "cache_fallback":
                st.warning(
                    f"Open-Meteo request failed (`{weather_meta.get('error')}`). "
                    f"Using cached weather from {format_ist(weather_meta.get('fetched_at_utc'))}."
                )

            now_hr = now_utc.floor("h")
            cur_w_slice = weather_df.loc[:now_hr]
            cur_w = cur_w_slice.iloc[-1] if not cur_w_slice.empty else weather_df.iloc[0]
            disp = assess_dispersion_risk(
                cur_w["wind_speed_10m"],
                cur_w["relative_humidity_2m"],
                cur_w["precipitation"],
            )
            w_dir = compass_direction(cur_w["wind_direction_10m"])

            w_col1, w_col2 = st.columns([1.0, 1.4], gap="medium")
            with w_col1:
                st.markdown(
                    f"""
                    <div class="bento-card">
                        <div class="bento-header">
                            <div class="bento-title">Live Weather & Dispersion Risk</div>
                            <span class="bento-pill">Open-Meteo</span>
                        </div>
                        <div class="event-highlight" style="background:{disp['bg']}; color:{disp['color']};">
                            <div class="event-top">
                                <span class="event-title">{disp['level']}</span>
                                <span class="event-pill">{cur_w['wind_speed_10m']:.1f} km/h {w_dir}</span>
                            </div>
                            <div class="event-body">{disp['summary']}</div>
                        </div>
                        <div class="tile-grid">
                            <div class="mini-tile">
                                <div class="mini-tile-label">Temperature</div>
                                <div class="mini-tile-value">{cur_w['temperature_2m']:.1f} °C</div>
                                <span class="mini-tile-sub">At {selected_station['name'].split(',')[0]}</span>
                            </div>
                            <div class="mini-tile">
                                <div class="mini-tile-label">Humidity & Rain</div>
                                <div class="mini-tile-value">{cur_w['relative_humidity_2m']:.0f}% RH</div>
                                <span class="mini-tile-sub">Precip: {cur_w['precipitation']:.1f} mm/h</span>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with w_col2:
                st.plotly_chart(
                    _plot_weather_vs_pm(forecast_with_aqi, weather_df),
                    width="stretch",
                )

        advisories = compute_actionable_advisories(
            df, forecast_with_aqi, now_utc=now_utc
        )
        best_win = advisories["best_outdoor_window"]
        worst_win = advisories["worst_exposure_window"]
        peak_hrs = advisories["peak_hours_ist"]

        adv_col1, adv_col2 = st.columns(2, gap="medium")
        with adv_col1:
            if best_win and worst_win:
                st.markdown(
                    f"""
                    <div class="bento-card">
                        <div class="bento-header">
                            <div class="bento-title">Resident Action Plan (Next 48h)</div>
                            <span class="bento-pill">Outdoor Timing</span>
                        </div>
                        <div class="event-highlight" style="background:#DCFCE7; color:#166534;">
                            <div class="event-top">
                                <span class="event-title">Best Clean-Air Outdoor Window (3h)</span>
                                <span class="event-pill">Lowest PM</span>
                            </div>
                            <div class="event-body">
                                <b>{best_win['start_ist']}</b> → <b>{best_win['end_ist']}</b><br>
                                Expected avg PM2.5: <b>{best_win['avg_pm25']} µg/m³</b> • PM10: <b>{best_win['avg_pm10']} µg/m³</b>
                            </div>
                        </div>
                        <div class="event-highlight" style="background:#FEE2E2; color:#991B1B;">
                            <div class="event-top">
                                <span class="event-title">Peak Exposure Window to Avoid (3h)</span>
                                <span class="event-pill">Highest PM</span>
                            </div>
                            <div class="event-body">
                                <b>{worst_win['start_ist']}</b> → <b>{worst_win['end_ist']}</b><br>
                                Expected avg PM2.5: <b>{worst_win['avg_pm25']} µg/m³</b> • PM10: <b>{worst_win['avg_pm10']} µg/m³</b>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.info("Not enough future forecast hours to compute 3-hour outdoor windows.")

        with adv_col2:
            peak_str = ", ".join(f"{h:02d}:00 IST" for h in peak_hrs) if peak_hrs else "N/A"
            st.markdown(
                f"""
                <div class="bento-card">
                    <div class="bento-header">
                        <div class="bento-title">City Planner Insights ({selected_station['name'].split(',')[0]})</div>
                        <span class="bento-pill">30-Day Real Profile</span>
                    </div>
                    <div class="sub-info-card" style="margin-bottom:10px;">
                        <b>Recurring Peak Pollution Hours (IST):</b> {peak_str}<br>
                        <b>Recommended Mitigation:</b> Target road-dust suppression, construction-site checks,
                        and heavy-vehicle traffic management ahead of these recurring peak hours
                        and in high blind-spot zones (&gt;7 km from active monitors).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if not advisories["diurnal_profile"].empty:
                st.plotly_chart(
                    _plot_diurnal_profile(advisories["diurnal_profile"], peak_hrs),
                    width="stretch",
                )
