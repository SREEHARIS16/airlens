"""Phase 2 UI tab: Sentinel-5P Atmospheric Trace Gases (NO2, CO, SO2, CH4)."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from services.earth_engine import EarthEngineConfigError, SATELLITE_PRESETS
from services.gases import (
    GAS_PRESETS,
    GASES_DISCLAIMER,
    S5P_GASES,
    GasDataError,
    fetch_s5p_gas,
)


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_gas_cached(
    gas: str,
    preset_name: str,
    z_thresh: float,
    refresh_nonce: int,
) -> Dict[str, Any]:
    return fetch_s5p_gas(
        gas=gas,
        preset_name=preset_name,
        months=12,
        baseline_days=30,
        z_thresh=z_thresh,
        force_refresh=refresh_nonce > 0,
    )


def _fmt_val(val: Any, unit: str) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "N/A"
    v = float(val)
    if unit == "ppb":
        return f"{v:.1f} ppb"
    if abs(v) >= 0.001 or v == 0:
        return f"{v:.4f} {unit}"
    return f"{v:.3e} {unit}"


def _build_spatial_map_fig(data: Dict[str, Any]) -> go.Figure:
    west, south, east, north = data["bbox"]
    png_path = Path(data["map_image_path"])
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    img_uri = f"data:image/png;base64,{b64}"

    # Landmark pins within Bengaluru metro area
    pins_lat = [v[0] for v in SATELLITE_PRESETS.values()]
    pins_lon = [v[1] for v in SATELLITE_PRESETS.values()]
    pins_txt = list(SATELLITE_PRESETS.keys())

    fig = go.Figure()
    # Invisible scatter trace solely to provide an anchored physical colorbar
    colorscale = [[i / (len(data["palette"]) - 1), c] for i, c in enumerate(data["palette"])]
    fig.add_trace(
        go.Scattermap(
            lat=[data["center_lat"]],
            lon=[data["center_lon"]],
            mode="markers",
            marker=dict(
                size=0.1,
                opacity=0.0,
                color=[data["vis_min"]],
                cmin=data["vis_min"],
                cmax=data["vis_max"],
                colorscale=colorscale,
                showscale=True,
                colorbar=dict(
                    title=dict(text=data["unit"], font=dict(size=11)),
                    thickness=12,
                    len=0.82,
                    x=1.01,
                ),
            ),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=pins_lat,
            lon=pins_lon,
            mode="markers+text",
            marker=dict(size=10, color="#ffffff"),
            text=pins_txt,
            textposition="top center",
            textfont=dict(size=11, color="#0f172a"),
            name="Bengaluru Zones",
            hovertemplate="<b>%{text}</b><br>Lat: %{lat:.4f}, Lon: %{lon:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        map=dict(
            style="open-street-map",
            center=dict(lat=data["center_lat"], lon=data["center_lon"]),
            zoom=9.2,
            layers=[
                {
                    "sourcetype": "image",
                    "source": img_uri,
                    "coordinates": [
                        [west, north],
                        [east, north],
                        [east, south],
                        [west, south],
                    ],
                    "opacity": 0.68,
                    "below": "traces",
                }
            ],
        ),
        margin=dict(l=0, r=48, t=12, b=0),
        height=390,
        showlegend=False,
    )
    return fig


def _build_timeseries_fig(data: Dict[str, Any]) -> go.Figure:
    df = pd.DataFrame(data["series"])
    df["date"] = pd.to_datetime(df["date"])
    unit = data["unit"]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.72, 0.28],
        subplot_titles=(
            f"12-Month {data['gas']} Column Trend ({unit}) & Prior 30d Baseline",
            "Daily Valid-Pixel Coverage Over ROI (%)",
        ),
    )

    # Prior 30-day rolling median baseline
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["baseline_median"],
            mode="lines",
            name="Prior 30d Median",
            line=dict(color="#64748b", width=1.6, dash="dash"),
            connectgaps=False,
        ),
        row=1,
        col=1,
    )

    # Observed daily column value
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["val"],
            mode="lines+markers",
            name=f"{data['gas']} Column ({unit})",
            line=dict(color="#2563eb", width=2.0),
            marker=dict(size=4, color="#2563eb"),
            connectgaps=False,
            customdata=df[["coverage_pct", "mad_z_score", "anomaly_status"]].to_numpy(),
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>"
                + f"{data['gas']}: %{{y:.4g}} {unit}<br>"
                + "Valid pixels: %{customdata[0]:.1f}%<br>"
                + "MAD z-score: %{customdata[1]:.2f} (%{customdata[2]})"
                + "<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )

    # Flagged MAD anomalies
    unusual = df[df["is_unusual"] == True]  # noqa: E712
    if not unusual.empty:
        fig.add_trace(
            go.Scatter(
                x=unusual["date"],
                y=unusual["val"],
                mode="markers",
                name=f"Unusual Day (|z| >= {data['z_thresh']:.1f})",
                marker=dict(
                    size=10,
                    color="#dc2626",
                    symbol="diamond",
                    line=dict(width=1.5, color="#ffffff"),
                ),
                customdata=unusual[["mad_z_score", "coverage_pct", "anomaly_status"]].to_numpy(),
                hovertemplate=(
                    "<b>UNUSUAL: %{x|%Y-%m-%d}</b><br>"
                    + f"{data['gas']}: %{{y:.4g}} {unit}<br>"
                    + "MAD z-score: %{customdata[0]:.2f} (%{customdata[2]})<br>"
                    + "Valid pixels: %{customdata[1]:.1f}%"
                    + "<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )

    # Zero line for DOAS SO2 honesty
    if data["gas"] == "SO2":
        fig.add_hline(y=0.0, line_dash="dot", line_color="#94a3b8", row=1, col=1)

    # Valid-pixel coverage bars
    bar_colors = [
        "#22c55e" if c >= 50 else ("#f59e0b" if c > 0 else "#e2e8f0")
        for c in df["coverage_pct"]
    ]
    fig.add_trace(
        go.Bar(
            x=df["date"],
            y=df["coverage_pct"],
            name="Valid-Pixel Coverage %",
            marker_color=bar_colors,
            hovertemplate="%{x|%Y-%m-%d}<br>Valid Pixels: %{y:.1f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text=unit, row=1, col=1, gridcolor="rgba(148,163,184,0.22)")
    fig.update_yaxes(title_text="Valid %", range=[0, 105], row=2, col=1, gridcolor="rgba(148,163,184,0.22)")
    fig.update_layout(
        height=430,
        margin=dict(l=12, r=12, t=34, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, x=0.0),
        plot_bgcolor="rgba(255,255,255,0.8)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_gases_tab() -> None:
    """Render Sentinel-5P NO2, CO, SO2, CH4 spatial composite, 12-month trend, coverage & MAD anomalies."""
    st.markdown(
        """
        <div class="section-strip">
            <div class="section-heading">Sentinel-5P Atmospheric Trace Gases (Column Measurements)</div>
            <div class="pill-row">
                <span class="bento-chip">COPERNICUS/S5P/OFFL/L3</span>
                <span class="bento-chip">Column Density / XCH4 (Not Surface AQI)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(GASES_DISCLAIMER)

    c1, c2, c3, c4 = st.columns([1.4, 2.0, 1.1, 1.3], gap="medium")
    with c1:
        gas = st.selectbox(
            "Trace Gas",
            options=list(S5P_GASES.keys()),
            format_func=lambda g: f"{g} — {S5P_GASES[g]['name'].split('(')[0].strip()}",
            key="gas_select",
        )
    with c2:
        preset = st.selectbox(
            "Bengaluru Region",
            options=list(GAS_PRESETS.keys()),
            key="gas_preset",
        )
    with c3:
        z_thresh = st.slider(
            "MAD |z| Threshold",
            min_value=1.5,
            max_value=4.0,
            value=2.5,
            step=0.5,
            key="gas_zthresh",
        )
    with c4:
        st.write("")
        run_btn = st.button("🛰️ Run Gas Analysis", width="stretch", key="gas_run_btn")

    state_key = "gas_last_result"
    nonce_key = "gas_refresh_nonce"
    if state_key not in st.session_state:
        st.session_state[state_key] = None
    if nonce_key not in st.session_state:
        st.session_state[nonce_key] = 0

    if run_btn:
        st.session_state[nonce_key] += 1
        with st.spinner(
            f"Querying Sentinel-5P {gas} ({S5P_GASES[gas]['collection']}) for 12 months + prior 30d baseline..."
        ):
            try:
                res = _fetch_gas_cached(gas, preset, float(z_thresh), st.session_state[nonce_key])
                st.session_state[state_key] = {
                    "ok": True,
                    "selection": (gas, preset, float(z_thresh)),
                    "data": res,
                }
            except (EarthEngineConfigError, GasDataError, Exception) as exc:
                st.session_state[state_key] = {
                    "ok": False,
                    "selection": (gas, preset, float(z_thresh)),
                    "error": str(exc),
                }

    state = st.session_state.get(state_key)
    if state is None or state.get("selection") != (gas, preset, float(z_thresh)):
        cfg = S5P_GASES[gas]
        st.info(
            f"Selected **{cfg['name']}** (`{cfg['collection']}` • Band: `{cfg['band']}` • Units: `{cfg['unit']}`). "
            "Click **Run Gas Analysis** to load the 30-day spatial map, 12-month time series, valid-pixel coverage, "
            "and rolling 30-day MAD anomaly flags."
        )
        return

    if not state["ok"]:
        st.error(f"Could not load Sentinel-5P {gas} data: {state['error']}")
        return

    data = state["data"]
    unit = data["unit"]

    # KPI Row
    st.markdown(
        f"""
        <div class="bento-card" style="margin-bottom:14px;">
            <div class="bento-header">
                <div class="bento-title">{data['name']} — {data['preset_name']}</div>
                <span class="bento-pill">Latest Pass: {data['latest_observation_date']} (Not Live)</span>
            </div>
            <div class="tile-grid" style="grid-template-columns: repeat(4, minmax(0, 1fr));">
                <div class="mini-tile">
                    <div class="mini-tile-label">Latest Valid Column Mean</div>
                    <div class="mini-tile-value" style="font-size:1.15rem;">{_fmt_val(data['latest_valid_val'], unit)}</div>
                    <span class="mini-tile-sub">Observed {data['latest_valid_date'] or 'N/A'}</span>
                </div>
                <div class="mini-tile">
                    <div class="mini-tile-label">30-Day Spatial Composite</div>
                    <div class="mini-tile-value" style="font-size:1.15rem;">{_fmt_val(data['map_mean_val'], unit)}</div>
                    <span class="mini-tile-sub">{data['map_window_start']} to {data['map_window_end']}</span>
                </div>
                <div class="mini-tile">
                    <div class="mini-tile-label">Valid-Pixel Coverage</div>
                    <div class="mini-tile-value" style="font-size:1.15rem;">{data['mean_valid_coverage_pct']:.1f}% avg</div>
                    <span class="mini-tile-sub">Valid days: {data['display_valid_days']}/{data['display_total_days']} • Map: {data['map_valid_coverage_pct']:.1f}%</span>
                </div>
                <div class="mini-tile">
                    <div class="mini-tile-label">Unusual Days (MAD |z| ≥ {data['z_thresh']:.1f})</div>
                    <div class="mini-tile-value" style="font-size:1.15rem;">{data['unusual_days_count']}</div>
                    <span class="mini-tile-sub">vs prior 30-day rolling baseline</span>
                </div>
            </div>
            <div class="sub-info-card" style="margin-top:10px;">
                <b>Band:</b> <code>{data['band']}</code> • <b>Quality Filter:</b> {data['qa_note']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    map_col, ts_col = st.columns([1.0, 1.35], gap="medium")
    with map_col:
        st.markdown("##### 30-Day Spatial Column Map (Bengaluru)")
        st.caption(
            f"Composite window: `{data['map_window_start']}` to `{data['map_window_end']}` • "
            f"ROI valid-pixel coverage: `{data['map_valid_coverage_pct']:.1f}%`"
        )
        if Path(data["map_image_path"]).exists():
            st.plotly_chart(_build_spatial_map_fig(data), width="stretch", config={"displayModeBar": False})
        else:
            st.warning("Spatial map PNG not found.")

    with ts_col:
        st.markdown("##### 12-Month Trend & Rolling 30-Day MAD Anomalies")
        st.caption(
            f"Window: `{data['display_start_date']}` to `{data['display_end_date']}` • "
            f"Baseline: previous {data['baseline_days']} days median ± 1.4826×MAD"
        )
        st.plotly_chart(_build_timeseries_fig(data), width="stretch", config={"displayModeBar": True})

    df_series = pd.DataFrame(data["series"])
    unusual_df = df_series[df_series["is_unusual"] == True].copy()  # noqa: E712
    with st.expander(f"Inspect Unusual Days ({len(unusual_df)} flagged)", expanded=len(unusual_df) > 0):
        if unusual_df.empty:
            st.write(f"No days exceeded |MAD z-score| ≥ {data['z_thresh']:.1f} over the 12-month window.")
        else:
            show_df = unusual_df[
                ["date", "val", "baseline_median", "mad_z_score", "coverage_pct", "anomaly_status"]
            ].rename(
                columns={
                    "date": "Date (UTC)",
                    "val": f"Value ({unit})",
                    "baseline_median": f"Prior 30d Median ({unit})",
                    "mad_z_score": "MAD z-score",
                    "coverage_pct": "Valid Pixels (%)",
                    "anomaly_status": "Flag",
                }
            )
            st.dataframe(show_df.sort_values("Date (UTC)", ascending=False), width="stretch", hide_index=True)
