"""Phase 1 UI tab: Sentinel-2 True-Color Satellite View for Bengaluru."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import streamlit as st

from services.earth_engine import (
    EarthEngineConfigError,
    EarthEngineNoSceneError,
    S2_SR_COLLECTION,
    SATELLITE_PRESETS,
    fetch_sentinel2_true_color,
)


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_s2_cached(
    preset: str, max_cloud_pct: int, lookback_days: int, refresh_nonce: int
) -> Dict[str, Any]:
    return fetch_sentinel2_true_color(
        preset_name=preset,
        max_cloud_pct=max_cloud_pct,
        lookback_days=lookback_days,
        force_refresh=refresh_nonce > 0,
    )


def render_satellite_tab() -> None:
    """Render Sentinel-2 true-color view with presets, cloud slider, and acquisition metadata."""
    st.markdown(
        """
        <div class="section-strip">
            <div class="section-heading">Sentinel-2 True-Color Satellite View (Level-2A Surface Reflectance)</div>
            <div class="pill-row">
                <span class="bento-chip">Dataset: COPERNICUS/S2_SR_HARMONIZED (B4, B3, B2)</span>
                <span class="bento-chip">Historical Archive (Not Live)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns([2, 2, 1.3, 1.2], gap="medium")
    with c1:
        preset = st.selectbox(
            "Bengaluru Preset Region",
            options=list(SATELLITE_PRESETS.keys()),
            key="sat_preset",
        )
    with c2:
        max_cloud = st.slider(
            "Max Cloud Cover (%)",
            min_value=5,
            max_value=60,
            value=20,
            step=5,
            key="sat_cloud",
        )
    with c3:
        lookback = st.selectbox(
            "Lookback Window",
            options=[30, 60, 90, 180],
            index=2,
            format_func=lambda d: f"Last {d} days",
            key="sat_lookback",
        )
    with c4:
        st.write("")
        run_clicked = st.button("🛰️ Load Satellite Scene", width="stretch", key="sat_run_btn")

    if "sat_last_result" not in st.session_state:
        st.session_state["sat_last_result"] = None
    if "sat_refresh_nonce" not in st.session_state:
        st.session_state["sat_refresh_nonce"] = 0

    if run_clicked:
        st.session_state["sat_refresh_nonce"] += 1
        with st.spinner(f"Querying Google Earth Engine ({S2_SR_COLLECTION}) for {preset}..."):
            try:
                res = _fetch_s2_cached(
                    preset,
                    max_cloud,
                    lookback,
                    st.session_state["sat_refresh_nonce"],
                )
                st.session_state["sat_last_result"] = {"ok": True, "data": res}
            except (EarthEngineConfigError, EarthEngineNoSceneError, Exception) as exc:
                st.session_state["sat_last_result"] = {"ok": False, "error": str(exc)}

    state = st.session_state.get("sat_last_result")
    if state is None:
        st.info(
            "Select a Bengaluru preset (`Bengaluru (Citywide)`, `Peenya`, `Whitefield`, or `Silk Board`), "
            "adjust the cloud slider, and click **Load Satellite Scene** to fetch the most recent clear Sentinel-2 image."
        )
        return

    if not state["ok"]:
        st.error(f"Earth Engine could not load Sentinel-2 imagery: {state['error']}")
        return

    meta = state["data"]
    img_col, meta_col = st.columns([1.45, 1.0], gap="medium")
    with img_col:
        img_path = Path(meta["image_path"])
        if img_path.exists():
            st.image(
                str(img_path),
                caption=(
                    f"{meta['preset']} — {meta['dataset']} True Color (B4/B3/B2) • "
                    f"Acquired {meta['acquisition_ist']}"
                ),
                width="stretch",
            )
        else:
            st.error("Cached Sentinel-2 image file not found. Click Load Satellite Scene again.")

    with meta_col:
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="bento-header">
                    <div class="bento-title">{meta['preset']} Scene Metadata</div>
                    <span class="bento-pill">Sentinel-2 L2A</span>
                </div>
                <div class="tile-grid">
                    <div class="mini-tile">
                        <div class="mini-tile-label">Acquisition Date (IST)</div>
                        <div class="mini-tile-value" style="font-size:1.05rem;">{meta['acquisition_ist']}</div>
                        <span class="mini-tile-sub">UTC: {meta['acquisition_utc'][:19]}Z</span>
                    </div>
                    <div class="mini-tile">
                        <div class="mini-tile-label">Image Age</div>
                        <div class="mini-tile-value" style="font-size:1.15rem;">{meta['image_age']}</div>
                        <span class="mini-tile-sub">Archive pass (not live)</span>
                    </div>
                    <div class="mini-tile">
                        <div class="mini-tile-label">Cloud Cover</div>
                        <div class="mini-tile-value">{meta['cloud_pct']:.1f}%</div>
                        <span class="mini-tile-sub">Filter: &lt; {max_cloud}%</span>
                    </div>
                    <div class="mini-tile">
                        <div class="mini-tile-label">MGRS Tile &amp; Radius</div>
                        <div class="mini-tile-value" style="font-size:1.15rem;">{meta['mgrs_tile']}</div>
                        <span class="mini-tile-sub">Buffer: {meta['radius_m'] / 1000:.1f} km</span>
                    </div>
                </div>
                <div class="sub-info-card" style="margin-top:12px;">
                    <b>Scene ID:</b> <code>{meta['scene_id']}</code><br>
                    <b>Center:</b> {meta['center_lat']:.4f}, {meta['center_lon']:.4f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
