"""VayuNetra Streamlit application router across 4 tabs."""

from __future__ import annotations

import streamlit as st

from predict import get_device
from ui.styles import inject_custom_css, render_credits_footer
from ui.tab_air_quality import render_air_quality_tab
from ui.tab_gases import render_gases_tab
from ui.tab_methane import render_methane_tab
from ui.tab_satellite import render_satellite_tab

st.set_page_config(
    page_title="VayuNetra — Air Quality & Satellite Intelligence",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def main() -> None:
    inject_custom_css()
    device_label = get_device().upper()

    st.markdown(
        f"""
        <div class="top-nav-shell">
            <div class="brand-group">
                <div class="brand-logo">VN</div>
                <div>
                    <div class="brand-title">VayuNetra — Hyperlocal Air Quality &amp; Satellite Monitoring</div>
                    <div class="brand-sub">OpenAQ v3 • Chronos-Bolt 48h • Sentinel-2 &amp; Sentinel-5P (GEE) • MARS-S2L</div>
                </div>
            </div>
            <div class="pill-row">
                <span class="nav-pill active">4-Module Platform</span>
                <span class="nav-pill">Timezone: Asia/Kolkata</span>
                <span class="nav-pill">Device: {device_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_aq, tab_sat, tab_gases, tab_methane = st.tabs(
        [
            "1. Air Quality",
            "2. Satellite View",
            "3. Gases",
            "4. Methane Detection",
        ]
    )

    with tab_aq:
        render_air_quality_tab()

    with tab_sat:
        render_satellite_tab()

    with tab_gases:
        render_gases_tab()

    with tab_methane:
        render_methane_tab()

    render_credits_footer()


if __name__ == "__main__":
    main()
