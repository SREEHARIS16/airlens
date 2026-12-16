"""Shared CSS styles and attribution footer for VayuNetra."""

import streamlit as st


def inject_custom_css() -> None:
    """Apply clean soft-light SaaS bento styling with guaranteed dark-on-light contrast."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, .stApp, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #111827;
        }

        .stApp {
            background-color: #EEF1F6;
        }

        header[data-testid="stHeader"] {
            background: rgba(238, 241, 246, 0.85);
            backdrop-filter: blur(8px);
        }

        .block-container {
            padding-top: 3.4rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }

        .top-nav-shell {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 22px;
            padding: 14px 20px;
            box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            margin-bottom: 14px;
        }
        .brand-group {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .brand-logo {
            width: 40px;
            height: 40px;
            border-radius: 12px;
            background: linear-gradient(135deg, #3B82F6 0%, #6366F1 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #FFFFFF;
            font-weight: 800;
            font-size: 0.95rem;
            box-shadow: 0 4px 12px rgba(59, 130, 246, 0.28);
        }
        .brand-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #111827;
            line-height: 1.25;
        }
        .brand-sub {
            font-size: 0.8rem;
            color: #64748B;
            font-weight: 500;
        }
        .pill-row {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }
        .nav-pill {
            background: #F1F5F9;
            color: #334155;
            border: 1px solid #E2E8F0;
            border-radius: 999px;
            padding: 6px 14px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .nav-pill.active {
            background: #FFFFFF;
            color: #0F172A;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
        }

        .section-strip {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px;
            margin: 12px 2px 10px 2px;
        }
        .section-heading {
            font-size: 1.12rem;
            font-weight: 700;
            color: #0F172A;
        }
        .bento-chip {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            color: #334155;
            border-radius: 999px;
            padding: 5px 13px;
            font-size: 0.76rem;
            font-weight: 600;
            white-space: nowrap;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
        }
        .bento-chip.stale {
            background: #FEF3C7;
            border-color: #F59E0B;
            color: #92400E;
        }
        .bento-chip.fresh {
            background: #DCFCE7;
            border-color: #22C55E;
            color: #166534;
        }

        .bento-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 22px;
            padding: 20px 22px;
            box-shadow: 0 6px 24px rgba(15, 23, 42, 0.04);
            height: 100%;
            margin-bottom: 14px;
        }
        .bento-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 14px;
            gap: 8px;
        }
        .bento-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
        }
        .bento-pill {
            background: #F1F5F9;
            border: 1px solid #E2E8F0;
            color: #475569;
            border-radius: 999px;
            padding: 4px 11px;
            font-size: 0.74rem;
            font-weight: 600;
            white-space: nowrap;
        }

        .tile-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 12px;
        }
        .mini-tile {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 14px 15px;
        }
        .mini-tile-label {
            font-size: 0.75rem;
            font-weight: 600;
            color: #64748B;
            margin-bottom: 6px;
        }
        .mini-tile-value {
            font-size: 1.42rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
        }
        .mini-tile-sub {
            margin-top: 8px;
            display: inline-block;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 999px;
            padding: 3px 10px;
            font-size: 0.72rem;
            font-weight: 600;
            color: #334155;
        }

        .event-highlight {
            border-radius: 16px;
            padding: 15px 17px;
            margin-bottom: 12px;
            border: 1px solid rgba(15, 23, 42, 0.08);
        }
        .event-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            margin-bottom: 6px;
        }
        .event-title {
            font-size: 0.94rem;
            font-weight: 700;
        }
        .event-pill {
            background: rgba(255, 255, 255, 0.92);
            color: #0F172A;
            border-radius: 999px;
            padding: 3px 10px;
            font-size: 0.72rem;
            font-weight: 700;
            white-space: nowrap;
        }
        .event-body {
            font-size: 0.83rem;
            line-height: 1.45;
        }
        .sub-info-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 12px 14px;
            font-size: 0.8rem;
            line-height: 1.5;
            color: #334155;
        }

        .orb-wrap {
            display: flex;
            align-items: center;
            gap: 14px;
            margin-bottom: 14px;
        }
        .blue-orb {
            width: 48px;
            height: 48px;
            flex-shrink: 0;
            border-radius: 50%;
            background: radial-gradient(circle at 32% 30%, #DBEAFE 0%, #60A5FA 48%, #2563EB 100%);
            box-shadow: 0 8px 20px rgba(59, 130, 246, 0.30), inset 0 -4px 8px rgba(29, 78, 216, 0.35);
        }
        .mae-delta-good {
            color: #15803D;
            background: #DCFCE7;
            border-color: #86EFAC;
        }
        .mae-delta-warn {
            color: #B45309;
            background: #FEF3C7;
            border-color: #FCD34D;
        }

        div[data-testid="stPlotlyChart"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 22px;
            padding: 12px 14px 6px 14px;
            box-shadow: 0 6px 24px rgba(15, 23, 42, 0.04);
        }

        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            color: #111827 !important;
            border-radius: 999px !important;
            border: 1px solid #CBD5E1 !important;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            min-height: 42px;
        }
        div[data-testid="stSelectbox"] span,
        div[data-testid="stSelectbox"] input {
            color: #111827 !important;
            font-weight: 500 !important;
        }
        div[data-testid="stButton"] > button {
            border-radius: 999px !important;
            border: 1px solid #CBD5E1 !important;
            background-color: #FFFFFF !important;
            color: #111827 !important;
            font-weight: 600 !important;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            min-height: 42px;
        }
        div[data-testid="stButton"] > button:hover {
            border-color: #3B82F6 !important;
            color: #2563EB !important;
        }

        button[data-baseweb="tab"] {
            border-radius: 999px !important;
            padding: 6px 16px !important;
            font-weight: 600 !important;
            color: #475569 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
        }

        div[data-testid="stAlert"] {
            border-radius: 16px !important;
        }
        div[data-testid="stExpander"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 18px;
            margin-top: 8px;
        }
        .footer-credits {
            margin-top: 24px;
            padding: 12px 18px;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            font-size: 0.78rem;
            color: #475569;
            text-align: center;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_credits_footer() -> None:
    """Display required attribution for all data sources and pretrained models."""
    st.markdown(
        """
        <div class="footer-credits">
            <b>Data &amp; Model Credits:</b>
            OpenAQ v3 • Copernicus Sentinel-2 &amp; Sentinel-5P • Google Earth Engine •
            Open-Meteo • Amazon Chronos-Bolt • UNEP IMEO MARS-S2L (CC BY-NC-SA 4.0)
        </div>
        """,
        unsafe_allow_html=True,
    )
