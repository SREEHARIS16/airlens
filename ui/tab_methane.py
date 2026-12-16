"""Phase 3 & 4 UI tab: MARS-S2L Methane Plume Detection (Verified, Upload, Recent)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from services.methane import (
    RECENT_SCAN_SITES,
    ROOT_DIR,
    MethaneInferenceError,
    MethaneRecentScanError,
    MethaneValidationError,
    get_verified_scenes,
    run_methane_inference,
    run_recent_methane_scan,
)


def _plot_satellite_with_contours(
    result: Dict[str, Any],
    show_gt: bool = False,
) -> go.Figure:
    """Render true-color satellite image with red predicted plume outline (and optional GT)."""
    rgb = result["arrays"]["rgb"]
    h, w = rgb.shape[:2]

    fig = go.Figure()
    fig.add_trace(go.Image(z=rgb))

    # Predicted plume outline in red
    for i, contour in enumerate(result.get("pred_contours") or []):
        fig.add_trace(
            go.Scatter(
                x=contour["x"],
                y=contour["y"],
                mode="lines",
                line=dict(color="#EF4444", width=2.5),
                name="Predicted Plume" if i == 0 else None,
                showlegend=(i == 0),
                hoverinfo="skip",
            )
        )

    # Optional expert-marked plume outline
    if show_gt and result.get("has_ground_truth"):
        for i, contour in enumerate(result.get("gt_contours") or []):
            fig.add_trace(
                go.Scatter(
                    x=contour["x"],
                    y=contour["y"],
                    mode="lines",
                    line=dict(color="#10B981", width=2.2, dash="dot"),
                    name="Expert Ground Truth" if i == 0 else None,
                    showlegend=(i == 0),
                    hoverinfo="skip",
                )
            )

    fig.update_layout(
        title=dict(
            text="Satellite Image & Predicted Plume Outline (Red)",
            x=0.0,
            font=dict(size=14, color="#0F172A"),
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#334155", family="Plus Jakarta Sans, sans-serif"),
        height=400,
        margin=dict(l=16, r=16, t=54, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            font=dict(size=11, color="#334155"),
        ),
        xaxis=dict(range=[0, w], showticklabels=False, zeroline=False),
        yaxis=dict(
            range=[h, 0],
            scaleanchor="x",
            scaleratio=1,
            showticklabels=False,
            zeroline=False,
        ),
    )
    return fig


def _plot_mbmp_heatmap(result: Dict[str, Any]) -> go.Figure:
    """Render official MBMP methane enhancement heatmap."""
    mbmp = result["arrays"]["mbmp"]
    h, w = mbmp.shape[:2]

    fig = go.Figure(
        go.Heatmap(
            z=mbmp,
            colorscale="RdYlBu_r",
            zmid=1.0,
            zmin=0.75,
            zmax=1.25,
            colorbar=dict(title="MBMP", thickness=14),
            hovertemplate="x=%{x}, y=%{y}<br>MBMP=%{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="Methane Enhancement Heatmap (MBMP B12/B11 Multi-Pass Ratio)",
            x=0.0,
            font=dict(size=14, color="#0F172A"),
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#334155", family="Plus Jakarta Sans, sans-serif"),
        height=400,
        margin=dict(l=16, r=16, t=54, b=16),
        xaxis=dict(range=[0, w], showticklabels=False, zeroline=False),
        yaxis=dict(
            range=[h, 0],
            scaleanchor="x",
            scaleratio=1,
            showticklabels=False,
            zeroline=False,
        ),
    )
    return fig


def _render_result_screen(
    result: Dict[str, Any],
    context_label: str,
    toggle_key: str,
) -> None:
    """Render the identical 6-part result screen across Verified, Upload, and Recent modes."""
    verdict = result["verdict"]
    is_plume = bool(result["is_plume"])

    if is_plume:
        st.warning(
            f"⚠️ **{verdict}** — {context_label}. "
            "Automated MARS-S2L predictions can produce false positives and must be verified by an analyst."
        )
    else:
        st.success(f"✅ **{verdict}** — {context_label}.")

    has_gt = bool(result.get("has_ground_truth"))
    iou_val = result.get("iou")
    iou_str = f"{iou_val:.3f}" if iou_val is not None else ("1.000 (both empty)" if has_gt and result.get("gt_pixels") == 0 and result.get("plume_pixels") == 0 else "N/A")

    show_gt = False
    if has_gt:
        show_gt = st.checkbox(
            "Show expert-marked ground-truth plume outline",
            value=True,
            key=toggle_key,
        )

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.markdown(
            f"""
            <div class="mini-tile">
                <div class="mini-tile-label">Model Score</div>
                <div class="mini-tile-value">{result['scene_score']:.3f}</div>
                <span class="mini-tile-sub">Threshold: 0.500 (≥100 px)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="mini-tile">
                <div class="mini-tile-label">Predicted Plume Area</div>
                <div class="mini-tile-value">{result['plume_area_km2']:.4f} km²</div>
                <span class="mini-tile-sub">{result['plume_pixels']} px ({result['plume_area_m2']:.0f} m²)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="mini-tile">
                <div class="mini-tile-label">Processing Time</div>
                <div class="mini-tile-value">{result['processing_time_s']:.2f} s</div>
                <span class="mini-tile-sub">Device: {result['device'].upper()} • Clear: {result['clear_pct']:.1f}%</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        gt_sub = (
            f"GT: {result['gt_pixels']} px (TP={result['tp']}, FP={result['fp']}, FN={result['fn']})"
            if has_gt
            else "No ground truth provided"
        )
        st.markdown(
            f"""
            <div class="mini-tile">
                <div class="mini-tile-label">Expert GT IoU</div>
                <div class="mini-tile-value">{iou_str if has_gt else '—'}</div>
                <span class="mini-tile-sub">{gt_sub}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)
    p1, p2 = st.columns(2, gap="medium")
    with p1:
        st.plotly_chart(
            _plot_satellite_with_contours(result, show_gt=show_gt),
            width="stretch",
        )
    with p2:
        st.plotly_chart(
            _plot_mbmp_heatmap(result),
            width="stretch",
        )


def _render_verified_mode() -> None:
    scenes = get_verified_scenes()
    if not scenes:
        st.error(
            "No prepared benchmark scenes found in `demo_samples/manifest.json`. "
            "Run `services/prepare_demo_samples.py` first."
        )
        return

    labels = {
        s["slug"]: (
            f"{s['country']} ({s['location_name']}) — {s['tile_date'][:10]} • "
            f"{'Expert Plume (' + str(round(s['ch4_fluxrate'])) + ' kg/h)' if s['isplume'] else 'Expert No-Plume'}"
        )
        for s in scenes
    }

    c1, c2 = st.columns([3.5, 1.2], gap="medium")
    with c1:
        selected_slug = st.selectbox(
            "Select Benchmark Test Scene (UNEP-IMEO/MARS-S2L Test Split)",
            options=[s["slug"] for s in scenes],
            format_func=lambda k: labels[k],
            key="methane_verified_scene",
        )
    with c2:
        st.write("")
        run_btn = st.button("🧪 Run MARS-S2L", width="stretch", key="methane_verified_run")

    scene = next(s for s in scenes if s["slug"] == selected_slug)
    st.caption(
        f"Real location: **{scene['country']} — {scene['location_name']}** "
        f"({scene['lat']:.4f}, {scene['lon']:.4f}) • Satellite: `{scene['satellite']}` • "
        f"Wind: `U={scene['wind_u']:.2f} m/s, V={scene['wind_v']:.2f} m/s` • Clear: `{scene['percentage_clear']:.1f}%`"
    )

    if run_btn:
        with st.spinner(f"Running MARS-S2L inference on {scene['country']} ({scene['location_name']})..."):
            try:
                res = run_methane_inference(
                    current_path=ROOT_DIR / scene["current_tif"],
                    background_path=ROOT_DIR / scene["background_tif"],
                    cloudmask_path=ROOT_DIR / scene["cloudmask_tif"],
                    wind_u=scene["wind_u"],
                    wind_v=scene["wind_v"],
                    ground_truth_path=ROOT_DIR / scene["ground_truth_tif"],
                )
                st.session_state["methane_verified_res"] = {
                    "ok": True,
                    "slug": selected_slug,
                    "label": f"{scene['country']} ({scene['location_name']}, {scene['tile_date'][:10]})",
                    "data": res,
                }
            except (MethaneValidationError, MethaneInferenceError, Exception) as exc:
                st.session_state["methane_verified_res"] = {
                    "ok": False,
                    "slug": selected_slug,
                    "error": str(exc),
                }

    state = st.session_state.get("methane_verified_res")
    if state is None or state.get("slug") != selected_slug:
        st.info("Click **Run MARS-S2L** to execute official model inference on this verified test scene.")
        return
    if not state["ok"]:
        st.error(state["error"])
        return

    _render_result_screen(state["data"], state["label"], toggle_key="gt_toggle_verified")


def _save_uploaded_to_dir(uploaded_file, target_dir: Path) -> Path:
    safe_name = Path(uploaded_file.name).name
    dest = target_dir / safe_name
    dest.write_bytes(uploaded_file.getvalue())
    return dest


def _render_upload_mode() -> None:
    st.markdown(
        """
        <div class="sub-info-card" style="margin-bottom:12px;">
            <b>Required GeoTIFF Inputs (MARS-S2L Official Specification):</b><br>
            1. <b>Current Sentinel-2 Image</b> (<code>.tif/.tiff</code>, 6 bands: <code>B02, B03, B04, B08, B11, B12</code> in TOA×10000, valid CRS)<br>
            2. <b>Background Sentinel-2 Image</b> (<code>.tif/.tiff</code>, matching 6 bands, size, and CRS)<br>
            3. <b>Cloud Mask</b> (<code>.tif/.tiff</code>, 1 band: <code>0 = clear</code>, <code>&ge;1 = cloud/shadow</code>, matching size &amp; CRS)<br>
            4. <b>10m Wind Vector</b> (<code>wind_u</code>, <code>wind_v</code> in m/s) • <i>Stage-ready sample GeoTIFFs are in <code>demo_samples/</code></i>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    u1, u2 = st.columns(2, gap="medium")
    with u1:
        up_cur = st.file_uploader(
            "Current Image (GeoTIFF, 6 bands)",
            key="up_methane_cur",
        )
        up_cm = st.file_uploader(
            "Cloud Mask (GeoTIFF, 1 band: 0=clear)",
            key="up_methane_cm",
        )
    with u2:
        up_bg = st.file_uploader(
            "Background Image (GeoTIFF, 6 bands)",
            key="up_methane_bg",
        )
        up_gt = st.file_uploader(
            "Ground-Truth Plume Mask (Optional GeoTIFF, 1 band)",
            key="up_methane_gt",
        )

    w1, w2, w3 = st.columns([1.2, 1.2, 1.2], gap="medium")
    with w1:
        wind_u = st.number_input("Wind U (Eastward, m/s)", value=0.0, step=0.5, format="%.3f", key="up_wind_u")
    with w2:
        wind_v = st.number_input("Wind V (Northward, m/s)", value=0.0, step=0.5, format="%.3f", key="up_wind_v")
    with w3:
        st.write("")
        run_up = st.button("📤 Validate & Run MARS-S2L", width="stretch", key="methane_upload_run")

    if run_up:
        if up_cur is None or up_bg is None or up_cm is None:
            st.error("Please upload all 3 required files: Current image, Background image, and Cloud mask.")
            return

        with st.spinner("Validating GeoTIFF bands/size/CRS and running MARS-S2L..."):
            tmp_dir = Path(tempfile.mkdtemp(prefix="vayunetra_upload_"))
            cur_p = _save_uploaded_to_dir(up_cur, tmp_dir)
            bg_p = _save_uploaded_to_dir(up_bg, tmp_dir)
            cm_p = _save_uploaded_to_dir(up_cm, tmp_dir)
            gt_p = _save_uploaded_to_dir(up_gt, tmp_dir) if up_gt is not None else None
            try:
                res = run_methane_inference(
                    current_path=cur_p,
                    background_path=bg_p,
                    cloudmask_path=cm_p,
                    wind_u=float(wind_u),
                    wind_v=float(wind_v),
                    ground_truth_path=gt_p,
                )
                st.session_state["methane_upload_res"] = {
                    "ok": True,
                    "label": f"Uploaded Scene ({cur_p.name})",
                    "data": res,
                }
            except (MethaneValidationError, MethaneInferenceError, Exception) as exc:
                st.session_state["methane_upload_res"] = {
                    "ok": False,
                    "error": str(exc),
                }

    state = st.session_state.get("methane_upload_res")
    if state is None:
        return
    if not state["ok"]:
        st.error(f"Validation / Inference Error: {state['error']}")
        return

    _render_result_screen(state["data"], state["label"], toggle_key="gt_toggle_upload")


def _render_recent_mode() -> None:
    st.caption(
        "Fetches the latest clear Sentinel-2 Level-1C pass (`COPERNICUS/S2_HARMONIZED`), "
        "an aligned earlier clear background pass (`marss2l.BackgroundImageSelector`), "
        "a `cloudsen12` cloud mask, and 10m wind, then runs `run_methane_inference()`. "
        "Historical satellite archive — never live."
    )

    site_options = list(RECENT_SCAN_SITES.keys()) + ["Custom Coordinates (Lat / Lon)"]
    c1, c2, c3, c4 = st.columns([2.2, 1.0, 1.0, 1.3], gap="medium")
    with c1:
        site_choice = st.selectbox("Target Monitoring Site", options=site_options, key="rec_site")
    with c2:
        lookback_days = st.selectbox(
            "Lookback",
            options=[30, 60, 90, 180],
            index=2,
            format_func=lambda d: f"{d} days",
            key="rec_lookback",
        )
    with c3:
        max_cloud_pct = st.slider(
            "Max Cloud (%)",
            min_value=5,
            max_value=50,
            value=25,
            step=5,
            key="rec_cloud",
        )
    with c4:
        st.write("")
        run_rec = st.button("🛰️ Scan Recent S2 L1C", width="stretch", key="methane_recent_run")

    if site_choice == "Custom Coordinates (Lat / Lon)":
        cc1, cc2, cc3 = st.columns([1.8, 1.0, 1.0], gap="medium")
        with cc1:
            site_label = st.text_input("Site Label", value="Custom Target", key="rec_custom_name")
        with cc2:
            lat = st.number_input("Latitude", value=13.0772, format="%.5f", key="rec_custom_lat")
        with cc3:
            lon = st.number_input("Longitude", value=77.7375, format="%.5f", key="rec_custom_lon")
    else:
        site_label = site_choice
        lat, lon = RECENT_SCAN_SITES[site_choice]
        st.caption(f"Center coordinates: `{lat:.4f}, {lon:.4f}` (2 km × 2 km Sentinel-2 10m ROI)")

    if run_rec:
        with st.spinner(
            f"Querying Sentinel-2 L1C (`COPERNICUS/S2_HARMONIZED`), background pass, cloud mask & wind for {site_label}..."
        ):
            try:
                res = run_recent_methane_scan(
                    site_name=site_label,
                    lat=float(lat),
                    lon=float(lon),
                    lookback_days=int(lookback_days),
                    max_cloud_pct=int(max_cloud_pct),
                    use_cache=True,
                )
                st.session_state["methane_recent_res"] = {
                    "ok": True,
                    "params": (site_label, round(float(lat), 5), round(float(lon), 5), int(lookback_days), int(max_cloud_pct)),
                    "data": res,
                }
            except (MethaneRecentScanError, MethaneValidationError, MethaneInferenceError, Exception) as exc:
                st.session_state["methane_recent_res"] = {
                    "ok": False,
                    "params": (site_label, round(float(lat), 5), round(float(lon), 5), int(lookback_days), int(max_cloud_pct)),
                    "error": str(exc),
                }

    state = st.session_state.get("methane_recent_res")
    cur_params = (site_label, round(float(lat), 5), round(float(lon), 5), int(lookback_days), int(max_cloud_pct))
    if state is None or state.get("params") != cur_params:
        st.info(
            "Select a Bengaluru site or custom coordinates and click **Scan Recent S2 L1C** "
            "to fetch the latest clear pass from Google Earth Engine and run MARS-S2L."
        )
        return
    if not state["ok"]:
        st.error(f"Recent Scan could not complete: {state['error']}")
        return

    res = state["data"]
    rmeta = res["recent_scan_meta"]
    st.markdown(
        f"""
        <div class="sub-info-card" style="margin-bottom:12px;">
            <b>Acquisition Date:</b> {rmeta['acquisition_ist']} (<code>{rmeta['acquisition_utc'][:19]}Z</code>) •
            <b>Image Age:</b> {rmeta['image_age']} (Archive Pass — Not Live)<br>
            <b>Target Scene:</b> <code>{rmeta['target_tile']}</code> ({rmeta['percentage_clear']:.1f}% clear) •
            <b>Background Pass:</b> {rmeta['background_date_utc']} (<code>{rmeta['background_tile']}</code>)<br>
            <b>10m Wind:</b> <code>U={rmeta['wind_u']:.2f} m/s, V={rmeta['wind_v']:.2f} m/s</code> ({rmeta['wind_source']})
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_result_screen(
        res,
        f"{rmeta['site_name']} — Acquired {rmeta['acquisition_ist']} ({rmeta['image_age']})",
        toggle_key="gt_toggle_recent",
    )


def render_methane_tab() -> None:
    """Render the Methane Detection tab with Verified, Upload, and Recent modes."""
    st.markdown(
        """
        <div class="section-strip">
            <div class="section-heading">Methane Plume Detection (UNEP IMEO MARS-S2L)</div>
            <div class="pill-row">
                <span class="bento-chip">Model: MARSS2L_20250326 (UnetOriginal)</span>
                <span class="bento-chip">CC BY-NC-SA 4.0</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Detection Mode",
        options=["Verified", "Upload", "Recent"],
        horizontal=True,
        key="methane_mode_radio",
    )

    if mode == "Verified":
        _render_verified_mode()
    elif mode == "Upload":
        _render_upload_mode()
    else:
        _render_recent_mode()
