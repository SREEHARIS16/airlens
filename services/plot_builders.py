"""Shared Plotly JSON builders for Gases and Methane tabs (HTML/CSS frontend)."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from services.earth_engine import SATELLITE_PRESETS

ESRI_WORLD_IMAGERY_TILES = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
ESRI_REFERENCE_PLACES_TILES = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"
)

GALICIA_HEAT_HEX = [
    "#6d28d9",
    "#2563eb",
    "#06b6d4",
    "#22c55e",
    "#facc15",
    "#f97316",
    "#ef4444",
]


def _hex_to_rgb(hex_color: str) -> list:
    h = hex_color.lstrip("#")
    return [int(h[i : i + 2], 16) for i in (0, 2, 4)]


GALICIA_STOPS = np.array([_hex_to_rgb(c) for c in GALICIA_HEAT_HEX], dtype=np.float32)


def _fig_to_dict(fig: go.Figure) -> Dict[str, Any]:
    return json.loads(fig.to_json())


def _circle_ring_coords(lat: float, lon: float, radius_km: float, n_pts: int = 48):
    lats, lons = [], []
    dlat = radius_km / 111.32
    dlon = radius_km / (111.32 * max(0.1, math.cos(math.radians(lat))))
    for i in range(n_pts + 1):
        ang = 2.0 * math.pi * (i / n_pts)
        lats.append(lat + dlat * math.sin(ang))
        lons.append(lon + dlon * math.cos(ang))
    return lats, lons


def _square_box_coords(lat: float, lon: float, width_km: float = 2.0):
    half_km = width_km / 2.0
    dlat = half_km / 111.32
    dlon = half_km / (111.32 * max(0.1, math.cos(math.radians(lat))))
    return (
        [lat + dlat, lat + dlat, lat - dlat, lat - dlat, lat + dlat],
        [lon - dlon, lon + dlon, lon + dlon, lon - dlon, lon - dlon],
    )


def _feather_s5p_overlay_uri(
    png_path: Path,
    bbox: list,
    center_lat: float,
    center_lon: float,
    radius_km: float,
    palette: Optional[list] = None,
) -> str:
    """Convert gridded GEE Sentinel-5P PNG into a KDE-smoothed transparent spectral heatmap.

    Inverts the source GEE palette back to a [0, 1] scalar field, applies Gaussian smoothing
    so discrete satellite pixels blend into organic contour plumes, re-colors with the spectral
    purple->blue->cyan->green->yellow->orange->red gradient, and leaves clean-air background transparent.
    """
    if not png_path.exists():
        return ""
    try:
        arr_rgb = np.asarray(Image.open(png_path).convert("RGB"), dtype=np.float32)
        arr_raw = np.asarray(Image.open(png_path).convert("RGBA"), dtype=np.float32)
    except Exception:
        b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    h, w, _ = arr_rgb.shape
    src_pal_hex = palette or ["#0d1424", "#1d4ed8", "#06b6d4", "#eab308", "#f97316", "#dc2626"]
    pal = np.array([_hex_to_rgb(c) for c in src_pal_hex], dtype=np.float32)
    n_seg = max(1, len(pal) - 1)
    flat = arr_rgb.reshape(-1, 3)

    best_dist2 = np.full(flat.shape[0], 1e12, dtype=np.float32)
    best_s = np.zeros(flat.shape[0], dtype=np.float32)
    for i in range(n_seg):
        p0, p1 = pal[i], pal[min(i + 1, len(pal) - 1)]
        d = p1 - p0
        dd = float(np.dot(d, d))
        if dd < 1e-6:
            continue
        u = np.clip(np.dot(flat - p0, d) / dd, 0.0, 1.0)
        proj = p0 + u[:, None] * d[None, :]
        dist2 = np.sum((flat - proj) ** 2, axis=1)
        m = dist2 < best_dist2
        best_dist2[m] = dist2[m]
        best_s[m] = (i + u[m]) / n_seg

    # Gentle organic radial falloff + adaptive blur matching circle pixel size
    west, south, east, north = [float(x) for x in bbox]
    xs = np.linspace(west, east, w, dtype=np.float32)
    ys = np.linspace(north, south, h, dtype=np.float32)
    lon_grid, lat_grid = np.meshgrid(xs, ys)
    cos_lat = max(0.1, math.cos(math.radians(center_lat)))
    dx_km = (lon_grid - float(center_lon)) * (111.32 * cos_lat)
    dy_km = (lat_grid - float(center_lat)) * 111.32
    dist_km = np.hypot(dx_km, dy_km)

    r_km = max(1.0, float(radius_km))
    half_span_km = max(r_km, ((north - south) * 111.32) * 0.5)
    blur_r = max(6, min(16, int(round(w * (r_km / half_span_km) * 0.036))))

    raw_alpha = arr_raw[:, :, 3] / 255.0
    s_field = np.clip(best_s.reshape(h, w), 0.0, 1.0) * raw_alpha
    s_img = Image.fromarray(np.clip(np.round(s_field * 255.0), 0, 255).astype(np.uint8), mode="L")
    s_smooth = np.asarray(s_img.filter(ImageFilter.GaussianBlur(radius=blur_r)), dtype=np.float32) / 255.0

    # Keep full color intensity out to ~92% of the ROI circle and feather smoothly across the perimeter
    t_rad = np.clip((r_km * 1.03 - dist_km) / (0.12 * r_km), 0.0, 1.0)
    radial_alpha = t_rad * t_rad * (3.0 - 2.0 * t_rad)

    # Mask smoothly where valid satellite pixels exist
    a_img = Image.fromarray(np.clip(np.round(raw_alpha * 255.0), 0, 255).astype(np.uint8), mode="L")
    valid_smooth = np.asarray(a_img.filter(ImageFilter.GaussianBlur(radius=max(3, blur_r // 2))), dtype=np.float32) / 255.0

    # Remap to Galicia spectral rainbow (purple -> blue -> cyan -> green -> yellow -> orange -> red)
    pos = np.clip(s_smooth, 0.0, 1.0) * (len(GALICIA_STOPS) - 1)
    idx0 = np.clip(np.floor(pos).astype(np.int32), 0, len(GALICIA_STOPS) - 2)
    frac = (pos - idx0)[..., None]
    out_rgb = (1.0 - frac) * GALICIA_STOPS[idx0] + frac * GALICIA_STOPS[idx0 + 1]

    # Map ALL valid pixels inside the circle (0.42 violet/blue baseline up to 0.84 red hotspot)
    alpha = (0.42 + 0.42 * (np.clip(s_smooth, 0.0, 1.0) ** 0.75)) * radial_alpha * valid_smooth

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_s5p_satellite_map_fig(
    data: Dict[str, Any],
    scan_box_km: Optional[float] = None,
    downwind_cone: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build satellite-backed Sentinel-5P concentration map with KDE plume glow & hotspot pulse."""
    west, south, east, north = data["bbox"]
    png_path = Path(data["map_image_path"])
    radius_km = float(data.get("radius_km", 25.0))
    center_lat = float(data["center_lat"])
    center_lon = float(data["center_lon"])
    img_uri = _feather_s5p_overlay_uri(
        png_path,
        data["bbox"],
        center_lat,
        center_lon,
        radius_km,
        palette=data.get("palette"),
    )

    pins_lat = [v[0] for v in SATELLITE_PRESETS.values()]
    pins_lon = [v[1] for v in SATELLITE_PRESETS.values()]
    pins_txt = [k.replace(" (Citywide)", "") for k in SATELLITE_PRESETS.keys()]

    fig_map = go.Figure()
    colorscale = [[i / (len(GALICIA_HEAT_HEX) - 1), c] for i, c in enumerate(GALICIA_HEAT_HEX)]
    fig_map.add_trace(
        go.Scattermap(
            lat=[center_lat],
            lon=[center_lon],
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
                    thickness=11,
                    len=0.82,
                    x=1.02,
                ),
            ),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    c_lats, c_lons = _circle_ring_coords(center_lat, center_lon, radius_km, n_pts=72)
    fig_map.add_trace(
        go.Scattermap(
            lat=c_lats,
            lon=c_lons,
            mode="lines",
            line=dict(width=1.8, color="rgba(255, 255, 255, 0.58)"),
            name=f"ROI ({radius_km:.0f} km)",
            hoverinfo="skip",
            meta="roi_ring",
        )
    )

    # Pulsing hotspot beacon at spatial peak (or target center)
    pulse_lat = float(data["peak_lat"]) if data.get("peak_lat") is not None else center_lat
    pulse_lon = float(data["peak_lon"]) if data.get("peak_lon") is not None else center_lon
    pulse_rgb = "239, 68, 68" if data.get("is_elevated") else "250, 204, 21"
    fig_map.add_trace(
        go.Scattermap(
            lat=[pulse_lat],
            lon=[pulse_lon],
            mode="markers",
            marker=dict(size=22, color=f"rgba({pulse_rgb}, 0.45)"),
            hoverinfo="skip",
            showlegend=False,
            meta="peak_pulse",
        )
    )

    if scan_box_km is not None:
        if downwind_cone and downwind_cone.get("available"):
            fig_map.add_trace(
                go.Scattermap(
                    lat=downwind_cone["cone_lats"],
                    lon=downwind_cone["cone_lons"],
                    mode="lines",
                    fill="toself",
                    fillcolor="rgba(251, 146, 60, 0.24)",
                    line=dict(width=1.8, color="#fb923c"),
                    name=f"Drift Cone ({downwind_cone['hours_ahead']:.0f}h • {downwind_cone['wind_speed_kmh']} km/h → {downwind_cone['toward_compass']})",
                    hoverinfo="skip",
                )
            )
            fig_map.add_trace(
                go.Scattermap(
                    lat=downwind_cone["centerline_lats"],
                    lon=downwind_cone["centerline_lons"],
                    mode="lines",
                    line=dict(width=2.2, color="#fdba74"),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        b_lats, b_lons = _square_box_coords(
            center_lat, center_lon, width_km=float(scan_box_km)
        )
        fig_map.add_trace(
            go.Scattermap(
                lat=b_lats,
                lon=b_lons,
                mode="lines",
                line=dict(width=3, color="#ef4444"),
                name=f"MARS-S2L {scan_box_km:.0f}×{scan_box_km:.0f} km Scan",
                hoverinfo="skip",
            )
        )
        fig_map.add_trace(
            go.Scattermap(
                lat=[center_lat],
                lon=[center_lon],
                mode="markers+text",
                marker=dict(size=11, color="#ef4444"),
                text=[str(data.get("preset_name", "Target"))],
                textposition="top center",
                textfont=dict(size=10.5, color="#ffffff"),
                name="Target Site",
                hovertemplate=(
                    f"<b>{data.get('preset_name', 'Target')}</b><br>"
                    "MARS-S2L 2 km × 2 km ROI<br>"
                    "Lat: %{lat:.4f}, Lon: %{lon:.4f}<extra></extra>"
                ),
            )
        )
    else:
        if "Custom" in str(data.get("preset_name", "")):
            fig_map.add_trace(
                go.Scattermap(
                    lat=[center_lat],
                    lon=[center_lon],
                    mode="markers",
                    marker=dict(size=10, color="#ffffff"),
                    name="Custom Center",
                    hovertemplate=(
                        f"<b>Custom Circle Center ({radius_km:.0f} km)</b><br>"
                        "Lat: %{lat:.4f}, Lon: %{lon:.4f}<extra></extra>"
                    ),
                )
            )
        fig_map.add_trace(
            go.Scattermap(
                lat=pins_lat,
                lon=pins_lon,
                mode="markers+text",
                marker=dict(size=9, color="#ffffff"),
                text=pins_txt,
                textposition="top center",
                textfont=dict(size=10.5, color="#ffffff"),
                name="Zones",
                hovertemplate="<b>%{text}</b><br>Lat: %{lat:.4f}, Lon: %{lon:.4f}<extra></extra>",
            )
        )

    if data.get("peak_lat") is not None and data.get("peak_lon") is not None:
        max_v = data.get("map_max_val")
        max_str = f"{max_v:.3e}" if data["unit"] != "ppb" else f"{max_v:.1f}"
        fig_map.add_trace(
            go.Scattermap(
                lat=[data["peak_lat"]],
                lon=[data["peak_lon"]],
                mode="markers+text",
                marker=dict(size=13, color="#facc15"),
                text=[f"Peak ({max_str})"],
                textposition="bottom center",
                textfont=dict(size=10.5, color="#fef08a"),
                name="30d Spatial Peak",
                hovertemplate=(
                    f"<b>30-Day Spatial Peak ({data['gas']})</b><br>"
                    f"Value: {max_str} {data['unit']}<br>"
                    "Lat: %{lat:.4f}, Lon: %{lon:.4f}<extra></extra>"
                ),
            )
        )

    layers = [
        {
            "sourcetype": "raster",
            "source": [ESRI_WORLD_IMAGERY_TILES],
            "below": "traces",
        },
        {
            "sourcetype": "raster",
            "source": [ESRI_REFERENCE_PLACES_TILES],
            "below": "traces",
        },
    ]
    overlay_layer = None
    if img_uri:
        overlay_layer = {
            "sourcetype": "image",
            "source": img_uri,
            "coordinates": [
                [west, north],
                [east, north],
                [east, south],
                [west, south],
            ],
            "opacity": 0.94,
            "below": "traces",
        }
        layers.append(overlay_layer)

    zoom = max(8.5, min(13.2, 11.2 - math.log2(max(2.0, radius_km) / 10.0)))
    fig_map.update_layout(
        map=dict(
            style="white-bg",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=zoom,
            layers=layers,
        ),
        meta={
            "radar": {
                "center_lat": center_lat,
                "center_lon": center_lon,
                "radius_km": radius_km,
                "pulse_rgb": pulse_rgb,
                "overlay_layer": overlay_layer,
            }
        },
        margin=dict(l=0, r=78, t=28, b=0),
        height=405,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            font=dict(size=10.5, color="#374151"),
        ),
    )
    return _fig_to_dict(fig_map)


def build_cooling_sites_map_fig(cooling_res: Dict[str, Any]) -> Dict[str, Any]:
    """Build satellite + Area Comfort Score zone grid + blue Cooling Site candidate pins."""
    sites = cooling_res.get("sites") or []
    zones = cooling_res.get("comfort_zones") or []
    default_zid = cooling_res.get("default_zone_id")

    layers = [
        {
            "sourcetype": "raster",
            "source": [ESRI_WORLD_IMAGERY_TILES],
            "below": "traces",
        },
        {
            "sourcetype": "raster",
            "source": [ESRI_REFERENCE_PLACES_TILES],
            "below": "traces",
        },
    ]

    fig = go.Figure()

    if zones:
        features = [
            {
                "type": "Feature",
                "id": z["zone_id"],
                "properties": {"zone_id": z["zone_id"], "title": z["title"]},
                "geometry": {"type": "Polygon", "coordinates": [z["ring"]]},
            }
            for z in zones
        ]
        geojson_fc = {"type": "FeatureCollection", "features": features}

        scored = [z for z in zones if z.get("comfort_score") is not None]
        missing = [z for z in zones if z.get("comfort_score") is None]

        if scored:
            scored_hovers = [
                (
                    f"<b>{z['title']}</b><br>"
                    f"Area Comfort Score: <b>{z['comfort_score']} / 100 ({z['category']})</b><br>"
                    f"Heat (50%): {z['components']['heat']['score']} • "
                    f"Air (30%): {z['components']['air']['score']} • "
                    f"Gases (20%): {z['components']['gases']['score']}<br>"
                    f"Nearby Cooling Sites: {z.get('nearby_count', 0)} (Click to inspect)"
                )
                for z in scored
            ]
            fig.add_trace(
                go.Choroplethmap(
                    geojson=geojson_fc,
                    locations=[z["zone_id"] for z in scored],
                    z=[float(z["comfort_score"]) for z in scored],
                    zmin=0,
                    zmax=100,
                    colorscale=[
                        [0.0, "#dc2626"],
                        [0.35, "#f97316"],
                        [0.58, "#facc15"],
                        [0.75, "#4ade80"],
                        [1.0, "#10b981"],
                    ],
                    marker=dict(
                        opacity=0.46,
                        line=dict(width=1.4, color="rgba(255,255,255,0.78)"),
                    ),
                    colorbar=dict(title="Comfort", thickness=10, len=0.72, x=1.01),
                    customdata=[z["zone_id"] for z in scored],
                    hovertext=scored_hovers,
                    hoverinfo="text",
                    name="Comfort Zones",
                )
            )

        if missing:
            missing_hovers = [
                (
                    f"<b>{z['title']}</b><br>"
                    f"Area Comfort Score: <b>N/A</b><br>"
                    f"{z.get('status_note', 'Missing required data component')}<br>"
                    f"(Click zone to see breakdown)"
                )
                for z in missing
            ]
            fig.add_trace(
                go.Choroplethmap(
                    geojson=geojson_fc,
                    locations=[z["zone_id"] for z in missing],
                    z=[0.0 for _ in missing],
                    zmin=0,
                    zmax=1,
                    colorscale=[[0.0, "#64748b"], [1.0, "#64748b"]],
                    showscale=False,
                    marker=dict(
                        opacity=0.42,
                        line=dict(width=1.3, color="rgba(255,255,255,0.7)"),
                    ),
                    customdata=[z["zone_id"] for z in missing],
                    hovertext=missing_hovers,
                    hoverinfo="text",
                    name="Incomplete Data Zones",
                )
            )

        sel_zone = next((z for z in zones if z["zone_id"] == default_zid), zones[0])
        sel_lons = [pt[0] for pt in sel_zone["ring"]]
        sel_lats = [pt[1] for pt in sel_zone["ring"]]
        fig.add_trace(
            go.Scattermap(
                lat=sel_lats,
                lon=sel_lons,
                mode="lines",
                line=dict(color="#0f172a", width=3.5),
                hoverinfo="skip",
                showlegend=False,
                name="__selected_zone_border__",
            )
        )

    if sites:
        lats = [s["lat"] for s in sites]
        lons = [s["lon"] for s in sites]
        texts = [f"#{s['rank']}" for s in sites]
        hovers = [
            (
                f"<b>Cooling Site #{s['rank']} — {s['label']}</b><br>"
                f"{s.get('nearest_locality', 'Bengaluru')} • Score: {s['score_pct']:.1f}%<br>"
                f"Heat {s['mean_lst_c']:.1f}°C • Pop {int(s['pop_500m']):,} • Area {s['area_ha']:.2f} ha"
            )
            for s in sites
        ]
        # Crisp white ring halo + solid blue cooling pin (matches interactive cooling markers)
        fig.add_trace(
            go.Scattermap(
                lat=lats,
                lon=lons,
                mode="markers",
                marker=dict(size=23, color="#ffffff", opacity=0.95),
                hoverinfo="skip",
                showlegend=False,
                name="Pin Halo",
            )
        )
        fig.add_trace(
            go.Scattermap(
                lat=lats,
                lon=lons,
                mode="markers+text",
                marker=dict(size=17, color="#0284c7", opacity=1.0),
                text=texts,
                textposition="top center",
                textfont=dict(size=11, color="#ffffff"),
                customdata=[s["rank"] for s in sites],
                hovertext=hovers,
                hoverinfo="text",
                name="Cooling Candidate Sites",
            )
        )
    elif not zones:
        fig.add_trace(
            go.Scattermap(
                lat=[float(cooling_res.get("center_lat", 12.9716))],
                lon=[float(cooling_res.get("center_lon", 77.5946))],
                mode="markers",
                marker=dict(size=10, color="#16a34a"),
                name="ROI Center",
            )
        )

    fig.update_layout(
        map=dict(
            style="white-bg",
            center=dict(
                lat=float(cooling_res.get("center_lat", 12.9716)),
                lon=float(cooling_res.get("center_lon", 77.5946)),
            ),
            zoom=10.65,
            layers=layers,
        ),
        margin=dict(l=0, r=56, t=10, b=0),
        height=540,
        showlegend=False,
    )
    return _fig_to_dict(fig)


def build_gas_figures_json(data: Dict[str, Any]) -> Dict[str, Any]:
    """Build 30-day Bengaluru satellite+S5P column map and 12-month MAD anomaly Plotly JSONs."""
    fig_map_dict = build_s5p_satellite_map_fig(data, scan_box_km=None)

    # 12-month trend + daily valid-pixel coverage bars
    df = pd.DataFrame(data["series"])
    df["date"] = pd.to_datetime(df["date"])
    unit = data["unit"]

    fig_ts = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.70, 0.30],
    )
    fig_ts.add_trace(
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
    fig_ts.add_trace(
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

    unusual = df[df["is_unusual"] == True]  # noqa: E712
    if not unusual.empty:
        fig_ts.add_trace(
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

    if data["gas"] == "SO2":
        fig_ts.add_hline(y=0.0, line_dash="dot", line_color="#94a3b8", row=1, col=1)

    bar_colors = [
        "#22c55e" if c >= 50 else ("#f59e0b" if c > 0 else "#e2e8f0")
        for c in df["coverage_pct"]
    ]
    fig_ts.add_trace(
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
    fig_ts.update_yaxes(title_text=unit, row=1, col=1, gridcolor="#F1F5F9", griddash="dot")
    fig_ts.update_yaxes(title_text="Valid %", range=[0, 105], row=2, col=1, gridcolor="#F1F5F9", griddash="dot")
    fig_ts.update_xaxes(showgrid=False, linecolor="#E5E7EB")
    fig_ts.update_layout(
        height=390,
        margin=dict(l=48, r=14, t=38, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0, font=dict(size=10.5)),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#4B5563", family="Inter, sans-serif"),
    )

    return {
        "fig_map": fig_map_dict,
        "fig_timeseries": _fig_to_dict(fig_ts),
    }


def build_methane_result_payload(result: Dict[str, Any], context_label: str) -> Dict[str, Any]:
    """Convert raw run_methane_inference() result into JSON-safe payload + Plotly charts."""
    arrays = result["arrays"]
    rgb = arrays["rgb"]
    mbmp = arrays["mbmp"]
    h, w = rgb.shape[:2]

    fig_sat = go.Figure()
    fig_sat.add_trace(go.Image(z=rgb))

    for i, contour in enumerate(result.get("pred_contours") or []):
        fig_sat.add_trace(
            go.Scatter(
                x=contour["x"],
                y=contour["y"],
                mode="lines",
                line=dict(color="#EF4444", width=2.5),
                name="Predicted Plume" if i == 0 else None,
                showlegend=(i == 0),
                hoverinfo="skip",
                meta="pred",
            )
        )

    if result.get("has_ground_truth"):
        for i, contour in enumerate(result.get("gt_contours") or []):
            fig_sat.add_trace(
                go.Scatter(
                    x=contour["x"],
                    y=contour["y"],
                    mode="lines",
                    line=dict(color="#10B981", width=2.2, dash="dot"),
                    name="Expert Ground Truth" if i == 0 else None,
                    showlegend=(i == 0),
                    hoverinfo="skip",
                    visible=True,
                    meta="gt",
                )
            )

    fig_sat.update_layout(
        title=dict(
            text="Satellite Image & Predicted Plume Outline (Red)",
            x=0.0,
            font=dict(size=14, color="#0F172A"),
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#334155", family="Plus Jakarta Sans, sans-serif"),
        height=400,
        margin=dict(l=12, r=12, t=54, b=12),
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

    fig_mbmp = go.Figure(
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
    fig_mbmp.update_layout(
        title=dict(
            text="Methane Enhancement Heatmap (MBMP B12/B11 Multi-Pass Ratio)",
            x=0.0,
            font=dict(size=14, color="#0F172A"),
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#334155", family="Plus Jakarta Sans, sans-serif"),
        height=400,
        margin=dict(l=12, r=12, t=54, b=12),
        xaxis=dict(range=[0, w], showticklabels=False, zeroline=False),
        yaxis=dict(
            range=[h, 0],
            scaleanchor="x",
            scaleratio=1,
            showticklabels=False,
            zeroline=False,
        ),
    )

    payload = {
        k: v
        for k, v in result.items()
        if k not in ("arrays",)
    }
    payload["context_label"] = context_label
    payload["fig_satellite"] = _fig_to_dict(fig_sat)
    payload["fig_mbmp"] = _fig_to_dict(fig_mbmp)
    return payload
