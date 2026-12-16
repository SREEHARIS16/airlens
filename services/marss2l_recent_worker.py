"""Isolated worker script run inside .venv_marss2l to prepare Sentinel-2 L1C Recent Scan GeoTIFFs."""

from __future__ import annotations

import argparse
import json
import os
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import ee
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

from marss2l.mars_sentinel2 import query_images
from marss2l.mars_sentinel2.background import BackgroundImageSelector
from marss2l.mars_sentinel2.ee import ee_initialize
from marss2l.mars_sentinel2.location_image import Location, S2LLocationImage
from marss2l.mars_sentinel2.plume_detection_model import BANDS_S2L_MODEL_S2
from marss2l.mars_sentinel2.utils import align_images, get_channels_to_pred


def _write_geotiff(
    path: Path,
    arr: np.ndarray,
    crs: Any,
    transform: Any,
    dtype: str,
    descriptions: Optional[list[str]] = None,
) -> None:
    if arr.ndim == 2:
        data = arr[np.newaxis, ...]
    else:
        data = arr
    count, height, width = data.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype=dtype,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(data.astype(dtype))
        if descriptions:
            for idx, desc in enumerate(descriptions, start=1):
                dst.set_band_description(idx, desc)


def _fetch_era5_wind(lon: float, lat: float, acq_utc: datetime) -> Optional[Dict[str, Any]]:
    """Query ECMWF/ERA5_LAND/HOURLY wind at acquisition hour if available in GEE."""
    rounded = (acq_utc + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
    wind_id = rounded.strftime("%Y%m%dT%H")
    try:
        pt = ee.Geometry.Point([lon, lat])
        col = (
            ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
            .filter(ee.Filter.eq("system:index", wind_id))
            .select(["u_component_of_wind_10m", "v_component_of_wind_10m"])
        )
        if int(col.size().getInfo()) == 0:
            return None
        stats = col.first().reduceRegion(ee.Reducer.mean(), pt, 11132).getInfo()
        u = stats.get("u_component_of_wind_10m")
        v = stats.get("v_component_of_wind_10m")
        if u is None or v is None:
            return None
        if not (np.isfinite(float(u)) and np.isfinite(float(v))):
            return None
        return {
            "wind_u": float(u),
            "wind_v": float(v),
            "wind_source": f"ECMWF/ERA5_LAND/HOURLY ({wind_id})",
        }
    except Exception:
        return None


def prepare_recent_scan(
    site_name: str,
    lat: float,
    lon: float,
    gee_project: str,
    out_dir: Path,
    lookback_days: int = 90,
    max_cloud_pct: float = 20.0,
    margin_meters: float = 2000.0,
) -> Dict[str, Any]:
    """Fetch latest clear S2 L1C pass, optimal earlier background pass, cloud mask, and wind."""
    os.environ["EARTHENGINE_PROJECT"] = gee_project
    ee.Initialize(project=gee_project)
    ee_initialize(project=gee_project)

    location = Location.from_lon_lat(
        lon=lon,
        lat=lat,
        margin_meters=margin_meters,
        location_name=site_name,
        offshore=False,
    )

    now_utc = datetime.now(timezone.utc)
    start_utc = now_utc - timedelta(days=lookback_days)
    df = query_images.query_gee(
        location.geometry,
        date_start=start_utc,
        date_end=now_utc,
        producttype="S2",
        with_wind=False,
    )
    if df is None or len(df) == 0:
        raise RuntimeError(
            f"No Sentinel-2 L1C (COPERNICUS/S2_HARMONIZED) images found for {site_name} "
            f"in the last {lookback_days} days."
        )

    if "cloudcoverpercentage" in df.columns:
        clear_candidates = df[df["cloudcoverpercentage"] <= max_cloud_pct].copy()
        if len(clear_candidates) == 0:
            best_cc = float(df["cloudcoverpercentage"].min())
            raise RuntimeError(
                f"No Sentinel-2 L1C scenes within max cloud cover {max_cloud_pct:.0f}% "
                f"in the last {lookback_days} days (cleanest tile had {best_cc:.1f}% cloud). "
                "Increase Max Cloud Cover or Lookback Window."
            )
    else:
        clear_candidates = df.copy()

    clear_candidates = clear_candidates.sort_values("utcdatetime", ascending=False)

    selector = BackgroundImageSelector(
        method_bg_image="most_similar",
        margin_days_background=120,
        limit_images_most_similar=4,
        threshold_max_noclear=max(float(max_cloud_pct), 25.0),
    )

    target_img: Optional[S2LLocationImage] = None
    min_local_clear = max(100.0 - float(max_cloud_pct), 65.0)
    for _, row in clear_candidates.head(6).iterrows():
        cand = S2LLocationImage.from_gee_row(row, location=location)
        selector.download_image(cand)
        if cand.image is not None and cand.percentage_clear >= min_local_clear:
            target_img = cand
            break

    if target_img is None:
        raise RuntimeError(
            f"Found tile candidates for {site_name}, but cloudsen12 local cloud masking showed < "
            f"{min_local_clear:.0f}% clear pixels over the 2km target box. Try increasing Max Cloud Cover."
        )

    # Query earlier background candidates with with_wind=False (avoids scanning 40yr ERA5_LAND catalog)
    bg_start = target_img.tile_date - timedelta(days=120)
    bg_df = query_images.query_gee(
        location.geometry,
        date_start=bg_start,
        date_end=target_img.tile_date - timedelta(hours=1),
        producttype="S2",
        with_wind=False,
    )

    pool_bg: list[S2LLocationImage] = []
    if bg_df is not None and len(bg_df) > 0:
        if "cloudcoverpercentage" in bg_df.columns:
            bg_df = bg_df[bg_df["cloudcoverpercentage"] <= selector.full_product_threshold]
        bg_cands = [S2LLocationImage.from_gee_row(r, location=location) for _, r in bg_df.iterrows()]
        bg_cands = [
            c
            for c in bg_cands
            if not selector.filter_background_image(
                target_img,
                c,
                same_satellite=False,
                same_satellite_constellation=True,
                check_cloud=False,
            )
        ]
        bg_cands.sort(key=lambda c: abs(c.tile_date - target_img.tile_date))
        downloaded_bg: list[S2LLocationImage] = []
        n_clear = 0
        for cand in bg_cands[:10]:
            selector.download_image(cand)
            downloaded_bg.append(cand)
            if not selector.filter_background_image(
                target_img,
                cand,
                same_satellite=False,
                same_satellite_constellation=True,
            ):
                n_clear += 1
            if n_clear >= selector.limit_images_most_similar:
                break
        pool_bg = selector._filter_and_sort_background_images(
            target_img,
            downloaded_bg,
            same_satellite=False,
            same_satellite_constellation=True,
        )

    if not pool_bg:
        raise RuntimeError(
            f"Found target scene {target_img.tile}, but no clear Sentinel-2 background pass "
            "was available within 120 days."
        )

    ranked_bg = selector.background_images_most_similar_sorted(
        target_img,
        background_images=pool_bg,
        corregister=True,
    )
    if not ranked_bg:
        raise RuntimeError(
            f"Could not align any clear background pass for {target_img.tile}."
        )
    bg_img, similarity_diff = ranked_bg[0]

    # Align and sub-pixel coregister background onto exact current target grid
    curr_6 = get_channels_to_pred(
        target_img.image, target_img.band_names, BANDS_S2L_MODEL_S2
    )
    bg_6_raw = get_channels_to_pred(
        bg_img.image, bg_img.band_names, BANDS_S2L_MODEL_S2
    )
    bg_6_aligned = align_images(
        curr_6,
        bg_6_raw,
        corregister=True,
        rgb_bands=[2, 1, 0],  # B04, B03, B02 in BANDS_S2L_MODEL_S2
    )

    curr_vals = np.clip(np.nan_to_num(curr_6.values, nan=0.0), 0, 65535).astype(np.uint16)
    bg_vals = np.clip(np.nan_to_num(bg_6_aligned.values, nan=0.0), 0, 65535).astype(np.uint16)

    cm_gt = target_img.cloudmask.squeeze()
    if cm_gt.shape != curr_vals.shape[1:]:
        cm_dst = np.zeros(curr_vals.shape[1:], dtype=np.uint8)
        reproject(
            source=cm_gt.values.astype(np.uint8),
            destination=cm_dst,
            src_transform=cm_gt.transform,
            src_crs=cm_gt.crs,
            dst_transform=curr_6.transform,
            dst_crs=curr_6.crs,
            resampling=Resampling.nearest,
        )
        cm_vals = cm_dst
    else:
        cm_vals = cm_gt.values.astype(np.uint8)

    out_dir.mkdir(parents=True, exist_ok=True)
    cur_tif = out_dir / "current.tif"
    bg_tif = out_dir / "background.tif"
    cm_tif = out_dir / "cloudmask.tif"

    _write_geotiff(
        cur_tif,
        curr_vals,
        crs=curr_6.crs,
        transform=curr_6.transform,
        dtype="uint16",
        descriptions=list(BANDS_S2L_MODEL_S2),
    )
    _write_geotiff(
        bg_tif,
        bg_vals,
        crs=curr_6.crs,
        transform=curr_6.transform,
        dtype="uint16",
        descriptions=list(BANDS_S2L_MODEL_S2),
    )
    _write_geotiff(
        cm_tif,
        cm_vals,
        crs=curr_6.crs,
        transform=curr_6.transform,
        dtype="uint8",
        descriptions=["cloudmask_0_clear"],
    )

    era5 = _fetch_era5_wind(lon=lon, lat=lat, acq_utc=target_img.tile_date)

    meta = {
        "ok": True,
        "site_name": site_name,
        "lat": float(lat),
        "lon": float(lon),
        "dataset": "COPERNICUS/S2_HARMONIZED",
        "target_tile": str(target_img.tile),
        "target_satellite": str(target_img.satellite),
        "acquisition_utc": target_img.tile_date.astimezone(timezone.utc).isoformat(),
        "percentage_clear": float(target_img.percentage_clear),
        "background_tile": str(bg_img.tile),
        "background_utc": bg_img.tile_date.astimezone(timezone.utc).isoformat(),
        "background_similarity_diff": float(similarity_diff),
        "height": int(curr_vals.shape[1]),
        "width": int(curr_vals.shape[2]),
        "crs": str(curr_6.crs),
        "current_tif": str(cur_tif),
        "background_tif": str(bg_tif),
        "cloudmask_tif": str(cm_tif),
        "wind_u": None if era5 is None else era5["wind_u"],
        "wind_v": None if era5 is None else era5["wind_v"],
        "wind_source": None if era5 is None else era5["wind_source"],
    }
    (out_dir / "scan_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Sentinel-2 L1C Recent Scan GeoTIFFs.")
    parser.add_argument("--site-name", required=True)
    parser.add_argument("--lat", type=float, required=True)
    parser.add_argument("--lon", type=float, required=True)
    parser.add_argument("--gee-project", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--lookback-days", type=int, default=90)
    parser.add_argument("--max-cloud-pct", type=float, default=20.0)
    parser.add_argument("--margin-meters", type=float, default=2000.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        prepare_recent_scan(
            site_name=args.site_name,
            lat=args.lat,
            lon=args.lon,
            gee_project=args.gee_project,
            out_dir=out_dir,
            lookback_days=args.lookback_days,
            max_cloud_pct=args.max_cloud_pct,
            margin_meters=args.margin_meters,
        )
        return 0
    except Exception as exc:
        err_payload = {
            "ok": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        (out_dir / "scan_metadata.json").write_text(
            json.dumps(err_payload, indent=2), encoding="utf-8"
        )
        print(str(exc), file=sys.stderr if hasattr(__builtins__, "sys") else None)
        return 1


if __name__ == "__main__":
    import sys
    raise SystemExit(main())
