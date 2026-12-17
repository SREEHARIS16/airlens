"""Cooling Sites spatial pipeline using Google Earth Engine & OpenStreetMap.

Step 1: Landsat 8/9 C02 T1_L2 March-May Land Surface Temperature (ST_B10 -> °C).
Step 2 & Step 3 (Dynamic World filter, Overpass exclusion, WorldPop, ranking) build cleanly on top.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ee
import requests

from services.earth_engine import CACHE_DIR, init_earth_engine

UTC_TZ = timezone.utc
COOLING_CACHE_DIR = CACHE_DIR / "cooling"

DEFAULT_LAT = 12.9716
DEFAULT_LON = 77.5946
DEFAULT_RADIUS_M = 15000

LANDSAT_COLLECTIONS = ("LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2")
# Official USGS / GEE Landsat Collection 2 Level-2 ST_B10 scale & offset
ST_B10_MULT = 0.00341802
ST_B10_ADD_K = 149.0
KELVIN_OFFSET_C = 273.15
# Bits 0..5 of QA_PIXEL: Fill, Dilated Cloud, Cirrus, Cloud, Cloud Shadow, Snow
LANDSAT_QA_MASK_BITS = 63

HEAT_PALETTE = ["#1d4ed8", "#06b6d4", "#a3e635", "#fde047", "#f97316", "#dc2626"]

DYNAMICWORLD_COLLECTION = "GOOGLE/DYNAMICWORLD/V1"
DW_CLASS_MAP: Dict[str, int] = {
    "water": 0,
    "trees": 1,
    "grass": 2,
    "flooded_vegetation": 3,
    "crops": 4,
    "shrub_and_scrub": 5,
    "built": 6,
    "bare": 7,
    "snow_and_ice": 8,
}
# Candidate target classes: bare (7), grass (2), shrub_and_scrub (5)
DW_CANDIDATE_CLASSES = (
    DW_CLASS_MAP["grass"],
    DW_CLASS_MAP["shrub_and_scrub"],
    DW_CLASS_MAP["bare"],
)
DW_MIN_VALID_MONTHS = 8
DW_MIN_CANDIDATE_RATIO = 0.75


class CoolingPipelineError(RuntimeError):
    """Raised when Cooling Sites GEE or Overpass processing fails."""


def scale_st_b10_to_celsius(dn: float) -> float:
    """Apply official Landsat C2 L2 ST_B10 factors to convert DN to degrees Celsius."""
    return float(dn) * ST_B10_MULT + ST_B10_ADD_K - KELVIN_OFFSET_C


def _roi_and_bbox(lat: float, lon: float, radius_m: int) -> Tuple[ee.Geometry, Tuple[float, float, float, float]]:
    """Build circular GEE ROI and degree bounding box (west, south, east, north)."""
    half_km = float(radius_m) / 1000.0
    dlat = half_km / 111.32
    dlon = half_km / (111.32 * max(0.1, math.cos(math.radians(lat))))
    bbox = (lon - dlon, lat - dlat, lon + dlon, lat + dlat)
    roi = ee.Geometry.Point([lon, lat]).buffer(radius_m)
    return roi, bbox


def _mask_and_scale_landsat_st(img: ee.Image) -> ee.Image:
    """Mask clouds/shadows/fill via QA_PIXEL bits 0..5 and convert ST_B10 to Celsius."""
    qa = img.select("QA_PIXEL")
    clear_mask = qa.bitwiseAnd(LANDSAT_QA_MASK_BITS).eq(0)
    st_dn = img.select("ST_B10")
    lst_c = (
        st_dn.multiply(ST_B10_MULT)
        .add(ST_B10_ADD_K)
        .subtract(KELVIN_OFFSET_C)
        .rename("lst_c")
    )
    valid = clear_mask.And(st_dn.gt(0)).And(lst_c.gte(-10.0)).And(lst_c.lte(80.0))
    return lst_c.updateMask(valid)


def find_latest_march_may_window(
    roi: ee.Geometry,
    reference_year: Optional[int] = None,
) -> Tuple[int, int]:
    """Find the most recent year (March 1 - May 31) with Landsat 8/9 C02 T1_L2 imagery."""
    start_year = reference_year or datetime.now(UTC_TZ).year
    for year in range(start_year, start_year - 4, -1):
        start = f"{year}-03-01"
        end = f"{year}-06-01"
        l8 = ee.ImageCollection(LANDSAT_COLLECTIONS[0]).filterBounds(roi).filterDate(start, end)
        l9 = ee.ImageCollection(LANDSAT_COLLECTIONS[1]).filterBounds(roi).filterDate(start, end)
        merged = l8.merge(l9).filter(ee.Filter.lt("CLOUD_COVER", 85))
        count = int(merged.size().getInfo())
        if count > 0:
            return year, count
    raise CoolingPipelineError(
        "No Landsat 8/9 C02/T1_L2 March–May scenes found in the last 4 years for this region."
    )


def build_heat_map_image(roi: ee.Geometry, season_year: int) -> Tuple[ee.Image, int]:
    """Return cloud-masked median March–May LST image (°C, band 'lst_c') and scene count."""
    start = f"{season_year}-03-01"
    end = f"{season_year}-06-01"
    l8 = ee.ImageCollection(LANDSAT_COLLECTIONS[0]).filterBounds(roi).filterDate(start, end)
    l9 = ee.ImageCollection(LANDSAT_COLLECTIONS[1]).filterBounds(roi).filterDate(start, end)
    merged = l8.merge(l9).filter(ee.Filter.lt("CLOUD_COVER", 85))
    scene_count = int(merged.size().getInfo())
    if scene_count == 0:
        raise CoolingPipelineError(f"No Landsat 8/9 scenes available for March–May {season_year}.")
    composite = merged.map(_mask_and_scale_landsat_st).median().rename("lst_c").clip(roi)
    return composite, scene_count


def compute_heat_map(
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
    radius_m: int = DEFAULT_RADIUS_M,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Compute Step 1 Bengaluru March–May Landsat 8/9 Surface Temperature heat map & stats."""
    COOLING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = f"{lat:.4f}_{lon:.4f}_{radius_m}"
    meta_path = COOLING_CACHE_DIR / f"heatmap_{slug}.json"
    png_path = COOLING_CACHE_DIR / f"heatmap_{slug}.png"

    if not force_refresh and meta_path.exists() and png_path.exists():
        try:
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
            cached["heatmap_png_path"] = str(png_path)
            return cached
        except Exception:
            pass

    init_earth_engine()
    roi, bbox = _roi_and_bbox(lat, lon, radius_m)
    season_year, scene_count = find_latest_march_may_window(roi)
    heat_img, _ = build_heat_map_image(roi, season_year)

    # Compute temperature summary statistics + valid pixel coverage across ROI
    cov_band = heat_img.mask().unmask(0).rename("cov")
    reducer = (
        ee.Reducer.minMax()
        .combine(ee.Reducer.mean(), sharedInputs=True)
        .combine(ee.Reducer.percentile([10, 50, 90]), sharedInputs=True)
    )
    st_stats = heat_img.reduceRegion(
        reducer=reducer,
        geometry=roi,
        scale=100,
        bestEffort=True,
        maxPixels=5_000_000,
    ).getInfo()
    cov_stats = cov_band.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=roi,
        scale=100,
        bestEffort=True,
        maxPixels=5_000_000,
    ).getInfo()

    p10_c = st_stats.get("lst_c_p10")
    p90_c = st_stats.get("lst_c_p90")
    vis_min = float(p10_c) if p10_c is not None else 25.0
    vis_max = float(p90_c) if p90_c is not None and p90_c > vis_min else vis_min + 12.0

    west, south, east, north = bbox
    map_region = ee.Geometry.Rectangle([west, south, east, north])
    thumb_url = heat_img.getThumbURL(
        {
            "min": round(vis_min, 1),
            "max": round(vis_max, 1),
            "palette": HEAT_PALETTE,
            "dimensions": 720,
            "region": map_region,
            "format": "png",
        }
    )
    resp = requests.get(thumb_url, timeout=60)
    resp.raise_for_status()
    png_path.write_bytes(resp.content)

    result: Dict[str, Any] = {
        "ok": True,
        "center_lat": float(lat),
        "center_lon": float(lon),
        "radius_km": float(radius_m) / 1000.0,
        "bbox": [west, south, east, north],
        "collections": list(LANDSAT_COLLECTIONS),
        "band": "ST_B10",
        "season_year": int(season_year),
        "season_window": f"{season_year}-03-01 to {season_year}-05-31",
        "scene_count": int(scene_count),
        "scale_formula": "Celsius = ST_B10 * 0.00341802 + 149.0 - 273.15",
        "min_c": None if st_stats.get("lst_c_min") is None else round(float(st_stats["lst_c_min"]), 2),
        "p10_c": None if p10_c is None else round(float(p10_c), 2),
        "median_c": None if st_stats.get("lst_c_p50") is None else round(float(st_stats["lst_c_p50"]), 2),
        "mean_c": None if st_stats.get("lst_c_mean") is None else round(float(st_stats["lst_c_mean"]), 2),
        "p90_c": None if p90_c is None else round(float(p90_c), 2),
        "max_c": None if st_stats.get("lst_c_max") is None else round(float(st_stats["lst_c_max"]), 2),
        "valid_coverage_pct": round(float(cov_stats.get("cov") or 0.0) * 100.0, 2),
        "vis_min_c": round(vis_min, 1),
        "vis_max_c": round(vis_max, 1),
        "palette": HEAT_PALETTE,
        "heatmap_png_path": str(png_path),
        "fetched_at_utc": datetime.now(UTC_TZ).isoformat(),
    }
    meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def is_candidate_land_cover(
    monthly_labels: Sequence[Optional[int]],
    min_valid_months: int = DW_MIN_VALID_MONTHS,
    min_ratio: float = DW_MIN_CANDIDATE_RATIO,
) -> Tuple[bool, int, int, float]:
    """Pure rule: pixel must be bare/grass/shrub in >=75% of valid months with >=8 valid months."""
    valid_vals = [int(v) for v in monthly_labels if v is not None]
    valid_months = len(valid_vals)
    if valid_months == 0:
        return False, 0, 0, 0.0
    target_months = sum(1 for v in valid_vals if v in DW_CANDIDATE_CLASSES)
    ratio = float(target_months) / float(valid_months)
    ok = (valid_months >= min_valid_months) and (ratio >= min_ratio)
    return ok, valid_months, target_months, ratio


def build_land_cover_candidate_image(
    roi: ee.Geometry,
    end_utc: Optional[datetime] = None,
) -> Tuple[ee.Image, str, str, int]:
    """Build 12-month Dynamic World candidate mask (valid >= 8 months & bare/grass/shrub >= 75%)."""
    dw_all = ee.ImageCollection(DYNAMICWORLD_COLLECTION).filterBounds(roi).select("label")
    ref_end = end_utc or datetime.now(UTC_TZ)
    probe_start = (ref_end - timedelta(days=90)).strftime("%Y-%m-%d")
    probe_end = (ref_end + timedelta(days=2)).strftime("%Y-%m-%d")
    latest_ms = dw_all.filterDate(probe_start, probe_end).aggregate_max("system:time_start").getInfo()
    if latest_ms is None:
        raise CoolingPipelineError("No recent GOOGLE/DYNAMICWORLD/V1 scenes found for this region.")

    latest_dt = datetime.fromtimestamp(float(latest_ms) / 1000.0, tz=UTC_TZ)
    end_day = datetime(latest_dt.year, latest_dt.month, latest_dt.day, tzinfo=UTC_TZ) + timedelta(days=1)
    end_ee = ee.Date(end_day.strftime("%Y-%m-%d"))
    start_ee = end_ee.advance(-12, "month")
    start_str = start_ee.format("YYYY-MM-dd").getInfo()
    end_str = end_ee.format("YYYY-MM-dd").getInfo()

    total_scenes = int(dw_all.filterDate(start_ee, end_ee).size().getInfo())
    if total_scenes == 0:
        raise CoolingPipelineError("No Dynamic World scenes found in the last 12 months.")

    zero_img = ee.Image.constant([0, 0]).rename(["valid", "target"]).toFloat()

    def build_month(m_offset):
        m0 = start_ee.advance(m_offset, "month")
        m1 = m0.advance(1, "month")
        m_col = dw_all.filterDate(m0, m1)

        def when_non_empty():
            mode_lbl = m_col.mode()
            valid = mode_lbl.mask().unmask(0).rename("valid").toFloat()
            is_target = (
                mode_lbl.eq(DW_CLASS_MAP["grass"])
                .Or(mode_lbl.eq(DW_CLASS_MAP["shrub_and_scrub"]))
                .Or(mode_lbl.eq(DW_CLASS_MAP["bare"]))
                .unmask(0)
                .rename("target")
                .toFloat()
            )
            return valid.addBands(is_target)

        return ee.Image(ee.Algorithms.If(m_col.size().gt(0), when_non_empty(), zero_img))

    months_list = ee.List.sequence(0, 11)
    monthly_col = ee.ImageCollection.fromImages(months_list.map(build_month))
    summed = monthly_col.sum().clip(roi)

    valid_months = summed.select("valid").rename("valid_months")
    target_months = summed.select("target").rename("target_months")
    ratio = target_months.divide(valid_months.max(1)).rename("candidate_ratio")
    candidate = (
        valid_months.gte(DW_MIN_VALID_MONTHS)
        .And(ratio.gte(DW_MIN_CANDIDATE_RATIO))
        .rename("candidate")
    )

    out_img = candidate.addBands(valid_months).addBands(target_months).addBands(ratio)
    return out_img, str(start_str), str(end_str), total_scenes


def compute_land_cover_filter(
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
    radius_m: int = DEFAULT_RADIUS_M,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Run Step 2 Dynamic World 12-month monthly land cover candidate filter + stats."""
    COOLING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = f"{lat:.4f}_{lon:.4f}_{radius_m}"
    meta_path = COOLING_CACHE_DIR / f"land_filter_{slug}.json"
    png_path = COOLING_CACHE_DIR / f"land_filter_{slug}.png"

    if not force_refresh and meta_path.exists() and png_path.exists():
        try:
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
            cached["land_filter_png_path"] = str(png_path)
            return cached
        except Exception:
            pass

    init_earth_engine()
    roi, bbox = _roi_and_bbox(lat, lon, radius_m)
    dw_img, window_start, window_end, dw_scenes = build_land_cover_candidate_image(roi)
    season_year, _ = find_latest_march_may_window(roi)
    heat_img, _ = build_heat_map_image(roi, season_year)

    cand_band = dw_img.select("candidate")
    valid_ge8_band = dw_img.select("valid_months").gte(DW_MIN_VALID_MONTHS).rename("valid_ge8")
    area_ha_img = cand_band.multiply(ee.Image.pixelArea()).divide(10000.0).rename("cand_ha")

    stats_img = (
        cand_band.rename("cand_frac")
        .addBands(valid_ge8_band)
        .addBands(dw_img.select("valid_months"))
    )
    roi_stats = stats_img.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=roi,
        scale=30,
        bestEffort=True,
        maxPixels=10_000_000,
    ).getInfo()

    cand_area_stats = area_ha_img.reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=roi,
        scale=30,
        bestEffort=True,
        maxPixels=10_000_000,
    ).getInfo()

    # Measure March-May LST inside candidate pixels specifically
    cand_heat = heat_img.updateMask(cand_band.eq(1))
    heat_cand_stats = cand_heat.reduceRegion(
        reducer=ee.Reducer.mean().combine(ee.Reducer.percentile([90]), sharedInputs=True),
        geometry=roi,
        scale=60,
        bestEffort=True,
        maxPixels=5_000_000,
    ).getInfo()

    west, south, east, north = bbox
    map_region = ee.Geometry.Rectangle([west, south, east, north])
    thumb_url = cand_band.selfMask().getThumbURL(
        {
            "min": 1,
            "max": 1,
            "palette": ["#16a34a"],
            "dimensions": 720,
            "region": map_region,
            "format": "png",
        }
    )
    resp = requests.get(thumb_url, timeout=60)
    resp.raise_for_status()
    png_path.write_bytes(resp.content)

    cand_pct = round(float(roi_stats.get("cand_frac") or 0.0) * 100.0, 2)
    valid8_pct = round(float(roi_stats.get("valid_ge8") or 0.0) * 100.0, 2)
    avg_valid_m = round(float(roi_stats.get("valid_months") or 0.0), 2)
    cand_ha = round(float(cand_area_stats.get("cand_ha") or 0.0), 1)
    c_mean_c = heat_cand_stats.get("lst_c_mean")
    c_p90_c = heat_cand_stats.get("lst_c_p90")

    result: Dict[str, Any] = {
        "ok": True,
        "collection": DYNAMICWORLD_COLLECTION,
        "window_start": window_start,
        "window_end": window_end,
        "dw_scene_count": int(dw_scenes),
        "target_classes": ["bare (7)", "grass (2)", "shrub_and_scrub (5)"],
        "min_valid_months": DW_MIN_VALID_MONTHS,
        "min_candidate_ratio": DW_MIN_CANDIDATE_RATIO,
        "valid_ge8_months_pct": valid8_pct,
        "avg_valid_months": avg_valid_m,
        "candidate_pct_of_roi": cand_pct,
        "candidate_area_ha": cand_ha,
        "candidate_mean_lst_c": None if c_mean_c is None else round(float(c_mean_c), 2),
        "candidate_p90_lst_c": None if c_p90_c is None else round(float(c_p90_c), 2),
        "land_filter_png_path": str(png_path),
        "bbox": [west, south, east, north],
        "fetched_at_utc": datetime.now(UTC_TZ).isoformat(),
    }
    meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# ==================== STEP 3: OVERPASS EXCLUSION, WORLDPOP & TOP 10 RANKING ====================

WORLDPOP_COLLECTION = "WorldPop/GP/100m/R2025A/v1/pop"
OVERPASS_URLS = (
    "https://overpass.osm.ch/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)
OVERPASS_URL = OVERPASS_URLS[0]
MIN_PATCH_AREA_HA = 0.5
WORLDPOP_BUFFER_M = 500
SCORE_WEIGHTS = {"heat": 0.50, "population": 0.30, "area": 0.20}
CANDIDATE_SITE_LABEL = "Candidate site, needs ground check"


def _point_in_ring(lon: float, lat: float, ring: Sequence[Tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon check for (lon, lat) ring."""
    inside = False
    n = len(ring)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


def _point_to_segment_m(
    lon: float, lat: float, lon1: float, lat1: float, lon2: float, lat2: float
) -> float:
    """Approximate planar distance in meters from point to segment."""
    cos_lat = max(0.1, math.cos(math.radians(lat)))
    px, py = lon * 111320.0 * cos_lat, lat * 111320.0
    x1, y1 = lon1 * 111320.0 * cos_lat, lat1 * 111320.0
    x2, y2 = lon2 * 111320.0 * cos_lat, lat2 * 111320.0
    dx, dy = x2 - x1, y2 - y1
    dd = dx * dx + dy * dy
    if dd < 1e-6:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / dd))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _classify_osm_tags(tags: Dict[str, Any]) -> Optional[str]:
    """Return exclusion category if OSM element is water, road, building, park, playground, or farmland."""
    if not tags:
        return None
    if tags.get("building"):
        return "building"
    nat = str(tags.get("natural", "")).lower()
    waterway = str(tags.get("waterway", "")).lower()
    lu = str(tags.get("landuse", "")).lower()
    leisure = str(tags.get("leisure", "")).lower()
    hw = str(tags.get("highway", "")).lower()

    if nat in ("water", "wetland") or waterway or lu in ("water", "reservoir", "basin"):
        return "water"
    if hw in (
        "motorway",
        "trunk",
        "primary",
        "secondary",
        "tertiary",
        "unclassified",
        "residential",
        "living_street",
        "service",
        "motorway_link",
        "trunk_link",
        "primary_link",
        "secondary_link",
    ):
        return "road"
    if leisure in ("park", "playground", "garden", "pitch", "recreation_ground", "golf_course"):
        return "park_or_playground"
    if lu in ("farmland", "farmyard", "orchard", "vineyard", "meadow", "allotments"):
        return "farmland"
    return None


def filter_patches_with_osm_elements(
    patches: List[Dict[str, Any]],
    osm_elements: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Exclude water, roads, buildings, parks, playgrounds, and farmland and enforce >= 0.5 ha."""
    polygons: List[Tuple[str, List[Tuple[float, float]], Tuple[float, float, float, float]]] = []
    polylines: List[Tuple[str, List[Tuple[float, float]], Tuple[float, float, float, float]]] = []

    for el in osm_elements:
        cat = _classify_osm_tags(el.get("tags") or {})
        if not cat:
            continue
        geom = el.get("geometry") or []
        if len(geom) < 2:
            continue
        pts = [(float(pt["lon"]), float(pt["lat"])) for pt in geom if "lat" in pt and "lon" in pt]
        if len(pts) < 2:
            continue
        lons = [p[0] for p in pts]
        lats = [p[1] for p in pts]
        bbox = (min(lons), min(lats), max(lons), max(lats))
        is_closed = len(pts) >= 4 and (
            abs(pts[0][0] - pts[-1][0]) < 1e-6 and abs(pts[0][1] - pts[-1][1]) < 1e-6
        )
        if cat == "road" and not is_closed:
            polylines.append((cat, pts, bbox))
        elif is_closed or cat in ("building", "water", "park_or_playground", "farmland"):
            if not is_closed and len(pts) >= 3:
                pts.append(pts[0])
            if len(pts) >= 4:
                polygons.append((cat, pts, bbox))

    kept: List[Dict[str, Any]] = []
    for patch in patches:
        raw_area = float(patch.get("area_ha", 0.0))
        if raw_area < MIN_PATCH_AREA_HA:
            continue

        clat = float(patch["lat"])
        clon = float(patch["lon"])
        # Estimate patch half-side around centroid in deg to sample a 3x3 interior grid
        side_m = math.sqrt(raw_area * 10000.0)
        d_lat = (side_m * 0.35) / 111320.0
        d_lon = (side_m * 0.35) / (111320.0 * max(0.1, math.cos(math.radians(clat))))
        samples = [
            (clon + dx * d_lon, clat + dy * d_lat)
            for dx in (-0.8, 0.0, 0.8)
            for dy in (-0.8, 0.0, 0.8)
        ]

        blocked = 0
        hit_cats: List[str] = []
        for sx, sy in samples:
            hit: Optional[str] = None
            for cat, ring, (w, s, e, n) in polygons:
                if w <= sx <= e and s <= sy <= n and _point_in_ring(sx, sy, ring):
                    hit = cat
                    break
            if hit is None:
                pad = 0.00025
                for cat, pts, (w, s, e, n) in polylines:
                    if (w - pad) <= sx <= (e + pad) and (s - pad) <= sy <= (n + pad):
                        for k in range(len(pts) - 1):
                            if _point_to_segment_m(sx, sy, pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1]) <= 16.0:
                                hit = cat
                                break
                    if hit:
                        break
            if hit:
                blocked += 1
                hit_cats.append(hit)

        clear_frac = 1.0 - (blocked / len(samples))
        net_area_ha = round(raw_area * clear_frac, 2)
        if net_area_ha < MIN_PATCH_AREA_HA:
            continue

        item = dict(patch)
        item["raw_area_ha"] = round(raw_area, 2)
        item["area_ha"] = net_area_ha
        item["osm_excluded_types"] = sorted(set(hit_cats))
        kept.append(item)

    return kept


def _post_overpass_ql(ql: str) -> Dict[str, Any]:
    headers = {
        "User-Agent": "VayuNetra-AirLens/1.0 (+https://github.com/SREEHARIS16/airlens)",
        "Accept": "application/json",
    }
    last_exc: Optional[Exception] = None
    for endpoint in OVERPASS_URLS:
        try:
            resp = requests.post(endpoint, data={"data": ql}, headers=headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict) or "elements" not in data:
                raise CoolingPipelineError(f"Overpass {endpoint} returned non-element payload.")
            return data
        except Exception as exc:
            last_exc = exc
            continue
    raise CoolingPipelineError(f"OpenStreetMap Overpass exclusion query failed: {last_exc}")


def _fetch_overpass_elements_for_patches(patches: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], str]:
    """Query OpenStreetMap Overpass around candidate patches for water/roads/buildings/parks/farmland."""
    if not patches:
        return [], "skipped"

    all_elements: List[Dict[str, Any]] = []
    seen_ids = set()
    targets = patches[:24]
    # Batch 8 patches per Overpass query for fast reliable responses without timeout
    for idx in range(0, len(targets), 8):
        chunk = targets[idx : idx + 8]
        clauses: List[str] = []
        for p in chunk:
            lat, lon = float(p["lat"]), float(p["lon"])
            rad = min(280, max(140, int(round(math.sqrt(float(p["area_ha"]) * 10000.0) * 0.75))))
            around = f"(around:{rad},{lat:.5f},{lon:.5f})"
            clauses.extend(
                [
                    f'way["building"]{around};',
                    f'way["natural"="water"]{around};',
                    f'way["waterway"]{around};',
                    f'way["highway"~"motorway|trunk|primary|secondary|tertiary|unclassified|residential|service"]{around};',
                    f'way["leisure"~"park|playground|garden|pitch|recreation_ground"]{around};',
                    f'way["landuse"~"farmland|farmyard|orchard|meadow|water|reservoir|basin"]{around};',
                ]
            )
        ql = "[out:json][timeout:25];(\n" + "\n".join(clauses) + "\n);out body geom;"
        payload = _post_overpass_ql(ql)
        for el in payload.get("elements") or []:
            eid = (el.get("type"), el.get("id"))
            if eid not in seen_ids:
                seen_ids.add(eid)
                all_elements.append(el)

    return all_elements, "live"


def score_cooling_candidates(
    candidates: List[Dict[str, Any]],
    worldpop_year: int,
) -> List[Dict[str, Any]]:
    """Rank candidate cooling sites using 50% heat + 30% population + 20% area (0..1 min-max)."""
    if not candidates:
        return []

    heats = [float(c["mean_lst_c"]) for c in candidates]
    pops = [float(c["pop_500m"]) for c in candidates]
    areas = [float(c["area_ha"]) for c in candidates]

    def _norm(val: float, vals: List[float]) -> float:
        lo, hi = min(vals), max(vals)
        return 1.0 if hi <= lo else (val - lo) / (hi - lo)

    scored: List[Dict[str, Any]] = []
    for c in candidates:
        n_heat = _norm(float(c["mean_lst_c"]), heats)
        n_pop = _norm(float(c["pop_500m"]), pops)
        n_area = _norm(float(c["area_ha"]), areas)
        total = (
            SCORE_WEIGHTS["heat"] * n_heat
            + SCORE_WEIGHTS["population"] * n_pop
            + SCORE_WEIGHTS["area"] * n_area
        )
        pop_int = int(round(float(c["pop_500m"])))
        row = dict(c)
        row["heat_norm"] = round(n_heat, 3)
        row["pop_norm"] = round(n_pop, 3)
        row["area_norm"] = round(n_area, 3)
        row["score"] = round(total, 3)
        row["score_pct"] = round(total * 100.0, 1)
        row["worldpop_year"] = int(worldpop_year)
        row["label"] = CANDIDATE_SITE_LABEL
        row["reason"] = (
            f"March–May LST {float(c['mean_lst_c']):.1f} °C, "
            f"{pop_int:,} people within 500 m (WorldPop {worldpop_year}), "
            f"{float(c['area_ha']):.2f} ha open bare/grass/shrub land (OSM-screened)"
        )
        scored.append(row)

    scored.sort(key=lambda r: r["score"], reverse=True)
    for idx, row in enumerate(scored, 1):
        row["rank"] = idx
    return scored


def _fetch_site_satellite_thumb(
    lat: float, lon: float, out_path: Path, radius_m: int = 320
) -> Tuple[str, str]:
    """Fetch a ~640m x 640m recent clear Sentinel-2 SR true-color inspection preview."""
    if out_path.exists():
        # Reuse existing preview image if sibling metadata exists
        b64 = __import__("base64").b64encode(out_path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}", "cached"

    now_utc = datetime.now(UTC_TZ)
    start_str = (now_utc - timedelta(days=150)).strftime("%Y-%m-%d")
    end_str = (now_utc + timedelta(days=1)).strftime("%Y-%m-%d")
    box_roi, bbox = _roi_and_bbox(lat, lon, radius_m)
    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(ee.Geometry.Point([lon, lat]))
        .filterDate(start_str, end_str)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 25))
        .sort("CLOUDY_PIXEL_PERCENTAGE")
    )
    img = col.first()
    info = img.getInfo()
    acq_date = "Recent archive"
    if info and info.get("properties", {}).get("system:time_start"):
        ms = float(info["properties"]["system:time_start"])
        acq_date = datetime.fromtimestamp(ms / 1000.0, tz=UTC_TZ).strftime("%Y-%m-%d")

    rgb = (
        img.select(["B4", "B3", "B2"])
        .divide(10000.0)
        .visualize(min=0.02, max=0.28, gamma=1.15)
    )
    thumb_url = rgb.clip(box_roi).getThumbURL(
        {
            "dimensions": 320,
            "region": ee.Geometry.Rectangle(list(bbox)),
            "format": "png",
        }
    )
    resp = requests.get(thumb_url, timeout=45)
    resp.raise_for_status()
    out_path.write_bytes(resp.content)
    b64 = __import__("base64").b64encode(resp.content).decode("ascii")
    return f"data:image/png;base64,{b64}", acq_date


def rank_cooling_sites(
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
    radius_m: int = DEFAULT_RADIUS_M,
    top_n: int = 10,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Full Cooling Sites Step 3 pipeline: GEE heat+DW patches + OSM exclusion + WorldPop 500m + Top 10."""
    COOLING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = f"{lat:.4f}_{lon:.4f}_{radius_m}"
    meta_path = COOLING_CACHE_DIR / f"cooling_top10_{slug}.json"

    if not force_refresh and meta_path.exists():
        try:
            cached = json.loads(meta_path.read_text(encoding="utf-8"))
            if cached.get("sites"):
                return cached
        except Exception:
            pass

    # Ensure Step 1 heat map & Step 2 land filter outputs are available cleanly
    heat_summary = compute_heat_map(lat=lat, lon=lon, radius_m=radius_m, force_refresh=force_refresh)
    land_summary = compute_land_cover_filter(lat=lat, lon=lon, radius_m=radius_m, force_refresh=force_refresh)

    init_earth_engine()
    roi, bbox = _roi_and_bbox(lat, lon, radius_m)
    season_year = int(heat_summary["season_year"])
    heat_img, _ = build_heat_map_image(roi, season_year)
    dw_img, _, _, _ = build_land_cover_candidate_image(roi)
    cand_band = dw_img.select("candidate")

    # Contiguous candidate patches (>= 6 pixels at 30m ~ 0.54 ha)
    connected = cand_band.selfMask().connectedPixelCount(256, True)
    large_cand = cand_band.updateMask(connected.gte(6)).selfMask()
    vectors = large_cand.reduceToVectors(
        geometry=roi,
        scale=30,
        geometryType="polygon",
        eightConnected=True,
        maxPixels=10_000_000,
        bestEffort=True,
    )

    def _enrich_patch(feat):
        geom = feat.geometry()
        area_ha = geom.area(10).divide(10000.0)
        cen = geom.centroid(10).coordinates()
        return feat.set(
            {
                "area_ha": area_ha,
                "lon": cen.get(0),
                "lat": cen.get(1),
            }
        )

    enriched = vectors.map(_enrich_patch).filter(ee.Filter.gte("area_ha", MIN_PATCH_AREA_HA))
    # Compute mean March-May LST inside each patch, keep top 30 hottest >= 0.5 ha patches
    with_heat = (
        heat_img.select("lst_c")
        .reduceRegions(collection=enriched, reducer=ee.Reducer.mean(), scale=30)
        .filter(ee.Filter.notNull(["mean"]))
        .sort("mean", False)
        .limit(30)
    )

    # Latest WorldPop 100m raster (year <= current UTC year) within 500m of centroid
    cur_yr = datetime.now(UTC_TZ).year
    wp_img = (
        ee.ImageCollection(WORLDPOP_COLLECTION)
        .filterBounds(roi)
        .filter(ee.Filter.lte("year", cur_yr))
        .sort("year", False)
        .first()
    )
    wp_info = wp_img.getInfo() or {}
    wp_year = int(wp_info.get("properties", {}).get("year") or cur_yr)

    def _add_buf500(feat):
        pt = ee.Geometry.Point([feat.get("lon"), feat.get("lat")])
        return feat.setGeometry(pt.buffer(WORLDPOP_BUFFER_M))

    with_heat_list = with_heat.getInfo().get("features") or []
    buf_fc = ee.FeatureCollection([ee.Feature(None, f["properties"]) for f in with_heat_list]).map(
        _add_buf500
    )
    with_pop = (
        wp_img.select("population")
        .reduceRegions(collection=buf_fc, reducer=ee.Reducer.sum(), scale=100)
        .getInfo()
        .get("features")
        or []
    )

    raw_patches: List[Dict[str, Any]] = []
    for h_feat, p_feat in zip(with_heat_list, with_pop):
        hp = h_feat.get("properties") or {}
        pp = p_feat.get("properties") or {}
        raw_patches.append(
            {
                "lat": round(float(hp["lat"]), 5),
                "lon": round(float(hp["lon"]), 5),
                "area_ha": round(float(hp["area_ha"]), 2),
                "mean_lst_c": round(float(hp["mean"]), 2),
                "pop_500m": round(float(pp.get("sum") or 0.0), 0),
            }
        )

    # Filter with live OpenStreetMap Overpass exclusions
    osm_elements, osm_status = _fetch_overpass_elements_for_patches(raw_patches)
    osm_clean = filter_patches_with_osm_elements(raw_patches, osm_elements)
    ranked = score_cooling_candidates(osm_clean, worldpop_year=wp_year)[:top_n]

    for site in ranked:
        thumb_path = COOLING_CACHE_DIR / f"site_{slug}_r{site['rank']}.png"
        try:
            if force_refresh and thumb_path.exists():
                thumb_path.unlink()
            uri, acq_date = _fetch_site_satellite_thumb(site["lat"], site["lon"], thumb_path)
            site["satellite_image_uri"] = uri
            site["satellite_acq_date"] = acq_date
        except Exception:
            site["satellite_image_uri"] = None
            site["satellite_acq_date"] = None

    result: Dict[str, Any] = {
        "ok": True,
        "label": CANDIDATE_SITE_LABEL,
        "weights": SCORE_WEIGHTS,
        "min_patch_area_ha": MIN_PATCH_AREA_HA,
        "worldpop_collection": WORLDPOP_COLLECTION,
        "worldpop_year": wp_year,
        "osm_status": osm_status,
        "raw_patch_count": len(raw_patches),
        "post_osm_count": len(osm_clean),
        "sites": ranked,
        "heat_summary": heat_summary,
        "land_summary": land_summary,
        "center_lat": lat,
        "center_lon": lon,
        "radius_km": radius_m / 1000.0,
        "bbox": list(bbox),
        "fetched_at_utc": datetime.now(UTC_TZ).isoformat(),
    }
    meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


TREE_DENSITY_PER_HA = 150


def enrich_tree_planting_context(
    cooling_res: Dict[str, Any],
    snapshots: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Attach nearest Bengaluru locality, ~150 trees/ha capacity, and optional IDW PM context."""
    import spatial

    sites = cooling_res.get("sites") or []
    enriched_sites: List[Dict[str, Any]] = []
    for site in sites:
        s_copy = dict(site)
        slat = float(s_copy["lat"])
        slon = float(s_copy["lon"])
        area_ha = float(s_copy.get("area_ha") or 0.0)
        s_copy["est_trees_capacity"] = max(1, int(round(area_ha * TREE_DENSITY_PER_HA)))

        best_nb = None
        best_km = 9999.0
        for nb_name, (nlat, nlon) in spatial.BENGALURU_NEIGHBOURHOODS.items():
            d = spatial.haversine_km(slat, slon, nlat, nlon)
            if d < best_km:
                best_km = d
                best_nb = nb_name
        s_copy["nearest_locality"] = f"{round(best_km, 1)} km from {best_nb}" if best_nb else "Bengaluru"

        if snapshots:
            try:
                idw = spatial.estimate_hyperlocal_idw(slat, slon, snapshots)
                s_copy["est_pm25"] = (
                    None if idw["est_curr_pm25"] is None else round(float(idw["est_curr_pm25"]), 1)
                )
                s_copy["est_aqi"] = idw["aqi_info"].get("aqi")
                s_copy["est_aqi_cat"] = idw["aqi_info"].get("category")
            except Exception:
                pass
        enriched_sites.append(s_copy)

    out = dict(cooling_res)
    out["sites"] = enriched_sites
    out["tree_density_note"] = f"Estimated planting capacity uses {TREE_DENSITY_PER_HA} native canopy trees/ha spacing."
    out["best_tree_site"] = enriched_sites[0] if enriched_sites else None
    return out


COMFORT_WEIGHTS: Dict[str, float] = {"heat": 0.50, "air": 0.30, "gases": 0.20}
MAX_COMFORT_SENSOR_KM = 12.0

_ZONE_ANCHORS: List[Tuple[str, float, float]] = [
    ("Yelahanka", 13.1007, 77.5963),
    ("Jakkur / North", 13.0780, 77.6060),
    ("Peenya Industrial", 13.0285, 77.5197),
    ("Hebbal", 13.0358, 77.5970),
    ("Malleswaram", 13.0031, 77.5643),
    ("Rajajinagar", 12.9982, 77.5530),
    ("K.R. Puram", 13.0080, 77.6959),
    ("Mahadevapura", 12.9917, 77.6871),
    ("Whitefield", 12.9698, 77.7500),
    ("Indiranagar", 12.9784, 77.6408),
    ("Central / Majestic", 12.9767, 77.5713),
    ("Kumbalagodu / West", 12.8850, 77.4500),
    ("Marathahalli", 12.9591, 77.6974),
    ("Koramangala", 12.9352, 77.6245),
    ("Banashankari", 12.9255, 77.5468),
    ("Jayanagar", 12.9299, 77.5824),
    ("HSR Layout", 12.9121, 77.6446),
    ("Silk Board", 12.9175, 77.6228),
    ("Bellandur / Sarjapur", 12.9304, 77.6784),
    ("Electronic City", 12.8452, 77.6602),
    ("Bommasandra", 12.8165, 77.6941),
    ("Kengeri", 12.9083, 77.4820),
]


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def score_comfort_zone(
    mean_lst_c: Optional[float],
    heat_date_label: str,
    pm25: Optional[float],
    pm25_date_label: Optional[str],
    pm25_note: Optional[str],
    no2: Optional[float],
    co: Optional[float],
    gas_date_label: str,
) -> Dict[str, Any]:
    """Compute Area Comfort Score (0..100, 100=best) from Heat 50%, Air 30%, Gases 20%.

    Returns comfort_score=None and category='N/A' if any required data component is missing.
    """
    heat_score: Optional[float] = None
    if mean_lst_c is not None and math.isfinite(float(mean_lst_c)):
        heat_score = round(_clamp01((44.0 - float(mean_lst_c)) / 10.0), 2)

    air_score: Optional[float] = None
    if pm25 is not None and math.isfinite(float(pm25)):
        air_score = round(_clamp01((120.0 - float(pm25)) / 120.0), 2)

    gas_subs: List[float] = []
    if no2 is not None and math.isfinite(float(no2)):
        gas_subs.append(_clamp01((1.2e-4 - float(no2)) / 1.2e-4))
    if co is not None and math.isfinite(float(co)):
        gas_subs.append(_clamp01((0.055 - float(co)) / 0.035))
    gas_score: Optional[float] = round(sum(gas_subs) / len(gas_subs), 2) if gas_subs else None

    missing: List[str] = []
    if heat_score is None:
        missing.append("Heat (Landsat LST)")
    if air_score is None:
        missing.append("Air (Hyperlocal PM)")
    if gas_score is None:
        missing.append("Gases (Sentinel-5P NO2 & CO)")

    if missing:
        comfort_score: Optional[int] = None
        category = "N/A"
        status_note = "No Score: Missing required data component"
    else:
        combined = (
            COMFORT_WEIGHTS["heat"] * float(heat_score)
            + COMFORT_WEIGHTS["air"] * float(air_score)
            + COMFORT_WEIGHTS["gases"] * float(gas_score)
        )
        comfort_score = int(round(combined * 100.0))
        if comfort_score >= 70:
            category = "Good"
        elif comfort_score >= 45:
            category = "Fair"
        else:
            category = "Poor"
        status_note = f"{category} thermal, PM & gas comfort"

    return {
        "comfort_score": comfort_score,
        "category": category,
        "status_note": status_note,
        "missing_components": missing,
        "components": {
            "heat": {
                "weight_pct": 50,
                "score": heat_score,
                "mean_lst_c": None if mean_lst_c is None else round(float(mean_lst_c), 1),
                "detail": (
                    f"Landsat Surface Temp ({float(mean_lst_c):.1f} °C • {heat_date_label})"
                    if heat_score is not None
                    else f"Data Missing (Landsat ST_B10 cloud/QA masked • {heat_date_label})"
                ),
            },
            "air": {
                "weight_pct": 30,
                "score": air_score,
                "pm25": None if pm25 is None else round(float(pm25), 1),
                "detail": (
                    f"PM Estimate from Hyperlocal Map ({float(pm25):.1f} µg/m³ • {pm25_date_label or 'Latest'})"
                    if air_score is not None
                    else f"Data Missing ({pm25_note or 'Hyperlocal PM unavailable'})"
                ),
            },
            "gases": {
                "weight_pct": 20,
                "score": gas_score,
                "no2_mol_m2": None if no2 is None else float(no2),
                "co_mol_m2": None if co is None else float(co),
                "detail": (
                    f"Sentinel-5P NO2 & CO (30-day avg: {gas_date_label})"
                    if gas_score is not None
                    else f"Data Missing (Sentinel-5P QA gap • {gas_date_label})"
                ),
            },
        },
    }


def build_bengaluru_zone_grid(bbox: Sequence[float], grid_n: int = 4) -> List[Dict[str, Any]]:
    """Build contiguous N x N Bengaluru urban zones with real locality names & polygon rings."""
    import spatial

    west, south, east, north = [float(x) for x in bbox]
    dlon = (east - west) / float(grid_n)
    dlat = (north - south) / float(grid_n)
    used_names: Dict[str, int] = {}
    zones: List[Dict[str, Any]] = []

    idx = 0
    for r in range(grid_n):
        z_north = north - r * dlat
        z_south = z_north - dlat
        clat = 0.5 * (z_north + z_south)
        for c in range(grid_n):
            idx += 1
            z_west = west + c * dlon
            z_east = z_west + dlon
            clon = 0.5 * (z_west + z_east)

            ranked_anchors = sorted(
                _ZONE_ANCHORS,
                key=lambda a: spatial.haversine_km(clat, clon, a[1], a[2]),
            )
            base_name = ranked_anchors[0][0]
            if base_name in used_names:
                alt = next((a[0] for a in ranked_anchors[1:4] if a[0] not in used_names), None)
                label_name = f"{base_name} / {alt}" if alt else f"{base_name} ({r + 1}-{c + 1})"
            else:
                label_name = base_name
            used_names[base_name] = used_names.get(base_name, 0) + 1

            ring = [
                [round(z_west, 5), round(z_south, 5)],
                [round(z_east, 5), round(z_south, 5)],
                [round(z_east, 5), round(z_north, 5)],
                [round(z_west, 5), round(z_north, 5)],
                [round(z_west, 5), round(z_south, 5)],
            ]
            zones.append(
                {
                    "zone_id": f"Z{400 + idx}",
                    "area_code": f"Area {400 + idx}",
                    "name": label_name,
                    "title": f"Area {400 + idx}: {label_name}",
                    "center_lat": round(clat, 5),
                    "center_lon": round(clon, 5),
                    "bbox": [round(z_west, 5), round(z_south, 5), round(z_east, 5), round(z_north, 5)],
                    "ring": ring,
                }
            )
    return zones


def compute_bengaluru_comfort_zones(
    cooling_res: Dict[str, Any],
    snapshots: Optional[List[Dict[str, Any]]] = None,
    force_refresh: bool = False,
) -> List[Dict[str, Any]]:
    """Compute real Landsat Heat + OpenAQ IDW Air + Sentinel-5P NO2/CO Comfort Scores per Bengaluru zone."""
    import spatial

    lat = float(cooling_res.get("center_lat", DEFAULT_LAT))
    lon = float(cooling_res.get("center_lon", DEFAULT_LON))
    radius_m = int(round(float(cooling_res.get("radius_km", 15.0)) * 1000.0))
    bbox = cooling_res.get("bbox") or [77.45, 12.83, 77.74, 13.11]
    heat_summary = cooling_res.get("heat_summary") or {}
    season_year = int(heat_summary.get("season_year") or datetime.now(UTC_TZ).year)
    heat_date_label = str(heat_summary.get("season_window") or f"Mar–May {season_year}")

    COOLING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = f"{lat:.4f}_{lon:.4f}_{radius_m}_{season_year}"
    gee_cache_path = COOLING_CACHE_DIR / f"comfort_gee_{slug}.json"

    gee_rows: Dict[str, Dict[str, Any]] = {}
    gas_date_label = "30d composite"
    if not force_refresh and gee_cache_path.exists():
        try:
            cached = json.loads(gee_cache_path.read_text(encoding="utf-8"))
            gee_rows = cached.get("zones") or {}
            gas_date_label = str(cached.get("gas_date_label") or gas_date_label)
        except Exception:
            gee_rows = {}

    zones = build_bengaluru_zone_grid(bbox, grid_n=4)

    if not gee_rows:
        init_earth_engine()
        roi, _ = _roi_and_bbox(lat, lon, radius_m)
        heat_img, _ = build_heat_map_image(roi, season_year)

        end_dt = datetime.now(UTC_TZ)
        start_dt = end_dt - timedelta(days=30)
        start_str = start_dt.strftime("%Y-%m-%d")
        end_str = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")
        gas_date_label = f"{start_str} – {end_dt.strftime('%Y-%m-%d')}"

        no2_img = (
            ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_NO2")
            .filterBounds(roi)
            .filterDate(start_str, end_str)
            .select("tropospheric_NO2_column_number_density")
            .mean()
            .rename("no2")
        )
        co_img = (
            ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_CO")
            .filterBounds(roi)
            .filterDate(start_str, end_str)
            .select("CO_column_number_density")
            .mean()
            .rename("co")
        )
        gas_stack = no2_img.addBands(co_img)

        fc = ee.FeatureCollection(
            [ee.Feature(ee.Geometry.Polygon([z["ring"]]), {"zone_id": z["zone_id"]}) for z in zones]
        )
        lst_fc = heat_img.select("lst_c").reduceRegions(
            collection=fc, reducer=ee.Reducer.mean(), scale=120
        ).getInfo().get("features") or []
        gas_fc = gas_stack.reduceRegions(
            collection=fc, reducer=ee.Reducer.mean(), scale=1100
        ).getInfo().get("features") or []

        lst_by_id = {
            f["properties"]["zone_id"]: f["properties"].get("mean")
            for f in lst_fc
            if f.get("properties")
        }
        gas_by_id = {
            f["properties"]["zone_id"]: f["properties"]
            for f in gas_fc
            if f.get("properties")
        }
        for z in zones:
            zid = z["zone_id"]
            gp = gas_by_id.get(zid) or {}
            gee_rows[zid] = {
                "mean_lst_c": lst_by_id.get(zid),
                "no2": gp.get("no2"),
                "co": gp.get("co"),
            }
        gee_cache_path.write_text(
            json.dumps({"gas_date_label": gas_date_label, "zones": gee_rows}, indent=2),
            encoding="utf-8",
        )

    sites = cooling_res.get("sites") or []
    out_zones: List[Dict[str, Any]] = []
    for z in zones:
        zid = z["zone_id"]
        gr = gee_rows.get(zid) or {}
        mean_lst = gr.get("mean_lst_c")
        no2_val = gr.get("no2")
        co_val = gr.get("co")

        pm25_val: Optional[float] = None
        pm25_date: Optional[str] = None
        pm25_note: Optional[str] = "Hyperlocal PM unavailable"
        if snapshots:
            try:
                import fetch

                idw = spatial.estimate_hyperlocal_idw(z["center_lat"], z["center_lon"], snapshots)
                nearest_km = float(idw.get("nearest_distance_km") or 999.0)
                est_pm = idw.get("est_curr_pm25")
                if est_pm is not None and nearest_km <= MAX_COMFORT_SENSOR_KM:
                    pm25_val = float(est_pm)
                    # Find freshest reporting timestamp among snapshots with valid readings
                    latest_ts = max(
                        (s.get("last_reading_utc") for s in snapshots if s.get("last_reading_utc") is not None),
                        default=None,
                    )
                    pm25_date = fetch.format_ist(latest_ts) if latest_ts is not None else "Latest OpenAQ"
                elif nearest_km > MAX_COMFORT_SENSOR_KM:
                    pm25_note = f"No monitor within {int(MAX_COMFORT_SENSOR_KM)} km (nearest {nearest_km:.1f} km)"
            except Exception:
                pm25_val = None

        scored = score_comfort_zone(
            mean_lst_c=None if mean_lst is None else float(mean_lst),
            heat_date_label=heat_date_label,
            pm25=pm25_val,
            pm25_date_label=pm25_date,
            pm25_note=pm25_note,
            no2=None if no2_val is None else float(no2_val),
            co=None if co_val is None else float(co_val),
            gas_date_label=gas_date_label,
        )

        # Nearby cooling sites inside cell or within 5.5 km of zone center
        w, s, e, n = z["bbox"]
        nearby_ranks: List[int] = []
        for site in sites:
            slat, slon = float(site["lat"]), float(site["lon"])
            inside = (w <= slon <= e) and (s <= slat <= n)
            dist = spatial.haversine_km(z["center_lat"], z["center_lon"], slat, slon)
            if inside or dist <= 5.5:
                nearby_ranks.append(int(site["rank"]))

        zone_obj = dict(z)
        zone_obj.update(scored)
        zone_obj["nearby_site_ranks"] = nearby_ranks
        zone_obj["nearby_count"] = len(nearby_ranks)
        out_zones.append(zone_obj)

    return out_zones
