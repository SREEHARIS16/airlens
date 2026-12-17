"""Tests for Cooling Sites pipeline (Step 1: Landsat March-May heat map)."""

from unittest.mock import patch

import pytest

from services.cooling import (
    CANDIDATE_SITE_LABEL,
    COOLING_CACHE_DIR,
    DW_CLASS_MAP,
    LANDSAT_QA_MASK_BITS,
    SCORE_WEIGHTS,
    build_bengaluru_zone_grid,
    compute_heat_map,
    compute_land_cover_filter,
    enrich_tree_planting_context,
    filter_patches_with_osm_elements,
    is_candidate_land_cover,
    scale_st_b10_to_celsius,
    score_comfort_zone,
    score_cooling_candidates,
)
from services.earth_engine import EarthEngineConfigError
from services.plot_builders import build_cooling_sites_map_fig


def test_landsat_st_b10_catalog_scaling():
    # Known catalog anchor: DN=0 -> 149 K -> -124.15 C; DN=44000 -> ~26.24 C
    assert abs(scale_st_b10_to_celsius(0.0) - (149.0 - 273.15)) < 1e-6
    dn = 45000.0
    expected_c = dn * 0.00341802 + 149.0 - 273.15
    assert abs(scale_st_b10_to_celsius(dn) - expected_c) < 1e-6
    assert 29.0 < expected_c < 30.5
    assert LANDSAT_QA_MASK_BITS == 63


def test_compute_heat_map_propagates_ee_config_error(tmp_path):
    with (
        patch("services.cooling.COOLING_CACHE_DIR", tmp_path),
        patch("services.cooling.init_earth_engine", side_effect=EarthEngineConfigError("GEE missing")),
    ):
        with pytest.raises(EarthEngineConfigError, match="GEE missing"):
            compute_heat_map(force_refresh=True)


def test_dynamic_world_candidate_rules():
    assert DW_CLASS_MAP["grass"] == 2
    assert DW_CLASS_MAP["shrub_and_scrub"] == 5
    assert DW_CLASS_MAP["bare"] == 7

    # 8 valid months, 6 bare/grass/shrub (6/8 = 75%) -> exact boundary pass
    labels_pass = [7, 2, 5, 7, 2, 5, 6, 1, None, None, None, None]
    ok, valid_m, target_m, ratio = is_candidate_land_cover(labels_pass)
    assert ok is True
    assert valid_m == 8
    assert target_m == 6
    assert ratio == 0.75

    # Only 7 valid months -> fail (<8 valid months) even at 100%
    ok2, valid_m2, _, _ = is_candidate_land_cover([7] * 7 + [None] * 5)
    assert ok2 is False
    assert valid_m2 == 7

    # 8 valid months, only 5 target (5/8 = 62.5% < 75%) -> fail
    ok3, _, target_m3, ratio3 = is_candidate_land_cover([7, 2, 5, 7, 2, 6, 6, 1, None, None, None, None])
    assert ok3 is False
    assert target_m3 == 5
    assert abs(ratio3 - 0.625) < 1e-6


def test_compute_land_cover_filter_propagates_ee_config_error(tmp_path):
    with (
        patch("services.cooling.COOLING_CACHE_DIR", tmp_path),
        patch("services.cooling.init_earth_engine", side_effect=EarthEngineConfigError("GEE missing")),
    ):
        with pytest.raises(EarthEngineConfigError, match="GEE missing"):
            compute_land_cover_filter(force_refresh=True)


def test_osm_exclusions_and_min_area_filter():
    patches = [
        {"lat": 12.9500, "lon": 77.6000, "area_ha": 1.4, "mean_lst_c": 41.2, "pop_500m": 8000},
        {"lat": 12.9600, "lon": 77.6100, "area_ha": 0.4, "mean_lst_c": 43.0, "pop_500m": 9000},
        {"lat": 12.9700, "lon": 77.6200, "area_ha": 1.0, "mean_lst_c": 42.5, "pop_500m": 12000},
    ]
    # Place a park polygon completely covering patch #1 (12.9500, 77.6000), nothing on patch #3
    osm = [
        {
            "tags": {"leisure": "park"},
            "geometry": [
                {"lat": 12.948, "lon": 77.598},
                {"lat": 12.948, "lon": 77.602},
                {"lat": 12.952, "lon": 77.602},
                {"lat": 12.952, "lon": 77.598},
                {"lat": 12.948, "lon": 77.598},
            ],
        }
    ]
    kept = filter_patches_with_osm_elements(patches, osm)
    assert len(kept) == 1
    assert kept[0]["lat"] == 12.9700


def test_score_cooling_candidates_weights_and_labels():
    assert SCORE_WEIGHTS == {"heat": 0.50, "population": 0.30, "area": 0.20}
    cands = [
        {"lat": 12.97, "lon": 77.62, "area_ha": 2.0, "mean_lst_c": 43.0, "pop_500m": 15000},
        {"lat": 12.95, "lon": 77.58, "area_ha": 1.0, "mean_lst_c": 39.0, "pop_500m": 5000},
    ]
    ranked = score_cooling_candidates(cands, worldpop_year=2026)
    assert len(ranked) == 2
    assert ranked[0]["rank"] == 1
    assert ranked[0]["score"] == 1.0
    assert ranked[1]["score"] == 0.0
    assert ranked[0]["label"] == CANDIDATE_SITE_LABEL
    assert "WorldPop 2026" in ranked[0]["reason"]

    enriched = enrich_tree_planting_context({"sites": ranked})
    assert enriched["best_tree_site"]["est_trees_capacity"] == 300
    assert "km from" in enriched["best_tree_site"]["nearest_locality"]


def test_comfort_zone_scoring_complete_and_missing():
    # Complete zone: cool LST (29.0C), low PM2.5 (24.0), clean NO2 & CO -> Good (>=70)
    good = score_comfort_zone(
        mean_lst_c=29.0,
        heat_date_label="2026-03-01 to 2026-05-31",
        pm25=24.0,
        pm25_date_label="2026-12-16 11:30 IST",
        pm25_note=None,
        no2=2.5e-5,
        co=0.025,
        gas_date_label="2026-11-16 – 2026-12-16",
    )
    assert good["comfort_score"] is not None
    assert good["comfort_score"] >= 70
    assert good["category"] == "Good"
    assert good["components"]["heat"]["weight_pct"] == 50
    assert good["components"]["air"]["weight_pct"] == 30
    assert good["components"]["gases"]["weight_pct"] == 20

    # Missing Air PM2.5 component -> must return N/A (never fake data)
    na_zone = score_comfort_zone(
        mean_lst_c=33.0,
        heat_date_label="2026-03-01 to 2026-05-31",
        pm25=None,
        pm25_date_label=None,
        pm25_note="Hyperlocal PM unavailable",
        no2=4.2e-5,
        co=0.032,
        gas_date_label="2026-11-16 – 2026-12-16",
    )
    assert na_zone["comfort_score"] is None
    assert na_zone["category"] == "N/A"
    assert "Missing required data component" in na_zone["status_note"]
    assert "Data Missing" in na_zone["components"]["air"]["detail"]


def test_build_bengaluru_zone_grid_and_map_fig():
    zones = build_bengaluru_zone_grid([77.45, 12.83, 77.74, 13.11], grid_n=4)
    assert len(zones) == 16
    assert len({z["zone_id"] for z in zones}) == 16

    # Populate scored + N/A zones and build map figure
    populated = []
    for idx, z in enumerate(zones):
        s = score_comfort_zone(
            mean_lst_c=30.5 + idx * 0.4,
            heat_date_label="2026-03-01 to 2026-05-31",
            pm25=None if idx == 0 else 35.0,
            pm25_date_label="2026-12-16 11:30 IST",
            pm25_note="Hyperlocal PM unavailable",
            no2=3.0e-5,
            co=0.030,
            gas_date_label="2026-11-16 – 2026-12-16",
        )
        item = dict(z)
        item.update(s)
        item["nearby_site_ranks"] = [1] if idx == 1 else []
        item["nearby_count"] = len(item["nearby_site_ranks"])
        populated.append(item)

    fig_dict = build_cooling_sites_map_fig(
        {
            "center_lat": 12.9716,
            "center_lon": 77.5946,
            "default_zone_id": populated[1]["zone_id"],
            "comfort_zones": populated,
            "sites": [
                {
                    "rank": 1,
                    "lat": 12.97,
                    "lon": 77.60,
                    "label": CANDIDATE_SITE_LABEL,
                    "nearest_locality": "0.5 km from Indiranagar",
                    "score_pct": 88.0,
                    "mean_lst_c": 40.5,
                    "pop_500m": 11000,
                    "area_ha": 1.25,
                }
            ],
        }
    )
    trace_names = [t.get("name") for t in fig_dict["data"]]
    assert "Comfort Zones" in trace_names
    assert "Incomplete Data Zones" in trace_names
    assert "__selected_zone_border__" in trace_names
    assert "Cooling Candidate Sites" in trace_names
