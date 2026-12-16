"""Unit and end-to-end tests for MARS-S2L Verified & Upload modes."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from services.methane import (
    ROOT_DIR,
    MethaneValidationError,
    get_verified_scenes,
    run_methane_inference,
)


def test_verified_scenes_manifest_has_3_plume_and_3_no_plume():
    scenes = get_verified_scenes()
    assert len(scenes) == 6
    plumes = [s for s in scenes if s["isplume"]]
    no_plumes = [s for s in scenes if not s["isplume"]]
    assert len(plumes) == 3
    assert len(no_plumes) == 3
    for s in scenes:
        assert (ROOT_DIR / s["current_tif"]).exists()
        assert (ROOT_DIR / s["background_tif"]).exists()
        assert (ROOT_DIR / s["cloudmask_tif"]).exists()
        assert (ROOT_DIR / s["ground_truth_tif"]).exists()
        assert s["country"]
        assert s["location_name"]


def test_upload_rejects_jpg_png_and_corrupt_tif(tmp_path):
    scenes = get_verified_scenes()
    s = scenes[0]

    fake_png = tmp_path / "photo.png"
    fake_png.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    with pytest.raises(MethaneValidationError, match="JPG/PNG"):
        run_methane_inference(
            current_path=fake_png,
            background_path=ROOT_DIR / s["background_tif"],
            cloudmask_path=ROOT_DIR / s["cloudmask_tif"],
            wind_u=s["wind_u"],
            wind_v=s["wind_v"],
            use_cache=False,
        )

    bad_tif = tmp_path / "not_a_tif.tif"
    bad_tif.write_bytes(b"not valid geotiff bytes")
    with pytest.raises(MethaneValidationError, match="GeoTIFF"):
        run_methane_inference(
            current_path=bad_tif,
            background_path=ROOT_DIR / s["background_tif"],
            cloudmask_path=ROOT_DIR / s["cloudmask_tif"],
            wind_u=s["wind_u"],
            wind_v=s["wind_v"],
            use_cache=False,
        )


def test_upload_mode_end_to_end_one_plume_and_one_no_plume(tmp_path):
    scenes = get_verified_scenes()
    plume_scene = next(s for s in scenes if s["isplume"])
    clean_scene = next(s for s in scenes if not s["isplume"])

    # Simulate uploading standalone GeoTIFFs for the plume scene
    p_dir = tmp_path / "plume_upload"
    p_dir.mkdir()
    p_cur = p_dir / "uploaded_current.tif"
    p_bg = p_dir / "uploaded_background.tif"
    p_cm = p_dir / "uploaded_cloudmask.tif"
    p_gt = p_dir / "uploaded_gt.tif"
    shutil.copy2(ROOT_DIR / plume_scene["current_tif"], p_cur)
    shutil.copy2(ROOT_DIR / plume_scene["background_tif"], p_bg)
    shutil.copy2(ROOT_DIR / plume_scene["cloudmask_tif"], p_cm)
    shutil.copy2(ROOT_DIR / plume_scene["ground_truth_tif"], p_gt)

    res_plume = run_methane_inference(
        current_path=p_cur,
        background_path=p_bg,
        cloudmask_path=p_cm,
        wind_u=plume_scene["wind_u"],
        wind_v=plume_scene["wind_v"],
        ground_truth_path=p_gt,
        use_cache=False,
    )
    assert res_plume["ok"] is True
    assert res_plume["is_plume"] is True
    assert res_plume["verdict"] == "Possible methane plume, needs verification"
    assert res_plume["scene_score"] >= 0.5
    assert res_plume["plume_pixels"] >= 100
    assert res_plume["iou"] is not None and res_plume["iou"] > 0.4
    assert len(res_plume["pred_contours"]) >= 1
    assert res_plume["arrays"]["rgb"].ndim == 3
    assert res_plume["arrays"]["mbmp"].ndim == 2

    # Simulate uploading standalone GeoTIFFs for the no-plume scene
    n_dir = tmp_path / "no_plume_upload"
    n_dir.mkdir()
    n_cur = n_dir / "uploaded_current.tif"
    n_bg = n_dir / "uploaded_background.tif"
    n_cm = n_dir / "uploaded_cloudmask.tif"
    n_gt = n_dir / "uploaded_gt.tif"
    shutil.copy2(ROOT_DIR / clean_scene["current_tif"], n_cur)
    shutil.copy2(ROOT_DIR / clean_scene["background_tif"], n_bg)
    shutil.copy2(ROOT_DIR / clean_scene["cloudmask_tif"], n_cm)
    shutil.copy2(ROOT_DIR / clean_scene["ground_truth_tif"], n_gt)

    res_clean = run_methane_inference(
        current_path=n_cur,
        background_path=n_bg,
        cloudmask_path=n_cm,
        wind_u=clean_scene["wind_u"],
        wind_v=clean_scene["wind_v"],
        ground_truth_path=n_gt,
        use_cache=False,
    )
    assert res_clean["ok"] is True
    assert res_clean["is_plume"] is False
    assert res_clean["verdict"] == "No plume detected"
    assert res_clean["scene_score"] < 0.5
    assert res_clean["plume_pixels"] == 0


def test_recent_scan_sites_and_openmeteo_wind_math(monkeypatch):
    from datetime import datetime, timezone
    from unittest.mock import MagicMock

    from services.methane import (
        RECENT_SCAN_SITES,
        _fetch_openmeteo_wind_uv,
        _format_image_age,
    )

    assert len(RECENT_SCAN_SITES) >= 3
    acq = datetime(2026, 12, 15, 5, 12, tzinfo=timezone.utc)
    age_txt = _format_image_age(acq, now_utc=datetime(2026, 12, 16, 10, 12, tzinfo=timezone.utc))
    assert "1 day, 5 hours old" == age_txt

    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "hourly": {
            "time": ["2026-12-15T05:00"],
            "wind_speed_10m": [4.0],
            "wind_direction_10m": [270.0],  # blowing from West -> Eastward (+U)
        }
    }
    monkeypatch.setattr("services.methane.requests.get", lambda *a, **kw: mock_resp)
    u, v, src = _fetch_openmeteo_wind_uv(13.0285, 77.5197, acq)
    assert abs(u - 4.0) < 1e-6
    assert abs(v - 0.0) < 1e-6
    assert "Open-Meteo" in src


def test_recent_scan_calls_shared_inference_entrypoint(tmp_path, monkeypatch):
    import json
    from unittest.mock import patch

    from services.methane import run_recent_methane_scan

    scenes = get_verified_scenes()
    sample = next(s for s in scenes if not s["isplume"])

    slug_dir = tmp_path / "recent_scans" / "peenya_13.0285_77.5197_90d_20c"
    slug_dir.mkdir(parents=True)
    cur = slug_dir / "current.tif"
    bg = slug_dir / "background.tif"
    cm = slug_dir / "cloudmask.tif"
    shutil.copy2(ROOT_DIR / sample["current_tif"], cur)
    shutil.copy2(ROOT_DIR / sample["background_tif"], bg)
    shutil.copy2(ROOT_DIR / sample["cloudmask_tif"], cm)

    meta = {
        "ok": True,
        "site_name": "Peenya",
        "lat": 13.0285,
        "lon": 77.5197,
        "dataset": "COPERNICUS/S2_HARMONIZED",
        "target_tile": "S2A_MSIL1C_20261215T051221",
        "target_satellite": "S2A",
        "acquisition_utc": "2026-12-15T05:12:21+00:00",
        "percentage_clear": 98.5,
        "background_tile": "S2B_MSIL1C_20261128T051149",
        "background_utc": "2026-11-28T05:11:49+00:00",
        "current_tif": str(cur),
        "background_tif": str(bg),
        "cloudmask_tif": str(cm),
        "wind_u": sample["wind_u"],
        "wind_v": sample["wind_v"],
        "wind_source": "ECMWF/ERA5_LAND/HOURLY (20261215T05)",
    }
    (slug_dir / "scan_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    monkeypatch.setattr("services.methane.RECENT_SCAN_DIR", tmp_path / "recent_scans")
    monkeypatch.setattr("services.methane.get_gee_project", lambda: "test-proj")

    with patch("services.methane.run_methane_inference", wraps=run_methane_inference) as spy_inf:
        res = run_recent_methane_scan("Peenya", 13.0285, 77.5197, use_cache=True)
        assert spy_inf.call_count == 1

    assert res["ok"] is True
    assert res["verdict"] == "No plume detected"
    assert res["recent_scan_meta"]["target_tile"] == "S2A_MSIL1C_20261215T051221"
    assert "IST" in res["recent_scan_meta"]["acquisition_ist"]
    assert "old" in res["recent_scan_meta"]["image_age"]
