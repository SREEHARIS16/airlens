"""Split downloaded MARS-S2L test scenes into standalone upload-ready GeoTIFF sets in demo_samples/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import rasterio

ROOT_DIR = Path(__file__).resolve().parent.parent
MARS_DIR = ROOT_DIR / "MARS-S2L"
DEMO_DIR = ROOT_DIR / "demo_samples"
SCENES_JSON = MARS_DIR / "selected_benchmark_scenes.json"

BAND_NAMES = ("B02", "B03", "B04", "B08", "B11", "B12")


def _slugify(row: Dict[str, Any], idx: int) -> str:
    tag = "plume" if row["isplume"] else "no_plume"
    loc = str(row["location_name"]).replace("/", "_").replace(" ", "_")
    country = str(row["country"]).replace(" ", "_")
    return f"{idx + 1}_{tag}_{country}_{loc}"


def build_demo_samples() -> List[Dict[str, Any]]:
    if not SCENES_JSON.exists():
        raise FileNotFoundError(f"Missing selected scenes metadata: {SCENES_JSON}")

    scenes = json.loads(SCENES_JSON.read_text(encoding="utf-8"))
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, Any]] = []

    for idx, row in enumerate(scenes):
        slug = _slugify(row, idx)
        scene_dir = DEMO_DIR / slug
        scene_dir.mkdir(parents=True, exist_ok=True)

        s2_src_path = MARS_DIR / row["s2path"]
        cm_src_path = MARS_DIR / row["cloudmaskpath"]

        cur_out = scene_dir / "current.tif"
        bg_out = scene_dir / "background.tif"
        cm_out = scene_dir / "cloudmask.tif"
        gt_out = scene_dir / "ground_truth.tif"

        with rasterio.open(s2_src_path) as src:
            if src.count != 12:
                raise ValueError(
                    f"Expected 12 bands (6 current + 6 background) in {s2_src_path}, got {src.count}"
                )
            data = src.read()  # (12, H, W)
            profile = src.profile.copy()

        cur_profile = profile.copy()
        cur_profile.update(count=6)
        with rasterio.open(cur_out, "w", **cur_profile) as dst:
            dst.write(data[:6])
            for b_i, b_name in enumerate(BAND_NAMES, start=1):
                dst.set_band_description(b_i, b_name)

        bg_profile = profile.copy()
        bg_profile.update(count=6)
        with rasterio.open(bg_out, "w", **bg_profile) as dst:
            dst.write(data[6:12])
            for b_i, b_name in enumerate(BAND_NAMES, start=1):
                dst.set_band_description(b_i, b_name)

        with rasterio.open(cm_src_path) as cm_src:
            cm_arr = cm_src.read(1)
            cm_prof = cm_src.profile.copy()
            cm_prof.update(count=1)
        with rasterio.open(cm_out, "w", **cm_prof) as dst:
            dst.write(cm_arr, 1)

        if row.get("isplume") and row.get("plumepath"):
            gt_src_path = MARS_DIR / row["plumepath"]
            with rasterio.open(gt_src_path) as gt_src:
                gt_arr = (gt_src.read(1) > 0).astype(np.uint8)
                gt_prof = gt_src.profile.copy()
                gt_prof.update(count=1, dtype="uint8")
        else:
            gt_arr = np.zeros_like(cm_arr, dtype=np.uint8)
            gt_prof = cm_prof.copy()
            gt_prof.update(count=1, dtype="uint8")

        with rasterio.open(gt_out, "w", **gt_prof) as dst:
            dst.write(gt_arr, 1)

        meta = {
            "slug": slug,
            "id_loc_image": row["id_loc_image"],
            "location_name": row["location_name"],
            "country": row["country"],
            "sector": row.get("sector", "Oil and Gas"),
            "satellite": row["satellite"],
            "tile": row["tile"],
            "tile_date": row["tile_date"],
            "lat": row["lat"],
            "lon": row["lon"],
            "isplume": bool(row["isplume"]),
            "ch4_fluxrate": float(row.get("ch4_fluxrate") or 0.0),
            "wind_u": float(row["wind_u"]),
            "wind_v": float(row["wind_v"]),
            "percentage_clear": float(row.get("percentage_clear", 100.0)),
            "current_tif": str(cur_out.relative_to(ROOT_DIR)).replace("\\", "/"),
            "background_tif": str(bg_out.relative_to(ROOT_DIR)).replace("\\", "/"),
            "cloudmask_tif": str(cm_out.relative_to(ROOT_DIR)).replace("\\", "/"),
            "ground_truth_tif": str(gt_out.relative_to(ROOT_DIR)).replace("\\", "/"),
        }
        (scene_dir / "metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        manifest.append(meta)

    (DEMO_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    items = build_demo_samples()
    print(f"Prepared {len(items)} demo sample sets in {DEMO_DIR}:")
    for item in items:
        print(
            f"  - {item['slug']} | {item['country']} ({item['location_name']}) | "
            f"plume={item['isplume']} | wind=({item['wind_u']:.2f}, {item['wind_v']:.2f})"
        )
