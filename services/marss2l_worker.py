"""Isolated worker script run inside .venv_marss2l for official MARS-S2L inference."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import rasterio
import torch
from skimage import measure
from georeader.geotensor import GeoTensor
from marss2l.mars_sentinel2.plume_detection_model import (
    BANDS_S2L_MODEL_S2,
    MARSS2LModel,
    MODELS,
)
from marss2l.mbmp_torch import to_mbmp

EXPECTED_BANDS = BANDS_S2L_MODEL_S2  # ["B02", "B03", "B04", "B08", "B11", "B12"]
MIN_DIM = 64


class InputValidationError(ValueError):
    """Raised when uploaded or provided GeoTIFF inputs fail MARS-S2L validation."""


def _validate_geotiff(
    path: Path,
    role: str,
    expected_bands: int,
    ref_shape: Optional[Tuple[int, int]] = None,
    ref_crs: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate file is a readable GeoTIFF with expected bands, CRS, and matching shape."""
    if not path.exists():
        raise InputValidationError(f"{role} file does not exist: {path}")

    ext = path.suffix.lower()
    if ext not in (".tif", ".tiff"):
        raise InputValidationError(
            f"{role} file '{path.name}' has extension '{ext or '(none)'}'. "
            "MARS-S2L requires georeferenced GeoTIFF (.tif/.tiff) files — standard JPG/PNG images "
            "lack the 6 multispectral TOA bands (B02, B03, B04, B08, B11, B12) and spatial CRS."
        )

    try:
        with rasterio.open(path) as src:
            count = int(src.count)
            height = int(src.height)
            width = int(src.width)
            crs_str = src.crs.to_string() if src.crs is not None else None
            transform = src.transform
            descriptions = list(src.descriptions or ())
    except Exception as exc:
        raise InputValidationError(
            f"{role} file '{path.name}' could not be opened as a valid GeoTIFF: {exc}"
        ) from exc

    if crs_str is None:
        raise InputValidationError(
            f"{role} GeoTIFF '{path.name}' has no Coordinate Reference System (CRS). "
            "Georeferenced imagery with a valid CRS is required."
        )

    if count != expected_bands:
        band_hint = (
            f"Expected {expected_bands} bands ({', '.join(EXPECTED_BANDS)})"
            if expected_bands == 6
            else f"Expected {expected_bands} band"
        )
        raise InputValidationError(
            f"{role} GeoTIFF '{path.name}' has {count} band(s). {band_hint}."
        )

    if height < MIN_DIM or width < MIN_DIM:
        raise InputValidationError(
            f"{role} GeoTIFF '{path.name}' is too small ({height}x{width}). "
            f"Minimum spatial size is {MIN_DIM}x{MIN_DIM} pixels."
        )

    if ref_shape is not None and (height, width) != ref_shape:
        raise InputValidationError(
            f"{role} GeoTIFF '{path.name}' has dimensions {height}x{width}, "
            f"which does not match Current image dimensions {ref_shape[0]}x{ref_shape[1]}."
        )

    if ref_crs is not None and crs_str != ref_crs:
        raise InputValidationError(
            f"{role} GeoTIFF '{path.name}' has CRS '{crs_str}', "
            f"which does not match Current image CRS '{ref_crs}'."
        )

    return {
        "count": count,
        "height": height,
        "width": width,
        "crs": crs_str,
        "transform": transform,
        "descriptions": descriptions,
    }


def _resolve_weights_file(weights_path: Path) -> Path:
    """Ensure checkpoint loads cleanly even if PyTorch >=2.6 defaults weights_only=True."""
    if not weights_path.exists():
        raise FileNotFoundError(f"MARS-S2L weights file not found: {weights_path}")

    try:
        torch.load(str(weights_path), map_location="cpu", weights_only=True)
        return weights_path
    except Exception:
        fixed_path = weights_path.parent / f"{weights_path.name}_onlyweights.pt"
        if not fixed_path.exists():
            ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
            state = {"model_state_dict": ckpt["model_state_dict"]}
            torch.save(state, str(fixed_path))
        return fixed_path


def _to_rgb_uint8(s2_6bands: np.ndarray) -> np.ndarray:
    """Build true-color RGB uint8 (H, W, 3) from 6-band [B02, B03, B04, B08, B11, B12]."""
    rgb = np.stack([s2_6bands[2], s2_6bands[1], s2_6bands[0]], axis=-1).astype(np.float32)
    valid = np.isfinite(rgb) & (rgb > 0)
    if np.any(valid):
        lo = float(np.percentile(rgb[valid], 2))
        hi = float(np.percentile(rgb[valid], 98))
    else:
        lo, hi = 0.0, 3000.0
    if hi <= lo:
        hi = lo + 1.0
    scaled = np.clip((rgb - lo) / (hi - lo), 0.0, 1.0)
    # Mild gamma stretch for crisp visual readability
    scaled = np.power(scaled, 1.0 / 1.25)
    return (scaled * 255.0).astype(np.uint8)


def _compute_mbmp_map(
    curr_6bands: np.ndarray, bg_6bands: np.ndarray, validmask: np.ndarray
) -> np.ndarray:
    """Compute official MBMP enhancement map using marss2l.mbmp_torch.to_mbmp."""
    t_curr = torch.tensor(curr_6bands.astype(np.float32) / 5000.0)
    t_bg = torch.tensor(bg_6bands.astype(np.float32) / 5000.0)
    pair = torch.cat([t_curr, t_bg], dim=0)
    mbmp = to_mbmp(
        pair,
        b11_index=4,
        b12_index=5,
        b11_index_prev=10,
        b12_index_prev=11,
    ).numpy()
    mbmp = np.where(validmask.astype(bool), mbmp, np.nan)
    return mbmp.astype(np.float32)


def _extract_contours(mask: np.ndarray) -> list:
    """Extract [x_coords, y_coords] polygon outlines around binary mask regions."""
    if mask is None or not np.any(mask > 0):
        return []
    raw_contours = measure.find_contours(mask.astype(np.float32), level=0.5)
    out = []
    for c in raw_contours:
        # find_contours returns (row, col); Plotly image x=col, y=row
        out.append({"x": c[:, 1].round(2).tolist(), "y": c[:, 0].round(2).tolist()})
    return out


def run_inference(
    current_path: Path,
    background_path: Path,
    cloudmask_path: Path,
    wind_u: float,
    wind_v: float,
    weights_path: Path,
    out_dir: Path,
    ground_truth_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate inputs, run official MARSS2LModel.predict, and write outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)

    cur_info = _validate_geotiff(current_path, "Current Sentinel-2 image", expected_bands=6)
    ref_shape = (cur_info["height"], cur_info["width"])
    ref_crs = cur_info["crs"]

    _validate_geotiff(
        background_path,
        "Background Sentinel-2 image",
        expected_bands=6,
        ref_shape=ref_shape,
        ref_crs=ref_crs,
    )
    _validate_geotiff(
        cloudmask_path,
        "Cloud mask",
        expected_bands=1,
        ref_shape=ref_shape,
        ref_crs=ref_crs,
    )
    if ground_truth_path is not None:
        _validate_geotiff(
            ground_truth_path,
            "Ground-truth plume mask",
            expected_bands=1,
            ref_shape=ref_shape,
            ref_crs=ref_crs,
        )

    if not np.isfinite(wind_u) or not np.isfinite(wind_v):
        raise InputValidationError("Wind U and V components must be finite numbers (m/s).")

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = MODELS["MARS-S2L"]
    resolved_weights = _resolve_weights_file(weights_path)

    model = MARSS2LModel(
        bands=cfg["bands"],
        device=device,
        wind=cfg["wind"],
        multipass=cfg["multipass"],
        norm_data=cfg["norm_data"],
        cloud_mask=cfg["cloud_mask"],
        cat_mbmp=cfg["cat_mbmp"],
        norm_wind=cfg["norm_wind"],
        threshold_prediction=cfg["threshold_prediction"],
        threshold_pixels=cfg["threshold_pixels"],
        architecture="UnetOriginal",
        weights=str(resolved_weights),
        film_dict_mapping=None,
        film_train_zero_id=cfg["film_train_zero_id"],
    )

    gt_cur = GeoTensor.load_file(str(current_path))
    gt_bg = GeoTensor.load_file(str(background_path))
    gt_cm_raw = GeoTensor.load_file(str(cloudmask_path))
    if len(gt_cm_raw.shape) == 3 and gt_cm_raw.shape[0] == 1:
        cm_vals = gt_cm_raw.values[0]
    else:
        cm_vals = gt_cm_raw.values

    # Official MARS-S2L dataset convention: cloudmask == 0 means clear/valid pixel
    validmask_arr = (cm_vals == 0).astype(np.uint8)
    validmask_gt = GeoTensor(
        validmask_arr,
        transform=gt_cur.transform,
        crs=gt_cur.crs,
        fill_value_default=0,
    )

    wind_vec = np.array([float(wind_u), float(wind_v)], dtype=np.float32)
    binary_mask_gt, scene_score, is_plume, continuous_gt = model.predict(
        image_predict=gt_cur,
        background_image=gt_bg,
        wind_vector=wind_vec,
        validmask=validmask_gt,
        location_name=None,
    )
    elapsed_s = time.perf_counter() - t0

    pred_mask = binary_mask_gt.values.astype(np.uint8)
    prob_map = continuous_gt.values.astype(np.float32)
    rgb_img = _to_rgb_uint8(gt_cur.values)
    mbmp_map = _compute_mbmp_map(gt_cur.values, gt_bg.values, validmask_arr)
    pred_contours = _extract_contours(pred_mask)

    transform = cur_info["transform"]
    pixel_area_m2 = abs(float(transform.a * transform.e))
    plume_pixels = int(pred_mask.sum())
    plume_area_m2 = plume_pixels * pixel_area_m2
    plume_area_km2 = plume_area_m2 / 1_000_000.0
    clear_pct = float(validmask_arr.mean() * 100.0)

    gt_metrics: Dict[str, Any] = {
        "has_ground_truth": False,
        "gt_pixels": None,
        "iou": None,
        "tp": None,
        "fp": None,
        "fn": None,
    }
    arrays_to_save: Dict[str, np.ndarray] = {
        "rgb": rgb_img,
        "mbmp": mbmp_map,
        "pred_mask": pred_mask,
        "prob_map": prob_map,
        "validmask": validmask_arr,
    }

    if ground_truth_path is not None:
        with rasterio.open(ground_truth_path) as gt_src:
            gt_raw = gt_src.read(1)
        gt_bin = (gt_raw > 0).astype(np.uint8)
        pred_bin = (pred_mask > 0).astype(np.uint8)
        tp = int(np.sum((pred_bin == 1) & (gt_bin == 1)))
        fp = int(np.sum((pred_bin == 1) & (gt_bin == 0)))
        fn = int(np.sum((pred_bin == 0) & (gt_bin == 1)))
        union = tp + fp + fn
        iou = float(tp / union) if union > 0 else None
        gt_metrics = {
            "has_ground_truth": True,
            "gt_pixels": int(gt_bin.sum()),
            "iou": round(iou, 4) if iou is not None else None,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "gt_contours": _extract_contours(gt_bin),
        }
        arrays_to_save["gt_mask"] = gt_bin

    npz_path = out_dir / "result.npz"
    np.savez_compressed(str(npz_path), **arrays_to_save)

    verdict = (
        "Possible methane plume, needs verification"
        if bool(is_plume)
        else "No plume detected"
    )

    summary = {
        "ok": True,
        "device": str(device),
        "crs": ref_crs,
        "height": cur_info["height"],
        "width": cur_info["width"],
        "clear_pct": round(clear_pct, 2),
        "wind_u": float(wind_u),
        "wind_v": float(wind_v),
        "scene_score": round(float(scene_score), 4),
        "is_plume": bool(is_plume),
        "verdict": verdict,
        "plume_pixels": plume_pixels,
        "pixel_area_m2": round(pixel_area_m2, 2),
        "plume_area_m2": round(plume_area_m2, 1),
        "plume_area_km2": round(plume_area_km2, 4),
        "processing_time_s": round(elapsed_s, 3),
        "pred_contours": pred_contours,
        "npz_path": str(npz_path),
        **gt_metrics,
    }
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MARS-S2L inference in isolated env.")
    parser.add_argument("--current", required=True)
    parser.add_argument("--background", required=True)
    parser.add_argument("--cloudmask", required=True)
    parser.add_argument("--wind-u", type=float, required=True)
    parser.add_argument("--wind-v", type=float, required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ground-truth", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        summary = run_inference(
            current_path=Path(args.current),
            background_path=Path(args.background),
            cloudmask_path=Path(args.cloudmask),
            wind_u=args.wind_u,
            wind_v=args.wind_v,
            weights_path=Path(args.weights),
            out_dir=out_dir,
            ground_truth_path=Path(args.ground_truth) if args.ground_truth else None,
        )
        print(json.dumps(summary))
        return 0
    except Exception as exc:
        err = {"ok": False, "error": str(exc)}
        (out_dir / "result.json").write_text(json.dumps(err, indent=2), encoding="utf-8")
        print(json.dumps(err))
        return 1


if __name__ == "__main__":
    sys.exit(main())
