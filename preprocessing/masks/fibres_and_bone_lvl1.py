"""Level-1 descriptors. Pixel parameters refer to reference_level.
Run from the repository root: python -m preprocessing.masks.fibres_and_bone_lvl1
The supplied YAML uses level-0 top-left coordinates from ratiopath.grid_tiles.
"""
import hydra
import mlflow
import numpy as np
import openslide
import pandas as pd
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
import concurrent.futures
import time
import multiprocessing
import math
import json
import traceback
import hashlib
from datetime import datetime, timezone
from uuid import uuid4
from multiprocessing.util import Finalize
from PIL import Image
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from rationai.staining import ColorConversion, ConversionDirection, convert_color
from scipy.ndimage import convolve
from skimage.color import rgb2hsv
from skimage.filters import threshold_yen
from skimage.measure import label, regionprops
from skimage.transform import resize
from skimage.morphology import (
    binary_dilation, closing, diameter_opening, disk, opening, 
    reconstruction, remove_small_objects, skeletonize
)
Image.MAX_IMAGE_PIXELS = None
STAIN_VECTORS = (
    (0.21408769, 0.85171735, 0.4782719),
    (0.748963, 0.6062903, 0.26733226),
    (0.26814755, 0.57031375, 0.77642715),
)
RGB2FRFBDAB = ColorConversion.from_stain_vectors(*STAIN_VECTORS, conversion_direction=ConversionDirection.RGB2STAIN)
# Each spawned process owns at most one OpenSlide handle.
_worker_slide = None
_worker_slide_path = None
_worker_mpp = None

def close_worker_slide() -> None:
    global _worker_slide, _worker_slide_path, _worker_mpp
    slide = _worker_slide
    _worker_slide = _worker_slide_path = _worker_mpp = None
    if slide is not None:
        slide.close()

def init_worker() -> None:
    Finalize(None, close_worker_slide, exitpriority=10)

def geometry(slide, x: float, y: float, params: dict) -> dict:
    level = int(params["level"])
    reference = int(params["reference_level"])
    coordinate_level = int(params["coordinate_level"])
    for value in (level, reference, coordinate_level):
        if not 0 <= value < slide.level_count:
            raise ValueError(f"Level {value} unavailable; slide has {slide.level_count} levels")
    ds = float(slide.level_downsamples[level])
    ref_ds = float(slide.level_downsamples[reference])
    coord_ds = float(slide.level_downsamples[coordinate_level])
    if not all(math.isfinite(v) and v > 0 for v in (ds, ref_ds, coord_ds)):
        raise ValueError("Invalid slide downsample factors")
    q = ds / ref_ds
    size = params["size"]
    size = max(1, int(round(params["reference_size"] / q))) if size is None else int(size)
    x0, y0 = float(x) * coord_ds, float(y) * coord_ds
    if not all(math.isfinite(v) for v in (x0, y0)):
        raise ValueError("Coordinates must be finite")
    if params["coordinate_origin"] == "center":
        x0 -= size * ds / 2
        y0 -= size * ds / 2
    elif params["coordinate_origin"] != "top_left":
        raise ValueError("coordinate_origin must be center or top_left")
    return {"level": level, "downsample": ds, "scale_ratio": q,
            "size_px": size, "read_x0": int(round(x0)), "read_y0": int(round(y0))}

def effective_params(params: dict, q: float) -> dict:
    """Round only at the actual processing resolution, not twice."""
    result = dict(params)
    result["diameter_threshold"] = max(1, int(round(params["box_diagonal"] / q)))
    pre_open = params.get("pre_opening_radius", 1)
    if isinstance(pre_open, bool) or not isinstance(pre_open, (int, float)) or not math.isfinite(pre_open) or pre_open < 0:
        raise ValueError("pre_opening_radius must be finite and nonnegative")
    # A positive subpixel radius is represented by the smallest nontrivial disk.
    result["pre_opening_radius"] = max(1, int(round(pre_open / q))) if pre_open > 0 else 0
    result["minimum_smooth_px"] = max(1, int(round(2 / q)))
    yen_mult = params.get("yen_mult", 1.25)
    if isinstance(yen_mult, bool) or not isinstance(yen_mult, (int, float)) or not math.isfinite(yen_mult) or yen_mult <= 0:
        raise ValueError("yen_mult must be finite and positive")
    result["yen_mult"] = yen_mult
    smooth_px = params.get("smooth_px")
    if smooth_px is not None:
        if isinstance(smooth_px, bool) or not isinstance(smooth_px, (int, float)) or not math.isfinite(smooth_px) or smooth_px < 0:
            raise ValueError("smooth_px must be finite and nonnegative, or null")
        result["smooth_px"] = max(0, int(round(smooth_px / q)))
    for key in ("bone_radius", "max_reconstruction_dist_px"):
        result[key] = max(0, int(round(params[key] / q)))
    for key in ("min_bone_size_px", "min_area_px"):
        result[key] = max(1, int(math.ceil(params[key] / q**2)))
    return result

def read_patch(slide_path: str, x: float, y: float, params: dict):
    global _worker_slide, _worker_slide_path, _worker_mpp
    if _worker_slide is None or _worker_slide_path != slide_path:
        close_worker_slide()
        _worker_slide = openslide.OpenSlide(slide_path)
        _worker_slide_path = slide_path
        try:
            _worker_mpp = float(_worker_slide.properties["openslide.mpp-x"])
            if not np.isfinite(_worker_mpp) or _worker_mpp <= 0:
                raise ValueError("openslide.mpp-x must be finite and positive")
        except Exception:
            close_worker_slide()
            raise
    info = geometry(_worker_slide, x, y, params)
    try:
        region = _worker_slide.read_region(
            (info["read_x0"], info["read_y0"]), info["level"],
            (info["size_px"], info["size_px"])
        )
    except openslide.OpenSlideError:
        # OpenSlide errors latch: discard the handle before the next task.
        close_worker_slide()
        raise
    patch = Image.new("RGB", region.size, "white")
    patch.paste(region, mask=region.split()[3])
    return patch, _worker_mpp * info["downsample"], info

def normalise(channel: np.ndarray, percentile: float = 99.5) -> np.ndarray:
    positive = np.clip(channel, 0, None)
    v_max = float(np.percentile(positive, percentile))
    if v_max <= 1e-6: return np.zeros_like(positive, dtype=np.float32)
    return np.clip(positive / v_max, 0.0, 1.0)
def extract_channels(patch: Image.Image) -> dict[str, np.ndarray]:
    rgb_arr = np.asarray(patch)
    deconv = convert_color(rgb_arr, RGB2FRFBDAB, keep_negative_values=True)
    fb_norm = normalise(deconv[1], percentile=99.5)
    hsv = rgb2hsv(rgb_arr)
    brightness_inv = 1.0 - hsv[..., 2].astype(np.float32)
    return {"fast_blue": fb_norm, "hsb_brightness_inverted": brightness_inv}
def extract_bone_mask(filtered_channel: np.ndarray, bone_radius: int = 80, marker_threshold: float = 0.25, mask_threshold: float = 0.15, max_reconstruction_dist_px: int = 25, min_bone_size_px: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    # Already reading the requested pyramid level: avoid another 4x reduction.
    scale = 1.0
    h, w = filtered_channel.shape
    small_shape = (int(h * scale), int(w * scale))
    small_channel = resize(filtered_channel, small_shape, anti_aliasing=False)
    small_bone_radius = max(0, int(bone_radius * scale))
    small_max_dist = max(0, int(max_reconstruction_dist_px * scale))
    small_min_bone = max(1, int(min_bone_size_px * (scale**2)))
    
    opened_gray = opening(small_channel, disk(small_bone_radius))
    seed_marker = opened_gray > marker_threshold
    if not seed_marker.any(): return np.zeros_like(filtered_channel, dtype=bool), None
    
    raw_tissue_mask = small_channel > mask_threshold
    allowed_zone = binary_dilation(seed_marker, disk(small_max_dist))
    constrained_mask = raw_tissue_mask & allowed_zone
    reconstructed = reconstruction(seed=seed_marker.astype(np.uint8), mask=constrained_mask.astype(np.uint8), method="dilation").astype(bool)
    small_bone_mask = remove_small_objects(reconstructed, min_size=small_min_bone)
    
    return resize(small_bone_mask, (h, w), order=0, preserve_range=True, anti_aliasing=False).astype(bool), None
def drop_round_by_roundness(mask: np.ndarray, max_roundness: float = 0.60, smooth_px: int = 5, min_area_px: int = 15, pre_opening_radius: int = 0) -> tuple[np.ndarray, dict]:
    """Original COMBINED filter: smooth each component only for measuring shape."""
    if pre_opening_radius > 0:
        mask = opening(mask, disk(pre_opening_radius))
    labelled_mask = label(mask)
    regions = regionprops(labelled_mask)
    keep_labels = np.zeros(int(labelled_mask.max()) + 1, dtype=bool)
    footprint = disk(smooth_px, decomposition="sequence") if smooth_px > 0 else None
    dropped = tiny = 0
    for region in regions:
        if region.area < min_area_px:
            tiny += 1
            continue
        component = region.image
        if footprint is not None:
            component = closing(np.pad(component, smooth_px + 2), footprint)
        smoothed = regionprops(component.astype(int))
        if not smoothed:
            continue
        area = float(smoothed[0].area)
        perimeter = float(smoothed[0].perimeter_crofton)
        roundness = 4.0 * np.pi * area / max(perimeter**2, 1e-6)
        if roundness <= max_roundness:
            keep_labels[region.label] = True
        else:
            dropped += 1
    # Retain original component pixels, not the closing used to measure roundness.
    return keep_labels[labelled_mask], {"dropped": dropped, "tiny": tiny}
def extract_descriptors(clean_fibres_mask: np.ndarray, valid_tissue_area: float) -> dict[str, float]:
    skeleton = skeletonize(clean_fibres_mask)
    filtered = convolve(skeleton.astype(np.uint8), np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]]), mode='constant', cval=0)
    regions = regionprops(label(clean_fibres_mask))
    areas = [r.area for r in regions] if regions else []
    return {
        "fiber_ratio": float(np.sum(clean_fibres_mask) / max(valid_tissue_area, 1.0)),
        "skeleton_length": float(np.sum(skeleton)),
        "intersections": float(np.max(label(filtered >= 13, connectivity=2))),
        "max_component_size": float(np.max(areas)) if areas else 0.0,
        "median_component_size": float(np.median(areas)) if areas else 0.0
    }
def save_clean_fibres_png(mask: np.ndarray, task: dict, info: dict, directory: str) -> str:
    """Save an 8-bit binary mask: white fibres, black background, native size."""
    slide_key = hashlib.sha256(str(task["slide_id"]).encode("utf-8")).hexdigest()[:16]
    filename = (f"fibres_clean_{slide_key}_x{task['x']}_y{task['y']}_"
                f"level{info['level']}_tile{task['tile_index']}.png")
    path = Path(directory) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255).save(path)
    return str(path)

def process_single_tile(task: dict, params: dict):
    slide_path, x, y = task["path"], task["x"], task["y"]
    
    timings = {}
    started = time.perf_counter()
    stage = "read_patch"
    try:
        patch, mpp, info = read_patch(slide_path, x, y, params)
        stage = "effective_params"
        params = effective_params(params, info["scale_ratio"])
        timings["read_seconds"] = time.perf_counter() - started
        compute_started = time.perf_counter()
        stage = "extract_channels"
        stage_started = time.perf_counter()
        channels = extract_channels(patch)
        timings["channels_seconds"] = time.perf_counter() - stage_started
        
        stage = "opening"
        stage_started = time.perf_counter()
        diameter = params["diameter_threshold"]
        hsb_filtered = diameter_opening(channels["hsb_brightness_inverted"], diameter_threshold=diameter, connectivity=1)
        fb_filtered = diameter_opening(channels["fast_blue"], diameter_threshold=diameter, connectivity=1)
        timings["opening_seconds"] = time.perf_counter() - stage_started
        stage_started = time.perf_counter()
        stage = "extract_bone_mask"
        bone_mask, _ = extract_bone_mask(hsb_filtered, params["bone_radius"], params["marker_th"], params["mask_th"], params["max_reconstruction_dist_px"], params["min_bone_size_px"])
        
        timings["bone_seconds"] = time.perf_counter() - stage_started
        raw_tissue_mask = hsb_filtered > params["mask_th"]
        tissue_no_bone = raw_tissue_mask & (~bone_mask)
        valid_tissue_area = float(np.sum(tissue_no_bone))
        diagnostic = {"slide_id": task["slide_id"], "x": x, "y": y, **info,
                      "mpp": mpp, "tissue_fraction": float(raw_tissue_mask.mean()),
                      "bone_overlap_fraction": float((raw_tissue_mask & bone_mask).mean()),
                      "remaining_fraction": float(tissue_no_bone.mean()),
                      **{f"effective_{key}": params[key] for key in
                         ("diameter_threshold", "pre_opening_radius", "bone_radius", "max_reconstruction_dist_px",
                          "min_bone_size_px", "min_area_px")}}
        if valid_tissue_area == 0 or tissue_no_bone.mean() < params["min_valid_tissue_fraction"]:
            reason = ("low_tissue_before_bone" if raw_tissue_mask.mean() < params["min_valid_tissue_fraction"]
                      or not raw_tissue_mask.any() else "low_tissue_after_bone")
            diagnostic.update(status="skipped", reason=reason)
            timings["compute_seconds"] = time.perf_counter() - compute_started
            return {"status": "skipped", "timings": timings, "diagnostic": diagnostic}
            
        stage_started = time.perf_counter()
        stage = "threshold_yen"
        non_bone_pixels_fb = fb_filtered[~bone_mask]
        base_yen = float(threshold_yen(non_bone_pixels_fb, nbins=params["nbins"])) if non_bone_pixels_fb.size > 0 and np.ptp(non_bone_pixels_fb) > 1e-5 else 0.0
        
        timings["yen_seconds"] = time.perf_counter() - stage_started
        stage_started = time.perf_counter()
        stage = "fibre_morphology"
        applied_yen = base_yen * params["yen_mult"]
        candidate_fibres = (fb_filtered > applied_yen) & (~bone_mask)
        smooth_px = params.get("smooth_px")
        if smooth_px is None:
            smooth_px = max(params["minimum_smooth_px"], int(round(0.4 * params["nucleus_um"] / mpp)))
        clean_fibres, filter_counts = drop_round_by_roundness(
            candidate_fibres, params["fixed_roundness"], smooth_px,
            params["min_area_px"], params["pre_opening_radius"],
        )
        timings["fibre_morphology_seconds"] = time.perf_counter() - stage_started
        # The reference filter permits FastBlue-positive fibres outside the HSB
        # tissue threshold. Include those pixels in the tissue denominator too.
        valid_tissue_area = float(np.count_nonzero(tissue_no_bone | clean_fibres))
        stage = "extract_descriptors"
        stage_started = time.perf_counter()
        descriptors = (extract_descriptors(clean_fibres, valid_tissue_area)
                       if params.get("compute_descriptors", True) else {})
        timings["descriptors_seconds"] = time.perf_counter() - stage_started
        diagnostic.update(status="ok", reason="", yen_threshold=base_yen,
                          applied_yen_threshold=applied_yen, yen_mult=params["yen_mult"],
                          dropped_components=filter_counts["dropped"], tiny_components=filter_counts["tiny"],
                          smooth_px=smooth_px, fibre_pixels=int(clean_fibres.sum()))
        png_path = None
        stage_started = time.perf_counter()
        if params.get("clean_fibres_png_dir") and not params.get("return_clean_mask", False):
            stage = "save_clean_fibres_png"
            png_path = save_clean_fibres_png(clean_fibres, task, info, params["clean_fibres_png_dir"])
            diagnostic["clean_fibres_png"] = Path(png_path).name
        
        timings["mask_output_seconds"] = time.perf_counter() - stage_started
        timings["compute_seconds"] = time.perf_counter() - compute_started
        return {"clean_mask": clean_fibres if params.get("return_clean_mask", False) else None, "status": "ok", "timings": timings, "diagnostic": diagnostic, "png_path": png_path,
                "result": {"slide_id": task["slide_id"], "x": x, "y": y, **info,
                           "mpp": mpp, "valid_tissue_area": valid_tissue_area,
                           "valid_tissue_area_um2": valid_tissue_area * mpp**2, **descriptors}}
    except Exception as e:
        return {"status": "error", "error": {
            **task, "stage": stage, "error_type": type(e).__name__,
            "message": str(e), "traceback": traceback.format_exc()}}
@with_cli_args(["+preprocessing=fibres_and_bone_lvl1"])
@hydra.main(config_path="../../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    run_key = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex
    out_dir = Path(config.out_dir).resolve() / f"level_{int(config.params.level)}" / run_key
    out_dir.mkdir(parents=True, exist_ok=False)
    config.out_dir = str(out_dir)
    print(f"Output directory: {out_dir}", flush=True)
    params = OmegaConf.to_container(config.params, resolve=True, throw_on_missing=True)
    # Workers only write files; the parent uploads them into this run's MLflow artifacts.
    params["clean_fibres_png_dir"] = (
        str((out_dir / "fibres_clean").resolve()) if config.get("save_clean_fibres_png", True) else None
    )
    required_numeric = (
        "level", "reference_level", "coordinate_level", "reference_size", "nbins",
        "box_diagonal", "bone_radius", "max_reconstruction_dist_px",
        "min_bone_size_px", "min_area_px", "nucleus_um", "marker_th", "mask_th",
        "fixed_roundness", "min_valid_tissue_fraction",
    )
    for key in required_numeric:
        value = params.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"params.{key} must be a finite number; got {value!r}. "
                             "Only params.size and params.smooth_px may be null among numeric params.")
    effective_params(params, 1.0)  # Validate optional morphology parameters before submitting tasks.
    resolved_path = out_dir / "resolved_config.yaml"
    OmegaConf.save(config, resolved_path, resolve=True)
    logger.log_artifact(str(resolved_path))
    workers = int(config.num_workers)
    limit = config.tile_limit
    if workers < 1 or (limit is not None and int(limit) < 1):
        raise ValueError("num_workers and tile_limit must be positive (or tile_limit=null)")
    if params["size"] is not None and int(params["size"]) < 1:
        raise ValueError("size must be positive or null")
    if not 0 <= params["mask_th"] <= params["marker_th"] <= 1:
        raise ValueError("Require 0 <= mask_th <= marker_th <= 1")
    if not 0 <= params["min_valid_tissue_fraction"] <= 1:
        raise ValueError("min_valid_tissue_fraction must be in [0, 1]")
    if params["reference_size"] < 1 or params["nbins"] < 2:
        raise ValueError("reference_size must be positive and nbins >= 2")
    for key in ("box_diagonal", "bone_radius", "max_reconstruction_dist_px",
                "min_bone_size_px", "min_area_px", "nucleus_um"):
        if not math.isfinite(params[key]) or params[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if config.input_min_tissue_fraction is not None and not 0 <= config.input_min_tissue_fraction <= 1:
        raise ValueError("input_min_tissue_fraction must be in [0, 1] or null")
    local_tiles = mlflow.artifacts.download_artifacts(config.tiles_uri)
    local_slides = mlflow.artifacts.download_artifacts(config.slides_uri)
    df_tiles = pd.read_parquet(local_tiles)
    df_slides = pd.read_parquet(local_slides)[["id", "path"]]
    counts = {"input_tiles": len(df_tiles)}
    slide_stem = config.slide_stem
    if not isinstance(slide_stem, str) or not slide_stem.strip():
        raise ValueError("slide_stem must be a nonempty exact slide filename stem")
    selected_slides = df_slides[
        df_slides["path"].map(lambda path: Path(str(path)).stem == slide_stem)
    ]
    if len(selected_slides) != 1:
        raise ValueError(f"Expected one slide named {slide_stem}, found {len(selected_slides)}")
    df_tiles = df_tiles[df_tiles["slide_id"].isin(selected_slides["id"])]
    if df_tiles.empty:
        raise ValueError(f"No stored tiles found for {slide_stem}")
    counts["slide_tiles"] = len(df_tiles)
    print(f"Selected slide: {slide_stem}; stored tiles={len(df_tiles)}", flush=True)
    threshold = config.input_min_tissue_fraction
    if threshold is not None and "tissue_percentage" in df_tiles.columns:
        fractions = pd.to_numeric(df_tiles["tissue_percentage"], errors="raise")
        if not fractions.dropna().between(0, 1).all():
            raise ValueError("tissue_percentage must use fractions [0, 1], not percentages [0, 100]")
        df_tiles = df_tiles[fractions > float(threshold)]
    counts["after_tissue_prefilter"] = len(df_tiles)
    df_merged = pd.merge(
        df_tiles, selected_slides,
        left_on="slide_id", right_on="id", validate="many_to_one", how="left",
    )
    if df_merged["path"].isna().any():
        raise ValueError("Some selected slide_id values have no slide path")
    if limit is not None:
        df_merged = df_merged.head(int(limit))
    # Group only the selected tiles, preserving the original selection.
    df_merged = df_merged.sort_values("path", kind="stable")
    tasks = (
        {"slide_id": str(r.slide_id), "path": str(r.path), "x": float(r.x), "y": float(r.y), "tile_index": i}
        for i, r in enumerate(df_merged.itertuples(index=False))
    )
    total_tasks = len(df_merged)
    results, errors = [], []
    diagnostics = []
    counts["selected_tiles"] = total_tasks
    print(f"Selection: {counts}; level={params['level']}; coordinates="
          f"{params['coordinate_origin']} at level {params['coordinate_level']}", flush=True)
    skipped = completed = 0
    timings = {"read_seconds": 0.0, "compute_seconds": 0.0}
    started = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=init_worker,
    ) as executor:
        # Bound pending work instead of submitting the whole dataset at once.
        pending = set()
        for _ in range(workers * 2):
            task = next(tasks, None)
            if task is None:
                break
            pending.add(executor.submit(process_single_tile, task, params))
        while pending:
            done, pending = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                outcome = future.result()
                completed += 1
                if "diagnostic" in outcome:
                    diagnostics.append(outcome["diagnostic"])
                for key, value in outcome.get("timings", {}).items():
                    timings[key] = timings.get(key, 0.0) + value
                if outcome["status"] == "ok":
                    results.append(outcome["result"])
                    if outcome.get("png_path"):
                        logger.log_artifact(outcome["png_path"])
                elif outcome["status"] == "skipped":
                    skipped += 1
                else:
                    errors.append(outcome["error"])
                    print(f"Tile error: {outcome['error']}", flush=True)
                if completed % 10 == 0 or completed == total_tasks:
                    elapsed = time.perf_counter() - started
                    remaining = (total_tasks - completed) * elapsed / completed
                    print(
                        f"Processed {completed}/{total_tasks} | valid={len(results)} "
                        f"skipped={skipped} errors={len(errors)} | "
                        f"elapsed={elapsed:.1f}s remaining~{remaining:.1f}s",
                        flush=True,
                    )
                task = next(tasks, None)
                if task is not None:
                    pending.add(executor.submit(process_single_tile, task, params))
    columns = ["slide_id", "x", "y", "level", "downsample", "scale_ratio", "size_px",
               "read_x0", "read_y0", "mpp", "valid_tissue_area", "valid_tissue_area_um2", "fiber_ratio",
               "skeleton_length", "intersections", "max_component_size",
               "median_component_size"]
    csv_path = out_dir / "descriptors.csv"
    pd.DataFrame(results, columns=columns).sort_values(
        ["slide_id", "x", "y"], kind="stable"
    ).to_csv(csv_path, index=False)
    logger.log_artifact(str(csv_path))
    diagnostic_path = out_dir / "tile_diagnostics.csv"
    if diagnostics:
        pd.DataFrame(diagnostics).sort_values(["slide_id", "x", "y"]).to_csv(diagnostic_path, index=False)
    else:
        pd.DataFrame(columns=["slide_id", "x", "y", "status", "reason"]).to_csv(diagnostic_path, index=False)
    logger.log_artifact(str(diagnostic_path))
    counts.update(valid=len(results), skipped=skipped, errors=len(errors))
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(counts, indent=2), encoding="utf-8")
    logger.log_artifact(str(summary_path))
    if errors:
        error_path = out_dir / "tile_errors.csv"
        pd.DataFrame(errors).to_csv(error_path, index=False)
        logger.log_artifact(str(error_path))
    print(f"Finished: valid={len(results)}, skipped={skipped}, errors={len(errors)}")
    print(f"Summed worker times (not wall time): {timings}")
    if errors and not results and not skipped:
        raise RuntimeError("All selected tiles failed; see tile_errors.csv")

if __name__ == "__main__":
    main()