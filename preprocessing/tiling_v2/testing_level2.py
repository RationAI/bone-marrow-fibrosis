"""Hybrid Pipeline: Bone(HSB) -> Fibres(FastBlue) adapted for LEVEL 2."""

from collections.abc import Sequence
from pathlib import Path

import hydra
import mlflow
import numpy as np
import openslide
from omegaconf import DictConfig
from PIL import Image, ImageDraw, ImageFont
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from rationai.staining import ColorConversion, ConversionDirection, convert_color
from skimage.color import rgb2hsv
from skimage.filters import threshold_yen
from skimage.measure import label, regionprops
from skimage.morphology import (
    binary_dilation,
    closing,
    diameter_opening,
    disk,
    opening,
    reconstruction,
    remove_small_objects,
)

Image.MAX_IMAGE_PIXELS = None

STAIN_VECTORS = (
    (0.21408769, 0.85171735, 0.4782719),
    (0.748963, 0.6062903, 0.26733226),
    (0.26814755, 0.57031375, 0.77642715),
)

RGB2FRFBDAB = ColorConversion.from_stain_vectors(
    *STAIN_VECTORS, conversion_direction=ConversionDirection.RGB2STAIN
)

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)

def load_font(size: int) -> ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()

def read_patch(
    root: Path, stem: str, x: int, y: int, size_level_0: int, level: int = 2
) -> tuple[Image.Image, float]:
    with openslide.OpenSlide(str(root / f"{stem}.mrxs")) as slide:
        ds_factor = slide.level_downsamples[level]
        mpp = float(slide.properties["openslide.mpp-x"]) * ds_factor
        size_target = int(size_level_0 / ds_factor)
        region = slide.read_region((x - size_level_0 // 2, y - size_level_0 // 2), level, (size_target, size_target))
        
    patch = Image.new("RGB", region.size, "white")
    patch.paste(region, mask=region.split()[3])
    print(f"\n--- {stem}: ({x}, {y}) LEVEL {level}: {size_target} px = {size_target * mpp:.0f} um at {mpp:.4f} um/px ---")
    return patch, mpp

def normalise(channel: np.ndarray, percentile: float = 99.5) -> np.ndarray:
    positive = np.clip(channel, 0, None)
    v_max = float(np.percentile(positive, percentile))
    if v_max <= 1e-6:
        return np.zeros_like(positive, dtype=np.float32)
    return np.clip(positive / v_max, 0.0, 1.0)

def extract_channels(patch: Image.Image) -> dict[str, np.ndarray]:
    rgb_arr = np.asarray(patch)
    deconv = convert_color(rgb_arr, RGB2FRFBDAB, keep_negative_values=True)
    fb_norm = normalise(deconv[1], percentile=99.5)
    hsv = rgb2hsv(rgb_arr)
    brightness_inv = 1.0 - hsv[..., 2].astype(np.float32)
    return {"fast_blue": fb_norm, "hsb_brightness_inverted": brightness_inv}

def extract_bone_mask(
    filtered_channel: np.ndarray,
    bone_radius: int = 20,
    marker_threshold: float = 0.25,
    mask_threshold: float = 0.15,
    max_reconstruction_dist_px: int = 6,
    min_bone_size_px: int = 125,
) -> tuple[np.ndarray, np.ndarray]:
    opened_gray = opening(filtered_channel, disk(bone_radius))
    seed_marker = opened_gray > marker_threshold

    if not seed_marker.any():
        return np.zeros_like(filtered_channel, dtype=bool), seed_marker

    raw_tissue_mask = filtered_channel > mask_threshold
    allowed_zone = binary_dilation(seed_marker, disk(max_reconstruction_dist_px))
    constrained_mask = raw_tissue_mask & allowed_zone

    reconstructed = reconstruction(
        seed=seed_marker.astype(np.uint8),
        mask=constrained_mask.astype(np.uint8),
        method="dilation",
    ).astype(bool)

    bone_mask = remove_small_objects(reconstructed, min_size=min_bone_size_px)
    return bone_mask, seed_marker

def drop_round_by_roundness(
    mask: np.ndarray,
    max_roundness: float = 0.60,
    smooth_px: int = 5,
    min_area_px: int = 2,
    pre_opening_radius: int = 0,
) -> tuple[np.ndarray, dict[str, float]]:
    if pre_opening_radius > 0:
        mask = opening(mask, disk(pre_opening_radius))

    labelled_mask = label(mask)
    keep = np.zeros_like(mask, dtype=bool)
    footprint = disk(smooth_px, decomposition="sequence") if smooth_px > 0 else None
    dropped, tiny = 0, 0

    for region in regionprops(labelled_mask):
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
            keep[labelled_mask == region.label] = True
        else:
            dropped += 1

    return keep, {"dropped": float(dropped), "tiny": float(tiny)}

def to_mask_panel(mask_bool: np.ndarray) -> Image.Image:
    return Image.fromarray((mask_bool * 255).astype(np.uint8)).convert("RGB")

def contact_sheet(
    rows: Sequence[Sequence[tuple[Image.Image, str]]],
    col_captions: Sequence[str],
    row_captions: Sequence[str],
    title: str,
    cell: int,
) -> Image.Image:
    pad = max(6, cell // 50)
    text_h = max(12, cell // 26)
    font = load_font(text_h)
    title_font = load_font(int(text_h * 1.6))

    n_cols, n_rows = len(col_captions), len(rows)
    width = n_cols * cell + (n_cols + 1) * pad
    row_h = 2 * (text_h + 4) + cell + pad
    height = pad + int(text_h * 1.6) + 6 + (text_h + 4) + n_rows * row_h + pad

    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)

    draw.text((pad, pad), title, fill="black", font=title_font)
    y = pad + int(text_h * 1.6) + 6

    for column, caption in enumerate(col_captions):
        draw.text((pad + column * (cell + pad), y), caption, fill="black", font=font)
    y += text_h + 4

    for panels, row_caption in zip(rows, row_captions):
        draw.text((pad, y), row_caption, fill="black", font=font)
        y += text_h + 4
        for column, (panel, caption) in enumerate(panels):
            x = pad + column * (cell + pad)
            sheet.paste(panel.resize((cell, cell)), (x, y))
            draw.text((x, y + cell + 2), caption, fill="black", font=font)
        y += cell + text_h + 4 + pad

    return sheet

@with_cli_args(["+preprocessing=testing_level2"])
@hydra.main(config_path="../../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    # Oprava Hydra configu
    cfg = config.preprocessing if "preprocessing" in config else config

    if hasattr(cfg, "metadata"):
        if hasattr(cfg.metadata, "run_name"):
            mlflow.set_tag("mlflow.runName", str(cfg.metadata.run_name))
        if hasattr(cfg.metadata, "description"):
            mlflow.set_tag("mlflow.note.content", str(cfg.metadata.description))

    root = Path(cfg.data_path)
    out_dir_val = getattr(cfg, "out_dir", "outputs/bone_fibres_hybrid")
    out_dir = Path(out_dir_val)
    out_dir.mkdir(parents=True, exist_ok=True)

    box_diagonal = getattr(cfg, "box_diagonal", 7)
    bone_radius = getattr(cfg, "bone_radius", 20)
    max_reconstruction_dist_px = getattr(cfg, "max_reconstruction_dist_px", 6)
    min_bone_size_px = getattr(cfg, "min_bone_size_px", 125)
    min_area_px = getattr(cfg, "min_area_px", 2)
    cell_size = getattr(cfg, "cell", 450)
    nucleus_um = getattr(cfg, "nucleus_um", 10.0)

    marker_th = getattr(cfg, "bone_marker_th_bright", 0.25)
    mask_th = getattr(cfg, "bone_mask_th_bright", 0.15)

    fixed_roundness = 0.60
    
    strategies = [
        {"name": "baseline", "yen_mult": 1.0, "pre_open": 0},
        {"name": "yen_offset", "yen_mult": 1.25, "pre_open": 0},
        {"name": "pre_opening", "yen_mult": 1.0, "pre_open": 1},
        {"name": "combined", "yen_mult": 1.25, "pre_open": 1},
    ]

    metrics: dict[str, float] = {}
    col_captions = [
        "Original Patch",
        "Bone Mask (HSB)",
        "Tissue without Bone (FB Yen)",
        "Clean Fibres (FB No Nuclei)",
    ]

    print(f"\n================ Running Level 2 Mode: Bone(HSB) -> Fibres(FastBlue) ================")
    
    precomputed_crops = []
    
    for crop in cfg.crops:
        patch, mpp = read_patch(root, crop.stem, crop.x, crop.y, cfg.size, level=2)
        patch.save(out_dir / f"{crop.stem}_input_patch.png")
        logger.log_artifact(str(out_dir / f"{crop.stem}_input_patch.png"))

        channels = extract_channels(patch)
        hsb_channel = channels["hsb_brightness_inverted"]
        fb_channel = channels["fast_blue"]

        hsb_filtered = diameter_opening(hsb_channel, diameter_threshold=box_diagonal, connectivity=1)
        fb_filtered = diameter_opening(fb_channel, diameter_threshold=box_diagonal, connectivity=1)

        bone_mask, _ = extract_bone_mask(
            filtered_channel=hsb_filtered,
            bone_radius=bone_radius,
            marker_threshold=marker_th,
            mask_threshold=mask_th,
            max_reconstruction_dist_px=max_reconstruction_dist_px,
            min_bone_size_px=min_bone_size_px,
        )

        non_bone_pixels_fb = fb_filtered[~bone_mask]
        base_yen_thresh = 0.0
        if non_bone_pixels_fb.size > 0 and np.ptp(non_bone_pixels_fb) > 1e-5:
            base_yen_thresh = float(threshold_yen(non_bone_pixels_fb, nbins=cfg.nbins))

        to_mask_panel(bone_mask).save(out_dir / f"{crop.stem}_mask_bone_hsb.png")
        logger.log_artifact(str(out_dir / f"{crop.stem}_mask_bone_hsb.png"))

        precomputed_crops.append((crop, patch, mpp, fb_filtered, bone_mask, base_yen_thresh))

    for strategy in strategies:
        strat_name = strategy["name"]
        yen_mult = strategy["yen_mult"]
        pre_open = strategy["pre_open"]
        
        print(f"--- Strategy: {strat_name.upper()} (Yen x{yen_mult}, Pre-open={pre_open}px) ---")

        rows: list[list[tuple[Image.Image, str]]] = []
        row_captions: list[str] = []

        for crop, patch, mpp, fb_filtered, bone_mask, base_yen in precomputed_crops:
            applied_yen = base_yen * yen_mult
            candidate_fibres = (fb_filtered > applied_yen) & (~bone_mask)

            nucleus_px = nucleus_um / mpp
            smooth_px = max(2, int(round(0.8 * nucleus_px / 2)))

            clean_fibres, counts = drop_round_by_roundness(
                candidate_fibres,
                max_roundness=fixed_roundness,
                smooth_px=smooth_px,
                min_area_px=min_area_px,
                pre_opening_radius=pre_open,
            )

            # ULOŽENIE SAMOSTATNEJ MASKY ČISTÝCH VLÁKIEN 
            clean_fibres_img = to_mask_panel(clean_fibres)
            cf_filename = f"{crop.stem}_{strat_name}_clean_fibres.png"
            clean_fibres_img.save(out_dir / cf_filename)
            logger.log_artifact(str(out_dir / cf_filename))

            bone_pct = float(bone_mask.mean() * 100)
            candidate_pct = float(candidate_fibres.mean() * 100)
            fibre_pct = float(clean_fibres.mean() * 100)

            prefix = f"hybrid/{crop.stem}/{strat_name}_rnd_{fixed_roundness}"
            metrics[f"{prefix}/fibre_pct"] = fibre_pct
            metrics[f"{prefix}/nuclei_dropped"] = counts["dropped"]

            rows.append([
                (patch, f"{cfg.size} px ({mpp:.4f} um/px)"),
                (to_mask_panel(bone_mask), f"Bone ({bone_pct:.1f}%)"),
                (to_mask_panel(candidate_fibres), f"Yen non-bone ({candidate_pct:.1f}%)"),
                (to_mask_panel(clean_fibres), f"Fibres ({fibre_pct:.1f}%, drop {int(counts['dropped'])})"),
            ])
            row_captions.append(f"{crop.stem} ({crop.x}, {crop.y})")

        sheet = contact_sheet(
            rows,
            col_captions,
            row_captions,
            title=f"Level 2 | Strat: {strat_name.upper()} | Roundness<={fixed_roundness}",
            cell=cell_size,
        )
        file_name = f"summary_level2_{strat_name}_rnd_{fixed_roundness}.png"
        sheet.save(out_dir / file_name)
        logger.log_artifact(str(out_dir / file_name))
        print(f"  Uložené: {file_name}")

    logger.log_metrics(metrics)

if __name__ == "__main__":
    main()
