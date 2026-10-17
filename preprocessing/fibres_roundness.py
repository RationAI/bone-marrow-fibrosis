"""Fibre mask by roundness filtering, one binary PNG per crop.

Standalone version of the reticulin pipeline: deconvolve into FrFbDab, keep
the FastBlue channel, attribute-filter by diameter, threshold with Yen, then
drop components whose outline is close to circular after a per-component
closing the size of a nucleus. See configs/preprocessing/fibres_roundness.yaml.
"""

from pathlib import Path

import hydra
import numpy as np
import openslide
from omegaconf import DictConfig
from PIL import Image, ImageDraw
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from rationai.staining import ColorConversion, ConversionDirection, convert_color
from skimage.filters import threshold_yen
from skimage.measure import label, regionprops
from skimage.morphology import closing, diameter_opening, disk


Image.MAX_IMAGE_PIXELS = None

STAIN_VECTORS = (
    (0.21408769, 0.85171735, 0.4782719),
    (0.748963, 0.6062903, 0.26733226),
    (0.26814755, 0.57031375, 0.77642715),
)

RGB2FRFBDAB = ColorConversion.from_stain_vectors(
    *STAIN_VECTORS, conversion_direction=ConversionDirection.RGB2STAIN
)


def read_patch(
    root: Path, stem: str, x: int, y: int, size: int
) -> tuple[Image.Image, float]:
    """Read a level-0 patch centred on an xOpat coordinate, on white."""
    with openslide.OpenSlide(str(root / f"{stem}.mrxs")) as slide:
        mpp = float(slide.properties["openslide.mpp-x"])
        region = slide.read_region((x - size // 2, y - size // 2), 0, (size, size))
    patch = Image.new("RGB", region.size, "white")
    patch.paste(region, mask=region.split()[3])
    print(f"\n--- {stem}: ({x}, {y}) {size} px = {size * mpp:.0f} um at {mpp:.4f} um/px ---")
    return patch, mpp


def print_channel_stats(channel: np.ndarray, name: str) -> None:
    """Print statistical distribution of optical density values for a channel."""
    pos = np.clip(channel, 0, None)
    print(
        f"[{name}] min: {channel.min():.4f} | "
        f"pos_max: {pos.max():.4f} | "
        f"median: {np.median(pos):.4f} | "
        f"p95: {np.percentile(pos, 95):.4f} | "
        f"p99.5: {np.percentile(pos, 99.5):.4f}"
    )


def normalise(channel: np.ndarray, percentile: float = 99.5) -> np.ndarray:
    """Clip negatives and stretch contrast using an upper percentile to prevent outlier dimming."""
    positive = np.clip(channel, 0, None)
    v_max = float(np.percentile(positive, percentile))
    if v_max <= 1e-6:
        return np.zeros_like(positive, dtype=np.float32)
    return np.clip(positive / v_max, 0.0, 1.0)


def stain_channel_to_pseudo_rgb(
    channel: np.ndarray, stain_vector: tuple[float, float, float], percentile: float = 99.5
) -> Image.Image:
    """Reconstruct an ImageJ-like pseudo-RGB image of a single stain on a white background.
    
    Uses the inverse Beer-Lambert transmission: I = 255 * 10^(-C * vector).
    """
    positive = np.clip(channel, 0, None)
    v_max = float(np.percentile(positive, percentile))
    if v_max <= 1e-6:
        # Žiadny signál -> čistá biela plocha
        return Image.fromarray(np.full((*channel.shape, 3), 255, dtype=np.uint8))

    # Roztiahnutie koncentrácie tak, aby dominantné vlákna mali optickú denzitu okolo 1.0 - 1.2
    # čo zodpovedá sýtym farbám na bielom pozadí
    scaled_density = (positive / v_max) * 1.2

    # Vektor optickej denzity pre R, G, B
    vector = np.array(stain_vector, dtype=np.float32)

    # Exponenciálny úbytok: shape (H, W, 1) * shape (3,) -> shape (H, W, 3)
    od_expanded = scaled_density[..., np.newaxis] * vector
    rgb_floats = 255.0 * np.power(10.0, -od_expanded)
    rgb_uint8 = np.clip(rgb_floats, 0, 255).astype(np.uint8)

    return Image.fromarray(rgb_uint8)


def save_deconvolution_overview(
    patch: Image.Image,
    channels: tuple[np.ndarray, np.ndarray, np.ndarray] | list[np.ndarray],
    out_path: Path,
    cell: int = 512,
) -> None:
    """Save a 4-panel image showing original RGB and the 3 pseudo-coloured stain channels."""
    names = ["FastRed", "FastBlue", "DAB"]
    panels = [patch]
    captions = ["Original RGB"]

    for ch, name, vec in zip(channels, names, STAIN_VECTORS):
        # Vygenerujeme farebný obrázok v štýle ImageJ
        ch_img = stain_channel_to_pseudo_rgb(ch, vec, percentile=99.5)
        panels.append(ch_img)
        captions.append(f"{name} (ImageJ style)")

    pad, header = 16, 22
    sheet = Image.new("RGB", (4 * cell + 5 * pad, cell + header + 2 * pad), "white")
    draw = ImageDraw.Draw(sheet)

    for col, (panel, caption) in enumerate(zip(panels, captions)):
        x = pad + col * (cell + pad)
        sheet.paste(panel.resize((cell, cell)), (x, pad + header))
        draw.text((x, pad + 4), caption, fill="black")

    sheet.save(out_path)
    print(f"Saved ImageJ-style stain channels preview: {out_path.name}")


def threshold_fibres(
    patch: Image.Image, box_diagonal: int, nbins: int
) -> tuple[np.ndarray, float, tuple[np.ndarray, ...]]:
    """Turn a patch into a raw binary fibre candidate mask and return channels."""
    # convert_color vracia tuple: (fast_red, fast_blue, dab)
    channels = convert_color(np.asarray(patch), RGB2FRFBDAB, keep_negative_values=True)

    names = ["FastRed", "FastBlue", "DAB"]
    for ch_data, name in zip(channels, names):
        print_channel_stats(ch_data, name)

    fast_blue = normalise(channels[1])

    filtered = diameter_opening(
        fast_blue, diameter_threshold=box_diagonal, connectivity=1
    )
    threshold = float(threshold_yen(filtered, nbins=nbins))
    return filtered > threshold, threshold, channels


def drop_round_by_roundness(
    mask: np.ndarray, max_roundness: float, smooth_px: int, min_area_px: int
) -> tuple[np.ndarray, dict[str, float]]:
    labelled_mask = label(mask)
    keep = np.zeros_like(mask)
    footprint = disk(smooth_px, decomposition="sequence") if smooth_px > 0 else None
    dropped = 0
    tiny = 0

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
        roundness = 4 * np.pi * area / max(perimeter**2, 1e-6)

        if roundness <= max_roundness:
            keep[labelled_mask == region.label] = True
        else:
            dropped += 1

    return keep, {"dropped": float(dropped), "tiny": float(tiny)}


def triptych(
    patch: Image.Image,
    binary: np.ndarray,
    mask: np.ndarray,
    captions: tuple[str, str, str],
    cell: int = 900,
) -> Image.Image:
    panels = [
        patch,
        Image.fromarray((binary * 255).astype(np.uint8)).convert("RGB"),
        Image.fromarray((mask * 255).astype(np.uint8)).convert("RGB"),
    ]

    pad, header = 16, 22
    sheet = Image.new("RGB", (3 * cell + 4 * pad, cell + header + 2 * pad), "white")
    draw = ImageDraw.Draw(sheet)

    for column, (panel, caption) in enumerate(zip(panels, captions)):
        x = pad + column * (cell + pad)
        sheet.paste(panel.resize((cell, cell)), (x, pad + header))
        draw.text((x, pad + 4), caption, fill="black")

    return sheet


@with_cli_args(["+preprocessing=fibres_roundness"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    root = Path(config.data_path)
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, float] = {}

    for crop in config.crops:
        patch, mpp = read_patch(root, crop.stem, crop.x, crop.y, config.size)

        smooth_px = (
            int(config.smooth_px)
            if config.smooth_px is not None
            else max(1, round(config.nucleus_um / mpp / 2))
        )

        binary, threshold, channels = threshold_fibres(
            patch, config.box_diagonal, config.nbins
        )

        # Uloženie náhľadu 3 kanálov
        channels_preview = out_dir / f"{crop.stem}_stain_channels.png"
        save_deconvolution_overview(patch, channels, channels_preview)
        logger.log_artifact(str(channels_preview))

        mask, counts = drop_round_by_roundness(
            binary, config.max_roundness, smooth_px, config.min_area_px
        )

        panel = triptych(
            patch,
            binary,
            mask,
            (
                f"{crop.stem}  ({crop.x}, {crop.y})  {config.size} px",
                f"threshold {threshold:.4f} -> {binary.mean() * 100:.2f} %",
                f"roundness <= {config.max_roundness}, smooth {smooth_px} px"
                f" -> {mask.mean() * 100:.2f} % ({int(counts['dropped'])} dropped)",
            ),
        )
        preview = out_dir / f"{crop.stem}_panels.png"
        panel.save(preview)

        crop_metrics = {
            f"{crop.stem}/smooth_px": float(smooth_px),
            f"{crop.stem}/yen_threshold": threshold,
            f"{crop.stem}/above_threshold_pct": float(binary.mean() * 100),
            f"{crop.stem}/fibre_pct": float(mask.mean() * 100),
            f"{crop.stem}/dropped_components": counts["dropped"],
            f"{crop.stem}/tiny_components": counts["tiny"],
        }
        metrics.update(crop_metrics)
        for name, value in crop_metrics.items():
            print(f"{name}: {value:.4f}")

        logger.log_artifact(str(preview))

    logger.log_metrics(metrics)


if __name__ == "__main__":
    main()