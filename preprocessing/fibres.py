"""Extract reticulin fibres from a patch of a silver-impregnated slide.

Follows Karel Štěpka's ImageJ recipe, with three departures: deconvolution via
ColorConversion.from_stain_vectors, the FastBlue channel kept float in 0-1
(ImageJ's Grays plus Invert only exists for display), and a choice of methods
for keeping clumps of nuclei out of the mask. See configs/preprocessing/fibres.yaml.
"""

import tempfile
from pathlib import Path

import hydra
import numpy as np
import openslide
from omegaconf import DictConfig
from PIL import Image
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from rationai.staining import ColorConversion, ConversionDirection, convert_color
from skimage.filters import threshold_yen
from skimage.measure import label, regionprops
from skimage.morphology import closing, diameter_opening, disk, white_tophat


Image.MAX_IMAGE_PIXELS = None

STAIN_VECTORS = (
    (0.21408769, 0.85171735, 0.4782719),
    (0.748963, 0.6062903, 0.26733226),
    (0.26814755, 0.57031375, 0.77642715),
)

RGB2FRFBDAB = ColorConversion.from_stain_vectors(
    *STAIN_VECTORS, conversion_direction=ConversionDirection.RGB2STAIN
)


def read_patch(root: Path, stem: str, x: int, y: int, size: int) -> Image.Image:
    """Read a level-0 patch on a white background.

    Args:
        root: Directory holding the slides.
        stem: Slide stem without the .mrxs suffix.
        x: Level-0 x coordinate of the top-left corner.
        y: Level-0 y coordinate of the top-left corner.
        size: Patch side in pixels.

    Returns:
        RGB patch.
    """
    with openslide.OpenSlide(str(root / f"{stem}.mrxs")) as slide:
        mpp = float(slide.properties["openslide.mpp-x"])
        region = slide.read_region((x, y), 0, (size, size))
    patch = Image.new("RGB", region.size, "white")
    patch.paste(region, mask=region.split()[3])
    print(f"({x}, {y}) {size} px = {size * mpp:.0f} um at {mpp:.4f} um/px")
    return patch


def normalise(channel: np.ndarray) -> np.ndarray:
    """Clip negatives and scale a stain channel to 0-1.

    Attribute filters assume a non-negative range; on the raw float channel
    they flattened the peaks carrying the fibre signal.

    Args:
        channel: Stain channel from convert_color.

    Returns:
        Float image in 0-1.
    """
    positive = np.clip(channel, 0, None)
    return positive / max(positive.max(), 1e-6)


def drop_round_objects(mask: np.ndarray, max_solidity: float) -> tuple[np.ndarray, int]:
    """Drop compact components, keep elongated ones.

    Args:
        mask: Binary mask.
        max_solidity: Components above this solidity are dropped.

    Returns:
        Tuple of filtered mask and number of components dropped.
    """
    labelled = label(mask)
    keep = np.zeros_like(mask)
    dropped = 0
    for region in regionprops(labelled):
        if region.solidity <= max_solidity:
            keep[labelled == region.label] = True
        else:
            dropped += 1
    return keep, dropped


def to_display(array: np.ndarray) -> Image.Image:
    """Render a float or boolean array as RGB for inspection."""
    if array.dtype == bool:
        return Image.fromarray((array * 255).astype(np.uint8)).convert("RGB")
    lo, hi = (float(v) for v in np.percentile(array, [50, 99.5]))
    scaled = np.clip((array - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
    return Image.fromarray(scaled.astype(np.uint8)).convert("RGB")


def collage(panels: list[Image.Image]) -> Image.Image:
    """Lay panels side by side and scale the result down."""
    size = panels[0].width
    combined = Image.new(
        "RGB", (size * len(panels) + 20 * (len(panels) - 1), size), "white"
    )
    for i, panel in enumerate(panels):
        combined.paste(panel, (i * (size + 20), 0))
    combined.thumbnail((3200, 3200))
    return combined


@with_cli_args(["+preprocessing=fibres"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    patch = read_patch(
        Path(config.data_path), config.stem, config.x, config.y, config.size
    )
    channels = convert_color(np.asarray(patch), RGB2FRFBDAB, keep_negative_values=True)
    fast_blue = normalise(channels[1])

    method = config.nuclei_method
    if method in ("none", "shape"):
        channel = fast_blue
    elif method == "subtract":
        channel = np.clip(
            fast_blue - normalise(channels[0]) * config.nfr_suppression, 0, None
        )
    elif method == "tophat":
        channel = white_tophat(fast_blue, disk(config.nucleus_px))
    else:
        raise ValueError(f"Unknown nuclei_method: {method}")
    print(f"nuclei suppression: {method}")

    filtered = diameter_opening(
        channel, diameter_threshold=config.box_diagonal, connectivity=1
    )
    threshold = float(threshold_yen(filtered, nbins=config.nbins))
    binary = filtered > threshold

    if method == "shape":
        mask, dropped = drop_round_objects(binary, config.max_solidity)
    else:
        mask, dropped = binary, 0

    metrics = {
        "yen_threshold": threshold,
        "above_threshold_pct": float(binary.mean() * 100),
        "fibre_pct": float(mask.mean() * 100),
        "dropped_components": float(dropped),
    }
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    logger.log_metrics(metrics)

    panels = [patch, to_display(filtered), to_display(binary), to_display(mask)]
    with tempfile.TemporaryDirectory() as temp_dir:
        target = Path(temp_dir) / "panels.png"
        collage(panels).save(target)
        logger.log_artifact(str(target))


if __name__ == "__main__":
    main()


def drop_round_by_roundness(
    mask: np.ndarray, max_roundness: float, smooth_px: int
) -> tuple[np.ndarray, int]:
    """Drop components whose outline is close to circular.

    Karel Štěpka's alternative to solidity. Roundness is 4*pi*area over
    perimeter squared: 1.0 for a circle, near zero for a branching network.
    It measures the outline rather than how filled a component is, so a
    straight stretch of fibre is less likely to be dropped than with solidity.

    Each component is closed in isolation first, so notches and small holes do
    not make a clump of nuclei look irregular. On a very dense network the
    closing can fill the gaps and merge it into one blob.

    Args:
        mask: Binary mask.
        max_roundness: Components above this roundness are dropped.
        smooth_px: Radius of the per-component closing, 0 to disable.

    Returns:
        Tuple of the filtered mask and the number of components dropped.
    """
    labelled_mask = label(mask)
    keep = np.zeros_like(mask)
    dropped = 0
    for region in regionprops(labelled_mask):
        component = region.image
        if smooth_px > 0:
            padded = np.pad(component, smooth_px)
            padded = closing(padded, disk(smooth_px))
            component = padded[smooth_px:-smooth_px, smooth_px:-smooth_px]

        smoothed = regionprops(component.astype(int))
        if not smoothed:
            continue
        area = smoothed[0].area
        perimeter = smoothed[0].perimeter
        roundness = 4 * np.pi * area / max(perimeter**2, 1e-6)

        if roundness <= max_roundness:
            keep[labelled_mask == region.label] = True
        else:
            dropped += 1
    return keep, dropped
