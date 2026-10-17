"""Compare fibre masks across diameter_opening thresholds.

Karel Štěpka's view is that the diameter is the strongest lever here, and that
losing shorter fibres may be acceptable: the goal is to separate MF0/1 from
MF2/3, not to recover every fibre. This renders a range of thresholds side by
side so a pathologist can say where the boundary falls.
"""

import tempfile
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig
from PIL import Image, ImageDraw
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from rationai.staining import convert_color
from skimage.filters import threshold_yen
from skimage.morphology import diameter_opening

from preprocessing.fibres import (
    RGB2FRFBDAB,
    drop_round_by_roundness,
    drop_round_objects,
    normalise,
    read_patch,
)


Image.MAX_IMAGE_PIXELS = None


def labelled(mask: np.ndarray, caption: str, cell: int) -> Image.Image:
    """Render a boolean mask with a caption strip above it.

    Args:
        mask: Boolean mask.
        caption: Text drawn above the mask.
        cell: Side of the rendered panel in pixels.

    Returns:
        RGB panel with the caption.
    """
    header = 40
    panel = Image.new("RGB", (cell, cell + header), "white")
    image = Image.fromarray((mask * 255).astype(np.uint8)).convert("RGB")
    panel.paste(image.resize((cell, cell)), (0, header))
    ImageDraw.Draw(panel).text((4, 12), caption, fill="black")
    return panel


@with_cli_args(["+preprocessing=fibres_sweep"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    patch = read_patch(
        Path(config.data_path), config.stem, config.x, config.y, config.size
    )
    channels = convert_color(np.asarray(patch), RGB2FRFBDAB, keep_negative_values=True)
    fast_blue = normalise(channels[1])

    cell = config.cell
    panels = [labelled(np.zeros((2, 2), dtype=bool), "original", cell)]
    panels[0].paste(patch.resize((cell, cell)), (0, 40))

    metrics: dict[str, float] = {}
    for value in config.sweep_values:
        if config.sweep == "diameter":
            filtered = diameter_opening(
                fast_blue, diameter_threshold=int(value), connectivity=1
            )
            mask = filtered > threshold_yen(filtered, nbins=config.nbins)
            dropped = 0
        else:
            filtered = diameter_opening(
                fast_blue, diameter_threshold=config.box_diagonal, connectivity=1
            )
            binary = filtered > threshold_yen(filtered, nbins=config.nbins)
            if config.sweep == "solidity":
                mask, dropped = drop_round_objects(binary, float(value))
            elif config.sweep == "roundness":
                mask, dropped = drop_round_by_roundness(
                    binary, float(value), config.smooth_px
                )
            else:
                raise ValueError(f"Unknown sweep: {config.sweep}")

        pct = float(mask.mean() * 100)
        metrics[f"fibre_pct_{value}"] = pct
        if dropped:
            metrics[f"dropped_{value}"] = float(dropped)
        print(f"{config.sweep} {value} -> {pct:5.2f} % ({dropped} dropped)")
        panels.append(labelled(mask, f"{config.sweep} {value} = {pct:.2f} %", cell))

    logger.log_metrics(metrics)

    width = cell * len(panels) + 20 * (len(panels) - 1)
    combined = Image.new("RGB", (width, cell + 40), "white")
    for i, panel in enumerate(panels):
        combined.paste(panel, (i * (cell + 20), 0))

    with tempfile.TemporaryDirectory() as temp_dir:
        target = Path(temp_dir) / "diameter_sweep.png"
        combined.save(target)
        logger.log_artifact(str(target))
    print("logged diameter_sweep.png")


if __name__ == "__main__":
    main()
