"""Generate the tile dataset for the NEMHAV bone marrow slides.

Adapted from preprocessing/tiling_v2/tiling_v2.py in the carcinoma
repository. The slide-level label is fibrosis (MF2/3) rather than carcinoma,
and only the tissue overlapper is used, since QC masks are not available.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any

import hydra
import mlflow
import pandas as pd
import pyvips
import ray
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig
from rationai.masks import write_big_tiff
from rationai.mlkit import with_cli_args
from rationai.mlkit.autolog import autolog
from rationai.tiling.writers import save_mlflow_dataset
from ratiopath.ray import read_slides
from ratiopath.tiling import grid_tiles
from ratiopath.tiling.utils import row_hash


if TYPE_CHECKING:
    from preprocessing.overlappers import Overlapper


def create_dummy_wsi(
    path: Path, mpp_x: float = 0.25, mpp_y: float = 0.25, tile_size: int = 512
) -> Path:
    """Write a black slide used as a stand-in for missing masks.

    Args:
        path: Where to write the file.
        mpp_x: Horizontal resolution recorded in the TIFF.
        mpp_y: Vertical resolution recorded in the TIFF.
        tile_size: Side of the generated image in pixels.

    Returns:
        The path that was written.
    """
    image = pyvips.Image.black(tile_size, tile_size).bandjoin([0, 0])
    image = image.cast("uchar")

    write_big_tiff(
        image=image,
        path=path,
        mpp_x=mpp_x,
        mpp_y=mpp_y,
        tile_width=tile_size,
        tile_height=tile_size,
    )
    return path


def tile(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand one slide row into its grid of tile rows."""
    return [
        {
            "tile_x": x,
            "tile_y": y,
            "path": row["path"],
            "slide_id": row["id"],
            "level": row["level"],
            "tile_extent_x": row["tile_extent_x"],
            "tile_extent_y": row["tile_extent_y"],
            "mpp_x": row["mpp_x"],
            "mpp_y": row["mpp_y"],
        }
        for x, y in grid_tiles(
            slide_extent=(row["extent_x"], row["extent_y"]),
            tile_extent=(row["tile_extent_x"], row["tile_extent_y"]),
            stride=(row["stride_x"], row["stride_y"]),
        )
    ]


def select(row: dict[str, Any], to_keep: set[str]) -> dict[str, Any]:
    """Keep only the tile coordinates and the requested percentage columns."""
    tile = {
        "slide_id": row["slide_id"],
        "x": row["tile_x"],
        "y": row["tile_y"],
    }

    for column in to_keep:
        tile[column] = row[column]

    return tile


def fibrosis(row: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    """Attach the slide-level fibrosis label to a slide row.

    Args:
        row: Slide row produced by read_slides.
        df: Metadata table indexed by slide_path.

    Returns:
        The row with the fibrosis label added.

    Raises:
        ValueError: If the slide is absent from the metadata table.
    """
    slide_path = row["path"]
    match = df.loc[df["slide_path"] == slide_path, "fibrosis"]

    if match.empty:
        raise ValueError(f"No matching fibrosis label for {slide_path}")

    row["fibrosis"] = match.iloc[0]
    return row


def tiling(
    df: pd.DataFrame, config: DictConfig, fallback: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the slide and tile tables.

    Args:
        df: Metadata table with slide_path and fibrosis columns.
        config: Resolved Hydra config.
        fallback: Path to the dummy slide used for missing masks.

    Returns:
        Tuple of (slides table, tiles table).
    """
    overlappers: list[Overlapper] = list(
        hydra.utils.instantiate(config.overlappers).values()
    )

    slides = read_slides(
        list(df["slide_path"]),
        tile_extent=config.tile_extent,
        stride=config.stride,
        mpp=config.mpp,
    )
    slides = slides.map(row_hash)
    slides = slides.map(fibrosis, fn_kwargs={"df": df})

    tiles = slides.flat_map(tile)
    tiles = tiles.repartition(target_num_rows_per_block=config.batch_size)

    to_keep = set()
    for overlapper in overlappers:
        tiles = overlapper.add_mask_path(tiles, fallback)
        tiles = overlapper.add_percentages(tiles)
        tiles = overlapper.filter(tiles)
        to_keep |= overlapper.columns_to_keep

    tiles = tiles.map(select, fn_kwargs={"to_keep": to_keep})

    return slides.to_pandas(), tiles.to_pandas()


@with_cli_args(["+preprocessing=tiling", "+overlappers=tissue_only"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: Logger | None = None) -> None:
    # Not a tempfile: ray behaves oddly with temporary directories here.
    fallback = Path(".") / "dummy_wsi.tiff"
    create_dummy_wsi(
        fallback,
        mpp_x=config.mpp,
        mpp_y=config.mpp,
        tile_size=config.tile_extent
    )
    df = pd.read_csv(mlflow.artifacts.download_artifacts(config.data.metadata_table))

    ctx = ray.data.DataContext.get_current()
    ctx.enable_rich_progress_bars = True
    ctx.use_ray_tqdm = False
    with ray.init(runtime_env={"excludes": [".git", ".venv"]}):
        slides, tiles = tiling(df, config, str(fallback))
        save_mlflow_dataset(slides, tiles, config.data.data_name)
        fallback.unlink()


if __name__ == "__main__":
    main()
