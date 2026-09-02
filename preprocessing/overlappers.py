"""Overlappers computing per-tile overlap with binary masks.

Adapted from preprocessing/tiling_v2/overlappers.py in the carcinoma
repository. Only the tissue and generic binary overlappers are kept, since
this project has no region-level annotations.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from ratiopath.tiling.overlays import tile_overlay_overlap
from ray.data import Dataset
from ray.data.expressions import col
from shapely.geometry import Polygon, box


class Overlapper(ABC):
    """Base class adding per-tile overlap with a single mask."""

    mask_storage: Path
    columns_to_keep: set[str]
    roi: Polygon

    def __init__(
        self,
        roi_corners: tuple[int, int, int, int],
        mask_name: str,
        masks_folder: Path | None = None,
        masks_uri: str | None = None,
    ) -> None:
        """Initialise the overlapper.

        Args:
            roi_corners: Region of interest within the tile, as
                (min_x, min_y, max_x, max_y) in tile pixels.
            mask_name: Prefix used for the generated columns.
            masks_folder: Local directory holding the masks.
            masks_uri: MLflow artifact URI holding the masks.

        Raises:
            ValueError: If neither or both mask sources are given.
        """
        if (masks_folder is None) == (masks_uri is None):
            raise ValueError("Provide exactly one source of masks")

        if masks_folder is not None:
            self.mask_storage = masks_folder
        else:
            self.mask_storage = Path(mlflow.artifacts.download_artifacts(masks_uri))

        self.roi = box(*roi_corners)
        self.mask_name = mask_name
        self.columns_to_keep = set()

    def _resolve_path(self, path: Path, fallback: str) -> str:
        """Return the mask path for a slide, or the fallback if it is missing."""
        target_path = self.mask_storage / f"{path.stem}.tiff"
        if target_path.exists():
            return str(target_path)
        return fallback

    def add_mask_path_batch(
        self, batch: dict[str, Any], fallback: str
    ) -> dict[str, Any]:
        """Add the mask path column to a batch of tiles."""
        df = pd.DataFrame(batch)
        batch[f"{self.mask_name}_path"] = df["path"].map(
            lambda x: self._resolve_path(Path(x), fallback)
        )
        return batch

    def add_mask_path(self, tiles: Dataset, fallback: str) -> Dataset:
        """Add the mask path column to the whole dataset."""
        return tiles.map_batches(
            self.add_mask_path_batch,
            fn_kwargs={"fallback": fallback},
        )

    def add_overlaps(self, tiles: Dataset) -> Dataset:
        """Add the raw class-overlap map for each tile."""
        return tiles.with_column(
            f"{self.mask_name}_overlap",
            tile_overlay_overlap(
                roi=self.roi,
                overlay_path=col(f"{self.mask_name}_path"),
                tile_x=col("tile_x"),
                tile_y=col("tile_y"),
                mpp_x=col("mpp_x"),
                mpp_y=col("mpp_y"),
            ),
        )

    @abstractmethod
    def add_percentages(self, tiles: Dataset) -> Dataset:
        """Turn raw overlaps into the percentage columns of this overlapper."""
        ...

    def filter(self, tiles: Dataset) -> Dataset:
        """Drop tiles. Most overlappers annotate only and do not filter."""
        return tiles


class BinaryOverlapper(Overlapper):
    """Overlapper for masks where anything non-zero is foreground."""

    def __init__(
        self,
        roi_corners: tuple[int, int, int, int],
        mask_name: str,
        masks_folder: Path | None = None,
        masks_uri: str | None = None,
    ) -> None:
        super().__init__(
            roi_corners=roi_corners,
            mask_name=mask_name,
            masks_folder=masks_folder,
            masks_uri=masks_uri,
        )
        self.columns_to_keep |= {f"{self.mask_name}_percentage"}

    def extract_foreground_percentage(self, tile: dict[str, Any]) -> dict[str, Any]:
        """Derive the foreground percentage as one minus the background share."""
        overlap = tile[f"{self.mask_name}_overlap"]
        # Subsampled masks may be pseudo-binary, so read the zero class rather
        # than assuming a 255 class is present.
        zero_overlap = overlap.get("0", 0)

        if zero_overlap is None:
            tile[f"{self.mask_name}_percentage"] = 1.0
        else:
            tile[f"{self.mask_name}_percentage"] = 1.0 - zero_overlap

        return tile

    def add_percentages(self, tiles: Dataset) -> Dataset:
        tiles = self.add_overlaps(tiles)
        return tiles.map(self.extract_foreground_percentage)


class TissueOverlapper(BinaryOverlapper):
    """Tissue overlapper. The only one that drops tiles."""

    def __init__(
        self,
        roi_corners: tuple[int, int, int, int],
        masks_folder: Path | None = None,
        masks_uri: str | None = None,
    ) -> None:
        super().__init__(
            roi_corners=roi_corners,
            mask_name="tissue_roi",
            masks_folder=masks_folder,
            masks_uri=masks_uri,
        )

    def filter(self, tiles: Dataset) -> Dataset:
        return tiles.filter(lambda row: row["tissue_roi_percentage"] > 0)
