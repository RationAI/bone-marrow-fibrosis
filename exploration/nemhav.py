"""Build a slide-level annotation table for the NEMHAV bone marrow dataset.

Pipeline:
1. Parse each .mrxs slide filename ("KD<number>_MF<grade>.mrxs") to get the
   KD identifier and the Nancy-style fibrosis grade.
2. Grades may be given as a range ("KD115_MF2-MF3.mrxs"), denoting either
   pathologist uncertainty or heterogeneity within the sample.
3. Derive the binary target used by the AZV task: MF0/1 (negative) versus
   MF2/3 (positive). Ranges that straddle this boundary are rejected.
"""

import re
import tempfile
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
from omegaconf import DictConfig
from rationai.mlkit.autolog import autolog
from rationai.mlkit.lightning.loggers import MLFlowLogger


# KD<number>_MF<grade> or KD<number>_MF<low>-MF<high>
PATTERN = re.compile(r"^KD(?P<kd>\d+)_MF(?P<low>\d)(?:-MF(?P<high>\d))?\.mrxs$")


def parse_slide(slide_name: str) -> tuple[str, int, int] | None:
    """Extract the KD identifier and the fibrosis grade range from a filename.

    Args:
        slide_name: File name of the slide, including the .mrxs suffix.

    Returns:
        Tuple of (kd_id, mf_low, mf_high), or None if the name does not match
        the expected pattern. For a single grade, mf_low equals mf_high.
    """
    match = PATTERN.match(slide_name)
    if not match:
        return None

    kd_id = f"KD{match.group('kd')}"
    mf_low = int(match.group("low"))
    mf_high = int(match.group("high")) if match.group("high") else mf_low
    return kd_id, mf_low, mf_high


def create_df(slides: list[Path]) -> pd.DataFrame:
    """Assemble the slide-level annotation table.

    Args:
        slides: Paths to the .mrxs slides to include.

    Returns:
        Flat table with one row per slide.

    Raises:
        ValueError: If a filename cannot be parsed, or if a grade range
            straddles the MF1/MF2 decision boundary.
    """
    info: dict[str, list[Any]] = {
        "slide_path": [],
        "fibrosis": [],  # slide-level label: MF2/3 vs MF0/1
        "case_id": [],
        "patient_id": [],
        "mf_low": [],
        "mf_high": [],
        "mf_is_range": [],
    }

    unparsed = []
    for slide in slides:
        parsed = parse_slide(slide.name)
        if parsed is None:
            unparsed.append(slide.name)
            continue

        kd_id, mf_low, mf_high = parsed

        if mf_low <= 1 < mf_high:
            raise ValueError(
                f"Grade range straddles the MF1/MF2 boundary in {slide.name}; "
                "the binary label is undefined."
            )

        info["slide_path"].append(str(slide))
        info["fibrosis"].append(mf_low >= 2)
        # KD semantics are unconfirmed (patient or slide?), so case and patient
        # are assumed identical until the hospital clarifies.
        info["case_id"].append(kd_id)
        info["patient_id"].append(kd_id)
        info["mf_low"].append(mf_low)
        info["mf_high"].append(mf_high)
        info["mf_is_range"].append(mf_low != mf_high)

    if unparsed:
        raise ValueError(f"Could not parse slide names: {unparsed}")

    return pd.DataFrame(info)


@hydra.main(
    config_path="../configs", config_name="exploration/nemhav", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    slides = sorted(Path(config.data_dir).glob("*.mrxs"))
    explored = create_df(slides)

    with tempfile.TemporaryDirectory() as temp_dir:
        target = Path(temp_dir) / "nemhav_bone_marrow.csv"
        explored.to_csv(target, index=False)
        logger.log_artifact(str(target))


if __name__ == "__main__":
    main()
