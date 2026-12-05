"""Shared configuration for training, inference and the GUI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "colored_images"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "retina_svm.joblib"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")

# Folder name -> diagnosis grade (APTOS 2019 / ICDR scale)
CLASS_MAPPING: dict[str, int] = {
    "No_DR": 0,
    "Mild": 1,
    "Moderate": 2,
    "Severe": 3,
    "Proliferate_DR": 4,
}

CLASS_NAMES: dict[int, str] = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}


@dataclass(frozen=True)
class FeatureConfig:
    """Parameters of the image preprocessing + HOG descriptor.

    They are stored inside the saved model bundle, so inference always uses
    exactly the settings the model was trained with.
    """

    image_size: tuple[int, int] = (224, 224)
    orientations: int = 9
    pixels_per_cell: tuple[int, int] = (16, 16)
    cells_per_block: tuple[int, int] = (2, 2)
    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)
    color_histogram_bins: int = 16
