"""Image preprocessing and hand-crafted feature extraction."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from skimage.feature import hog

from .config import FeatureConfig


def load_image(path: str | Path) -> np.ndarray:
    """Read an image from disk as a BGR uint8 array.

    Uses ``np.fromfile`` + ``cv2.imdecode`` so paths with non-ASCII
    characters work on Windows.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def preprocess(image_bgr: np.ndarray, cfg: FeatureConfig) -> tuple[np.ndarray, np.ndarray]:
    """Resize the fundus image and return ``(resized_bgr, enhanced_gray)``.

    The green channel carries the highest vessel/lesion contrast in fundus
    photography, so it is used (optionally CLAHE-enhanced) for the HOG
    descriptor instead of a plain grayscale conversion.
    """
    resized = cv2.resize(image_bgr, cfg.image_size, interpolation=cv2.INTER_AREA)
    green = resized[:, :, 1]
    if cfg.use_clahe:
        clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit, tileGridSize=cfg.clahe_tile_grid)
        green = clahe.apply(green)
    return resized, green


def color_histogram(image_bgr: np.ndarray, bins: int) -> np.ndarray:
    """Normalised per-channel HSV histogram of the retina (black border masked out)."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    mask = (cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) > 10).astype(np.uint8)
    ranges = ((0, 180), (0, 256), (0, 256))
    hists = []
    for channel, rng in enumerate(ranges):
        h = cv2.calcHist([hsv], [channel], mask, [bins], list(rng)).ravel()
        hists.append(h / (h.sum() + 1e-7))
    return np.concatenate(hists).astype(np.float32)


def extract_features(image_bgr: np.ndarray, cfg: FeatureConfig | None = None) -> np.ndarray:
    """Return a 1-D feature vector: HOG(enhanced green) ++ HSV colour histogram."""
    cfg = cfg or FeatureConfig()
    resized, enhanced = preprocess(image_bgr, cfg)
    hog_vec = hog(
        enhanced,
        orientations=cfg.orientations,
        pixels_per_cell=cfg.pixels_per_cell,
        cells_per_block=cfg.cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)
    parts = [hog_vec]
    if cfg.color_histogram_bins > 0:
        parts.append(color_histogram(resized, cfg.color_histogram_bins))
    return np.concatenate(parts)


def extract_features_from_path(path: str | Path, cfg: FeatureConfig | None = None) -> np.ndarray:
    return extract_features(load_image(path), cfg)
