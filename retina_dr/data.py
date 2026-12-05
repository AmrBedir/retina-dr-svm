"""Dataset discovery and batch feature extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from .config import CLASS_MAPPING, IMAGE_EXTENSIONS, FeatureConfig
from .features import extract_features_from_path


def list_dataset(data_dir: str | Path) -> tuple[list[Path], np.ndarray]:
    """Return image paths and integer labels from a ``<class_name>/<image>`` folder tree."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {data_dir}\n"
            "Download the dataset and extract it as described in the README."
        )

    paths: list[Path] = []
    labels: list[int] = []
    for class_name, label in CLASS_MAPPING.items():
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            continue
        for p in sorted(class_dir.iterdir()):
            if p.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(p)
                labels.append(label)

    if not paths:
        raise RuntimeError(f"No images found under {data_dir}")
    return paths, np.asarray(labels, dtype=np.int64)


def extract_dataset_features(
    paths: list[Path], cfg: FeatureConfig, n_jobs: int = -1
) -> np.ndarray:
    """Extract features for every image in parallel."""
    feats = Parallel(n_jobs=n_jobs)(
        delayed(extract_features_from_path)(p, cfg)
        for p in tqdm(paths, desc="Extracting features", unit="img")
    )
    return np.vstack(feats)
