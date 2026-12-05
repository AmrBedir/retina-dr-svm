"""Model definition, persistence and inference."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import CLASS_NAMES, DEFAULT_MODEL_PATH, FeatureConfig
from .features import extract_features, load_image


def build_pipeline(
    C: float = 10.0,
    gamma: str | float = "scale",
    pca_components: int | float = 0.95,
    random_state: int = 42,
) -> Pipeline:
    """StandardScaler -> PCA -> RBF-SVM with balanced class weights."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_components, whiten=True, random_state=random_state)),
            (
                "svm",
                SVC(
                    kernel="rbf",
                    C=C,
                    gamma=gamma,
                    class_weight="balanced",
                    probability=True,
                    random_state=random_state,
                ),
            ),
        ]
    )


def save_model(
    pipeline: Pipeline,
    feature_config: FeatureConfig,
    path: str | Path = DEFAULT_MODEL_PATH,
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Save the fitted pipeline together with the feature settings it needs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "feature_config": asdict(feature_config),
        "class_names": CLASS_NAMES,
        "metrics": metrics or {},
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, path, compress=3)
    return path


class RetinaClassifier:
    """Loads a saved model bundle and classifies fundus images."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model file not found: {model_path}\n"
                "Train one with `python -m retina_dr.train` or download the "
                "pre-trained model from the GitHub Releases page."
            )
        bundle = joblib.load(model_path)
        self.pipeline: Pipeline = bundle["pipeline"]
        cfg = dict(bundle["feature_config"])
        for key in ("image_size", "pixels_per_cell", "cells_per_block", "clahe_tile_grid"):
            cfg[key] = tuple(cfg[key])
        self.feature_config = FeatureConfig(**cfg)
        self.class_names: dict[int, str] = bundle["class_names"]
        self.metrics: dict[str, Any] = bundle.get("metrics", {})

    def predict_image(self, image_bgr: np.ndarray) -> dict[str, Any]:
        features = extract_features(image_bgr, self.feature_config).reshape(1, -1)
        proba = self.pipeline.predict_proba(features)[0]
        classes = self.pipeline.classes_
        best = int(np.argmax(proba))
        label = int(classes[best])
        return {
            "label": label,
            "class_name": self.class_names[label],
            "confidence": float(proba[best]),
            "probabilities": {
                self.class_names[int(c)]: float(p) for c, p in zip(classes, proba)
            },
        }

    def predict_path(self, path: str | Path) -> dict[str, Any]:
        return self.predict_image(load_image(path))
