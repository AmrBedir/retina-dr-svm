import numpy as np
import pytest

from retina_dr.config import CLASS_MAPPING, CLASS_NAMES, FeatureConfig
from retina_dr.data import list_dataset
from retina_dr.features import extract_features, preprocess
from retina_dr.model import RetinaClassifier, build_pipeline, save_model


def _fake_fundus(seed: int = 0, size: int = 300) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    yy, xx = np.mgrid[:size, :size]
    disk = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (size * 0.45) ** 2
    img[disk] = rng.integers(40, 220, size=(disk.sum(), 3), dtype=np.uint8)
    return img


def test_preprocess_resizes_to_config():
    cfg = FeatureConfig()
    resized, gray = preprocess(_fake_fundus(), cfg)
    assert resized.shape[:2] == cfg.image_size[::-1]
    assert gray.ndim == 2 and gray.dtype == np.uint8


def test_feature_vector_is_deterministic_and_size_invariant():
    cfg = FeatureConfig()
    a = extract_features(_fake_fundus(size=300), cfg)
    b = extract_features(_fake_fundus(size=300), cfg)
    c = extract_features(_fake_fundus(size=512), cfg)
    assert a.ndim == 1
    assert np.array_equal(a, b)
    assert a.shape == c.shape
    assert np.isfinite(a).all()


def test_class_mapping_matches_names():
    assert sorted(CLASS_MAPPING.values()) == sorted(CLASS_NAMES)


def test_list_dataset(tmp_path):
    import cv2

    for name in ("No_DR", "Severe"):
        d = tmp_path / name
        d.mkdir()
        cv2.imwrite(str(d / "a.png"), _fake_fundus())
    (tmp_path / "No_DR" / "notes.txt").write_text("ignored")
    paths, labels = list_dataset(tmp_path)
    assert len(paths) == 2
    assert sorted(labels.tolist()) == [CLASS_MAPPING["No_DR"], CLASS_MAPPING["Severe"]]


def test_list_dataset_missing_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        list_dataset(tmp_path / "missing")


def test_train_save_load_roundtrip(tmp_path):
    cfg = FeatureConfig()
    X = np.stack([extract_features(_fake_fundus(seed=i), cfg) for i in range(25)])
    y = np.arange(25) % 5
    pipe = build_pipeline(pca_components=10).fit(X, y)
    path = save_model(pipe, cfg, tmp_path / "m.joblib", {"accuracy": 1.0})

    clf = RetinaClassifier(path)
    result = clf.predict_image(_fake_fundus(seed=99))
    assert result["label"] in CLASS_NAMES
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-6
    assert clf.metrics["accuracy"] == 1.0
