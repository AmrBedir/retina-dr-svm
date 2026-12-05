"""Train and evaluate the diabetic-retinopathy classifier.

Usage:
    python -m retina_dr.train                      # default settings
    python -m retina_dr.train --tune               # grid-search C / gamma / PCA
    python -m retina_dr.train --data-dir path/to/colored_images
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from .config import (
    CLASS_NAMES,
    DEFAULT_DATA_DIR,
    DEFAULT_MODEL_PATH,
    DEFAULT_REPORTS_DIR,
    FeatureConfig,
)
from .data import extract_dataset_features, list_dataset
from .model import build_pipeline, save_model


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = sorted(CLASS_NAMES)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=[CLASS_NAMES[i] for i in labels],
            output_dict=True,
            zero_division=0,
        ),
    }


def plot_confusion_matrix(cm: list[list[int]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_arr = np.asarray(cm)
    norm = cm_arr / cm_arr.sum(axis=1, keepdims=True).clip(min=1)
    names = [CLASS_NAMES[i] for i in sorted(CLASS_NAMES)]

    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=150)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalised)")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(
                j, i, f"{cm_arr[i, j]}\n{norm[i, j]:.0%}",
                ha="center", va="center", fontsize=8,
                color="white" if norm[i, j] > 0.5 else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--C", type=float, default=10.0)
    parser.add_argument("--pca", type=float, default=0.95, help="PCA components (int) or variance ratio (0-1)")
    parser.add_argument("--tune", action="store_true", help="Grid-search hyper-parameters with 5-fold CV")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)

    cfg = FeatureConfig()
    paths, y = list_dataset(args.data_dir)
    print(f"Found {len(paths)} images in {args.data_dir}")
    for label, name in CLASS_NAMES.items():
        print(f"  {label} {name:<17} {(y == label).sum():>5}")

    t0 = time.perf_counter()
    X = extract_dataset_features(paths, cfg, n_jobs=args.n_jobs)
    print(f"Feature matrix: {X.shape} ({time.perf_counter() - t0:.1f}s)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )

    pca = int(args.pca) if args.pca >= 1 else args.pca
    pipeline = build_pipeline(C=args.C, pca_components=pca, random_state=args.seed)

    t0 = time.perf_counter()
    if args.tune:
        grid = GridSearchCV(
            pipeline,
            param_grid={
                "pca__n_components": [0.90, 0.95, 256],
                "svm__C": [1, 3, 10, 30],
                "svm__gamma": ["scale", 1e-3, 3e-4],
            },
            scoring="f1_macro",
            cv=StratifiedKFold(5, shuffle=True, random_state=args.seed),
            n_jobs=args.n_jobs,
            verbose=1,
        )
        grid.fit(X_train, y_train)
        pipeline = grid.best_estimator_
        print(f"Best params: {grid.best_params_}  (CV macro-F1 {grid.best_score_:.4f})")
    else:
        pipeline.fit(X_train, y_train)
    print(f"Training finished in {time.perf_counter() - t0:.1f}s")

    metrics = evaluate(y_test, pipeline.predict(X_test))
    metrics["n_train"] = int(len(y_train))
    metrics["n_test"] = int(len(y_test))
    metrics["params"] = {
        k: (v if isinstance(v, (int, float, str)) else str(v))
        for k, v in pipeline.get_params().items()
        if k.startswith(("pca__n_components", "svm__C", "svm__gamma"))
    }
    metrics["pca_components_kept"] = int(pipeline.named_steps["pca"].n_components_)

    print("\n=== Hold-out test results ===")
    for key in ("accuracy", "balanced_accuracy", "macro_f1", "quadratic_weighted_kappa"):
        print(f"{key:<26} {metrics[key]:.4f}")
    print()
    print(
        classification_report(
            y_test,
            pipeline.predict(X_test),
            target_names=[CLASS_NAMES[i] for i in sorted(CLASS_NAMES)],
            zero_division=0,
        )
    )

    model_path = save_model(pipeline, cfg, args.model_out, metrics)
    print(f"Model saved to {model_path}")

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    (args.reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion_matrix(metrics["confusion_matrix"], args.reports_dir / "confusion_matrix.png")
    print(f"Reports written to {args.reports_dir}")


if __name__ == "__main__":
    main()
