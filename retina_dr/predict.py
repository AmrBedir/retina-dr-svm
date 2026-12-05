"""Classify one or more fundus images from the command line.

Usage:
    python -m retina_dr.predict path/to/image.png [more images...] [--json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import DEFAULT_MODEL_PATH
from .model import RetinaClassifier


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--json", action="store_true", help="Print results as JSON")
    args = parser.parse_args(argv)

    clf = RetinaClassifier(args.model)
    results = {str(p): clf.predict_path(p) for p in args.images}

    if args.json:
        print(json.dumps(results, indent=2))
        return
    for path, r in results.items():
        print(f"{path}: {r['class_name']} (grade {r['label']}, confidence {r['confidence']:.1%})")


if __name__ == "__main__":
    main()
