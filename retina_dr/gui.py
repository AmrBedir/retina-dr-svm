"""Desktop GUI for classifying a single fundus image.

Usage:
    python -m retina_dr.gui [--model models/retina_svm.joblib]
"""

from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from .config import CLASS_NAMES, DEFAULT_MODEL_PATH
from .model import RetinaClassifier

GRADE_COLORS = {0: "#2e7d32", 1: "#9e9d24", 2: "#ef6c00", 3: "#c62828", 4: "#6a1b9a"}
PREVIEW_SIZE = (300, 300)


class RetinaApp:
    def __init__(self, root: tk.Tk, classifier: RetinaClassifier):
        self.root = root
        self.clf = classifier
        self._photo: ImageTk.PhotoImage | None = None

        root.title("Diabetic Retinopathy Classifier")
        root.geometry("460x680")
        root.resizable(False, False)

        ttk.Label(root, text="Diabetic Retinopathy Grading", font=("Segoe UI", 15, "bold")).pack(pady=(14, 2))
        ttk.Label(root, text="HOG + SVM · APTOS 2019", foreground="#666").pack()

        ttk.Button(root, text="Select fundus image…", command=self.browse).pack(pady=12)

        self.image_label = tk.Label(root, text="No image selected", width=40, height=18,
                                    relief="groove", bg="#fafafa")
        self.image_label.pack(pady=4)

        self.result_label = tk.Label(root, text="Result: –", font=("Segoe UI", 14, "bold"))
        self.result_label.pack(pady=(12, 6))

        frame = ttk.Frame(root)
        frame.pack(fill="x", padx=30)
        self.bars: dict[str, ttk.Progressbar] = {}
        self.values: dict[str, ttk.Label] = {}
        for i, name in CLASS_NAMES.items():
            ttk.Label(frame, text=name, width=16).grid(row=i, column=0, sticky="w", pady=2)
            bar = ttk.Progressbar(frame, length=200, maximum=100)
            bar.grid(row=i, column=1, padx=6)
            val = ttk.Label(frame, text="", width=6)
            val.grid(row=i, column=2)
            self.bars[name], self.values[name] = bar, val

        ttk.Label(root, text="For research/education only, not a medical device.",
                  foreground="#999", font=("Segoe UI", 8)).pack(side="bottom", pady=8)

    def browse(self) -> None:
        path = filedialog.askopenfilename(
            title="Select retina image",
            filetypes=[("Images", "*.png *.jpg *.jpeg"), ("All files", "*.*")],
        )
        if path:
            self.show_image(Path(path))
            self.classify(Path(path))

    def show_image(self, path: Path) -> None:
        try:
            img = Image.open(path)
            img.thumbnail(PREVIEW_SIZE)
            self._photo = ImageTk.PhotoImage(img)
            self.image_label.config(image=self._photo, text="", width=PREVIEW_SIZE[0], height=PREVIEW_SIZE[1])
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Display error", f"Could not display image:\n{exc}")

    def classify(self, path: Path) -> None:
        try:
            result = self.clf.predict_path(path)
        except Exception as exc:  # noqa: BLE001
            self.result_label.config(text="Classification failed", fg="red")
            messagebox.showerror("Error", str(exc))
            return
        self.result_label.config(
            text=f"{result['class_name']}  ({result['confidence']:.0%})",
            fg=GRADE_COLORS.get(result["label"], "black"),
        )
        for name, p in result["probabilities"].items():
            self.bars[name]["value"] = p * 100
            self.values[name].config(text=f"{p:.0%}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Diabetic retinopathy classifier GUI")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args(argv)

    root = tk.Tk()
    try:
        clf = RetinaClassifier(args.model)
    except FileNotFoundError as exc:
        root.withdraw()
        messagebox.showerror("Model not found", str(exc))
        return
    RetinaApp(root, clf)
    root.mainloop()


if __name__ == "__main__":
    main()
