<div align="center">

# 👁️ Diabetic Retinopathy Grading with HOG + SVM

**Classical computer-vision pipeline that grades retinal fundus images into the 5 stages of diabetic retinopathy.**

![Python](https://img.shields.io/badge/python-3.9%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-F7931E?logo=scikitlearn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
[![CI](https://github.com/AmrBedir/retina-dr-svm/actions/workflows/ci.yml/badge.svg)](https://github.com/AmrBedir/retina-dr-svm/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

## Overview

Diabetic retinopathy (DR) is a leading cause of preventable blindness. This project grades fundus
photographs on the international clinical DR scale using hand-crafted features and a support vector
machine. No deep learning is involved, so it is fast, light, and easy to read from end to end.

| Grade | Class            |
|:-----:|------------------|
| 0     | No DR            |
| 1     | Mild             |
| 2     | Moderate         |
| 3     | Severe           |
| 4     | Proliferative DR |

It ships with:

- **Training CLI** with optional hyper-parameter search (`GridSearchCV`, 5-fold stratified CV)
- **Prediction CLI** with per-class probabilities and JSON output
- **Desktop GUI** (Tkinter) showing the predicted grade and a confidence bar for each class
- **Evaluation reports**: accuracy, balanced accuracy, macro-F1, **quadratic weighted kappa** (the
  APTOS competition metric), and a confusion-matrix plot
- Unit tests and GitHub Actions CI

## Screenshots

<table>
  <tr>
    <td align="center"><img src="docs/gui_no_dr.png" width="340" alt="GUI: healthy retina classified as No DR"><br><sub>Healthy retina: <b>No DR</b> (99 %)</sub></td>
    <td align="center"><img src="docs/gui_moderate.png" width="340" alt="GUI: retina with exudates classified as Moderate"><br><sub>Visible exudates: <b>Moderate</b> (77 %)</sub></td>
  </tr>
</table>

## Pipeline

```mermaid
flowchart LR
    A[Fundus image] --> B[Resize 224×224]
    B --> C[Green channel + CLAHE]
    B --> D[HSV colour histogram]
    C --> E[HOG descriptor]
    E --> F[Concatenate]
    D --> F
    F --> G[StandardScaler]
    G --> H[PCA · whitening]
    H --> I[RBF SVM · balanced classes]
    I --> J[DR grade + probabilities]
```

**Design choices**

- **Green channel + CLAHE**: in fundus photography, vessels, microaneurysms and haemorrhages show the
  most contrast in the green channel. CLAHE evens out the uneven illumination across the retina.
- **HOG** captures local edge and texture structure such as vessels, exudates and lesions.
- **Colour histogram** (HSV, with the black border masked out) adds global colour cues such as
  yellowish hard exudates.
- **PCA whitening** cuts thousands of HOG dimensions down to a compact space. That speeds up the SVM
  and keeps the saved model small.
- **`class_weight="balanced"`** counters the heavy class imbalance (≈49 % of images are *No DR*).
- The whole preprocessing configuration is **stored inside the model file**, so inference always uses
  exactly the settings the model was trained with.

## Dataset

The project uses the **[APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection)**
images, resized to 224×224 ([Kaggle: *Diabetic Retinopathy 224x224 (2019 Data)*](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-2019-data)).

| Class            | Images |
|------------------|-------:|
| No DR            | 1,805  |
| Mild             |   370  |
| Moderate         |   999  |
| Severe           |   193  |
| Proliferative DR |   295  |
| **Total**        | **3,662** |

The dataset is **not included** in this repository. Download it and arrange it like this:

```
data/
└── colored_images/
    ├── No_DR/
    ├── Mild/
    ├── Moderate/
    ├── Severe/
    └── Proliferate_DR/
```

## Results

Evaluated on a stratified **20 % hold-out test set** (733 images) with the default settings
(`python -m retina_dr.train`):

| Metric | Score |
|---|---:|
| Accuracy | **73.3 %** |
| Quadratic weighted kappa | **0.674** |
| Macro F1 | 0.459 |
| Balanced accuracy | 0.446 |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| No DR | 0.83 | 0.97 | 0.90 | 361 |
| Mild | 0.42 | 0.22 | 0.29 | 74 |
| Moderate | 0.62 | 0.80 | 0.70 | 200 |
| Severe | 0.71 | 0.13 | 0.22 | 39 |
| Proliferative DR | 0.54 | 0.12 | 0.19 | 59 |

<p align="center"><img src="reports/confusion_matrix.png" width="520" alt="Confusion matrix"></p>

The model separates healthy from diseased retinas well (No DR recall 97 %). The rare severe grades
are still hard for hand-crafted features: they are often predicted as *Moderate*. That is the expected
ceiling of a HOG + SVM baseline, and it is where `--tune` or a CNN would help most.

**Pre-trained model:** download `retina_svm.joblib` from the
[latest release](https://github.com/AmrBedir/retina-dr-svm/releases/latest) and place it in `models/`
to use the CLI and GUI without training.

## Installation

```bash
git clone https://github.com/AmrBedir/retina-dr-svm.git
cd retina-dr-svm
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Or install it as a package with console commands:

```bash
pip install -e ".[dev]"
```

## Usage

### 1. Train

```bash
python -m retina_dr.train                 # default hyper-parameters
python -m retina_dr.train --tune          # grid-search PCA size, C and gamma
python -m retina_dr.train --data-dir path/to/colored_images --C 10 --pca 0.95
```

This writes:

- `models/retina_svm.joblib`: the fitted pipeline, feature config and metrics
- `reports/metrics.json`: all evaluation metrics on the held-out 20 % test split
- `reports/confusion_matrix.png`

### 2. Predict from the command line

```bash
python -m retina_dr.predict image1.png image2.png
# image1.png: Moderate (grade 2, confidence 71.4%)

python -m retina_dr.predict image1.png --json
```

### 3. Desktop GUI

```bash
python -m retina_dr.gui
```

Pick a fundus image to see the predicted grade and the probability of each class.

### Use from Python

```python
from retina_dr.model import RetinaClassifier

clf = RetinaClassifier("models/retina_svm.joblib")
print(clf.predict_path("data/colored_images/Moderate/000c1434d8d7.png"))
# {'label': 2, 'class_name': 'Moderate', 'confidence': 0.71, 'probabilities': {...}}
```

## Project structure

```
.
├── retina_dr/
│   ├── config.py        # paths, class mapping, feature parameters
│   ├── features.py      # preprocessing, HOG and colour features
│   ├── data.py          # dataset discovery and parallel feature extraction
│   ├── model.py         # pipeline definition, save/load, RetinaClassifier
│   ├── train.py         # training and evaluation CLI
│   ├── predict.py       # prediction CLI
│   └── gui.py           # Tkinter desktop app
├── tests/               # pytest unit tests
├── .github/workflows/   # CI (lint + tests)
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

## Running tests

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## Future work

- Fundus-specific preprocessing (Ben Graham's Gaussian-blur subtraction, circular crop)
- More texture descriptors (LBP, Gabor filters) and feature fusion
- Treating grading as an ordinal regression problem
- A comparison against a CNN baseline (e.g. EfficientNet transfer learning)

## ⚠️ Disclaimer

This project is for **research and educational purposes only**. It is **not** a medical device and
must not be used for clinical diagnosis.

## License

Released under the [MIT License](LICENSE). The APTOS 2019 dataset is subject to its own terms on Kaggle.

## Author

**Amr Bedir**: [GitHub @AmrBedir](https://github.com/AmrBedir)
