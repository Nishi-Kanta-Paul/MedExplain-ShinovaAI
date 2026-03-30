# MedExplain: ShinovaAI (Reference Implementation)

This repository contains a runnable implementation scaffold for the ShinovaAI pipeline described in your paper design:

1. Preprocess mammograms (CBIS-DDSM)
2. Classify with fine-tuned MobileNetV2
3. Explain predictions using Grad-CAM + LIME
4. Generate rule-based textual interpretation
5. Evaluate both classification and XAI metrics

## Project Structure

```text
MedExplain_ShinovaAI/
├── data/
│   ├── raw/
│   ├── processed/
│   │   ├── train/
│   │   │   ├── benign/
│   │   │   └── malignant/
│   │   └── test/
│   │       ├── benign/
│   │       └── malignant/
│   └── masks/
├── notebooks/
│   └── ShinovaAI.ipynb
├── outputs/
│   ├── models/
│   ├── results/
│   └── explanations/
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Placement

Place images under:

- `data/processed/train/benign`
- `data/processed/train/malignant`
- `data/processed/test/benign`
- `data/processed/test/malignant`

Supported file types: `.png`, `.jpg`, `.jpeg`, `.dcm`.

## Run Pipeline

```bash
jupyter notebook notebooks/ShinovaAI.ipynb
```

Run notebook cells in order. The notebook now contains:

- data preprocessing and augmentation
- MobileNetV2 training
- evaluation metrics
- Grad-CAM and LIME explanation generation
- textual report generation
- optional XAI metric computation

Artifacts are written under `outputs/models`, `outputs/results`, and `outputs/explanations`.

## Notes on Explainability

- The notebook includes Grad-CAM with fallback manual hooks.
- The notebook includes LIME-based superpixel explanations.
- The notebook includes rule-based text interpretation from geometry + texture.
- The notebook includes optional faithfulness and stability metrics.

## Reproducibility

- Uses ImageNet normalization and augmentations from your design.
- Uses weighted random sampling for class imbalance.
- Uses Adam + cosine annealing + label smoothing.

## Caveat

Threshold values in the notebook text-interpretation cell are intentionally configurable heuristics. You should calibrate them on your CBIS-DDSM distribution before reporting clinical-level conclusions.
