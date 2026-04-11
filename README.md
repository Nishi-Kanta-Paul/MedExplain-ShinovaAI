# MedExplain: ShinovaAI — Explainable Breast Cancer Classification from Mammography

## Abstract

Accurate and interpretable classification of mammographic lesions is critical for clinical decision support in breast cancer screening. We present **ShinovaAI**, a fine-tuned MobileNetV2 pipeline that jointly optimizes diagnostic accuracy and explainability on the CBIS-DDSM benchmark. ShinovaAI integrates three complementary post-hoc explanation methods—Gradient-weighted Class Activation Mapping (Grad-CAM), Local Interpretable Model-Agnostic Explanations (LIME), and a rule-based radiological text reporter—to produce human-readable justifications alongside binary benign/malignant predictions. We report AUC, sensitivity, specificity, F1, and novel XAI quality metrics (faithfulness score, explanation stability, pointing game accuracy), and compare against ResNet-50, VGG-16, and a frozen MobileNetV2 baseline to isolate the contribution of our partial-unfreeze fine-tuning strategy.

---

## 1. Introduction

Deep learning models for medical image analysis routinely achieve radiologist-level accuracy, yet their deployment in clinical practice is hindered by opacity—practitioners cannot verify *why* a model fires a particular prediction. Explainability is especially paramount in mammography, where false negatives carry life-threatening consequences and false positives cause unnecessary biopsies.

This work addresses the dual challenge of accuracy and interpretability with a lightweight, reproducible pipeline built on publicly available data. Our contributions are:

1. A fine-tuned MobileNetV2 classifier (**ShinovaAI**) trained on CBIS-DDSM with weighted sampling and label smoothing.
2. A multi-method explainability layer combining Grad-CAM, LIME, and GLCM-based textual reporting.
3. Quantitative XAI evaluation via faithfulness score, explanation stability, and pointing game accuracy.
4. A fair multi-baseline comparison isolating fine-tuning strategy from backbone choice.

---

## 2. Dataset

**CBIS-DDSM** (Curated Breast Imaging Subset of DDSM) provides 3,568 annotated mammographic cases (mass and calcification) with standardized train/test splits, pathological labels (benign / malignant), and ROI segmentation masks.

```
data/
├── images/raw_jpeg/    ← Raw mammogram JPEG pool (UID-named DICOM-exported)
├── raw/                ← CBIS-DDSM metadata CSVs
│   ├── mass_case_description_{train,test}_set.csv
│   └── calc_case_description_{train,test}_set.csv
└── processed/          ← Auto-built by dataset.py
    ├── train/{benign,malignant}/
    └── test/{benign,malignant}/
```

---

## 3. Method

### 3.1 ShinovaAI Architecture

| Component | Details |
|---|---|
| Backbone | MobileNetV2 (ImageNet pre-trained, IMAGENET1K_V2) |
| Fine-tuning | Last 2 inverted-residual blocks unfrozen |
| Classifier | Dropout(0.4) → Linear(1280 → 2) |
| Input | 224 × 224, ImageNet normalisation |

### 3.2 Training Protocol

| Hyperparameter | GPU | CPU (auto) |
|---|---|---|
| Epochs | 50 | 3 |
| Batch size | 32 | 8 |
| Optimizer | Adam | Adam |
| LR | 1×10⁻⁴ | 1×10⁻⁴ |
| LR schedule | CosineAnnealingLR | CosineAnnealingLR |
| Weight decay | 1×10⁻⁵ | 1×10⁻⁵ |
| Label smoothing | 0.1 | 0.1 |
| Sampling | WeightedRandom | WeightedRandom |

`config.py` detects the device automatically and selects the appropriate scale.

### 3.3 Data Augmentation (training only)

- Random horizontal / vertical flip (*p* = 0.5)
- Random rotation ±15°
- Color jitter: brightness, contrast ±0.2
- Additive Gaussian noise (σ = 0.01)

### 3.4 Explainability Methods

| Method | Mechanism | Output |
|---|---|---|
| **Grad-CAM** | Gradient-weighted feature activation | Heatmap overlay |
| **LIME** | Superpixel-level local linear approximation | Boundary visualization |
| **Text Report** | GLCM texture + region morphology rules | Radiological sentence |

### 3.5 XAI Evaluation Metrics

| Metric | Definition |
|---|---|
| **Faithfulness score** | Mean probability drop after masking top-10% activated pixels |
| **Explanation stability** | Mean Pearson correlation of CAMs under additive Gaussian perturbations |
| **Pointing game accuracy** | Fraction of cases where the CAM peak lies within the annotated ROI |

---

## 4. Baselines

| Model | Fine-tuning strategy | Output path |
|---|---|---|
| ShinovaAI | MobileNetV2 — last 2 blocks unfrozen | `experiments/ShinovaAI/` |
| MobileNetV2 (frozen) | All features frozen — classifier only | `experiments/mobilenet_b2/` |
| ResNet-50 | layer4 unfrozen | `experiments/resnet50/` |
| VGG-16 | All features frozen, FC head retrained | `experiments/vgg16/` |

---

## 5. Project Structure

```
MedExplain_ShinovaAI/
├── src/                         ← Core implementation
│   ├── config.py                ← Hyperparameters & paths (CPU/GPU auto-scale)
│   ├── dataset.py               ← CBIS-DDSM loading, augmentation, weighted sampler
│   ├── model.py                 ← ShinovaAI (MobileNetV2 fine-tune)
│   ├── train.py                 ← Training loop with AUC-based checkpointing
│   ├── evaluate.py              ← Acc / Prec / Sensitivity / Specificity / F1 / AUC
│   ├── explainability.py        ← Grad-CAM, LIME, text report, XAI metrics
│   ├── inference.py             ← Single-image predict + explain
│   ├── utils.py                 ← set_seed, save_json, load_json
│   └── main.py                  ← CLI entry point (argparse)
├── baselines/
│   ├── train_resnet50.py
│   ├── train_mobilenet_b2.py    ← MobileNetV2 frozen baseline
│   ├── train_vgg16.py
│   └── compare_results.py       ← Aggregates results → outputs/tables/comparison.csv
├── experiments/                  ← Per-run artefacts
│   ├── ShinovaAI/{checkpoints/,logs/,results.json}
│   ├── resnet50/
│   ├── mobilenet_b2/
│   └── vgg16/
├── outputs/
│   ├── figures/
│   ├── tables/                   ← comparison.csv
│   └── explanations/             ← Per-image Grad-CAM, LIME, text reports
├── notebooks/
│   └── colab_dermavit_runner.ipynb   ← Google Colab runner (dynamic image count)
├── scripts/
│   └── train.sh                  ← Full pipeline shortcut
├── data/
│   ├── images/raw_jpeg/
│   ├── raw/                      ← CSV metadata
│   └── processed/                ← Auto-generated
├── docs/architecture.mmd
└── requirements.txt
```

---

## 6. Reproducibility

```bash
git clone https://github.com/<user>/MedExplain-ShinovaAI.git
cd MedExplain-ShinovaAI
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

All random seeds are fixed via `utils.set_seed(42)` across Python, NumPy, and PyTorch (deterministic cuDNN).

---

## 7. Usage

### 7.1 Full Pipeline (local)

```bash
# One command — trains, evaluates, and explains
bash scripts/train.sh

# Individual modes
python src/main.py --mode train    --epochs 50 --batch-size 32
python src/main.py --mode evaluate
python src/main.py --mode explain  --image path/to/image.jpg
```

### 7.2 Baseline Comparison

```bash
python baselines/train_resnet50.py
python baselines/train_mobilenet_b2.py
python baselines/train_vgg16.py
python baselines/compare_results.py
# → outputs/tables/comparison.csv
```

### 7.3 Google Colab

Open `notebooks/colab_shinovaAI_runner.ipynb` in Colab (T4 GPU recommended):
1. Mount Google Drive (dataset must be uploaded once)
2. Set `NUM_IMAGES` in the form widget (e.g. 50, 200, 0 = all)
3. Run all cells — the notebook clones this repo and calls the `.py` scripts end-to-end

---

## 8. Requirements

```
torch>=2.2.0          torchvision>=0.17.0
tqdm>=4.66.0          numpy>=1.26.0
pandas>=2.2.0         scikit-learn>=1.4.0
scikit-image>=0.23.0  opencv-python-headless>=4.9.0
matplotlib>=3.8.0     pydicom>=2.4.0
Pillow>=10.2.0        lime>=0.2.0.1
grad-cam>=1.5.0
```

---
