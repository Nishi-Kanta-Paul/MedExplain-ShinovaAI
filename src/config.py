"""
config.py — Hyperparameters, paths, and device configuration for ShinovaAI.

CPU Auto-Scale: When running on CPU (local machine), small-scale defaults
are automatically applied so you can test the pipeline quickly without a GPU.
Override any value by passing it explicitly to train_model() / run_evaluation().
"""

from pathlib import Path

import torch

# ─────────────────────────────────────────────
# Project Root (resolved relative to this file)
# ─────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent   # MedExplain_ShinovaAI/

# ─────────────────────────────────────────────
# Data Paths
# ─────────────────────────────────────────────
DATA_ROOT        = ROOT / "data" / "processed"  # {train,test}/{benign,malignant}
RAW_DATA_ROOT    = ROOT / "data" / "raw"        # original CSVs, masks, etc.
IMAGES_ROOT      = ROOT / "data" / "images"     # raw JPEG/DCM pool
MASK_ROOT        = ROOT / "data" / "masks"

# ─────────────────────────────────────────────
# Experiment Paths
# ─────────────────────────────────────────────
EXPERIMENTS_ROOT = ROOT / "experiments"
SHINOVA_EXP      = EXPERIMENTS_ROOT / "ShinovaAI"
SHINOVA_CKPT     = SHINOVA_EXP / "checkpoints"
SHINOVA_LOGS     = SHINOVA_EXP / "logs"
SHINOVA_RESULTS  = SHINOVA_EXP / "results.json"

# Legacy aliases (used by evaluate.py / inference.py)
OUT_MODELS  = SHINOVA_CKPT
OUT_RESULTS = SHINOVA_LOGS
OUT_EXPL    = ROOT / "outputs" / "explanations"

# ─────────────────────────────────────────────
# Output Paths (paper-ready)
# ─────────────────────────────────────────────
OUTPUTS_ROOT    = ROOT / "outputs"
FIGURES_DIR     = OUTPUTS_ROOT / "figures"
TABLES_DIR      = OUTPUTS_ROOT / "tables"
EXPLANATIONS_DIR = OUTPUTS_ROOT / "explanations"

# ─────────────────────────────────────────────
# Device Detection
# ─────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_ON_GPU = DEVICE.type == "cuda"

# ─────────────────────────────────────────────
# Model Architecture
# ─────────────────────────────────────────────
IMAGE_SIZE              = 224
NUM_CLASSES             = 2
DROPOUT                 = 0.4
UNFREEZE_FEATURE_LAYERS = 2
CLASS_NAMES: list[str]  = ["benign", "malignant"]

# ─────────────────────────────────────────────
# Training Hyperparameters
#   GPU  → full-scale (paper settings)
#   CPU  → small-scale (quick local testing/debugging)
# ─────────────────────────────────────────────
if _ON_GPU:
    EPOCHS          = 50
    BATCH_SIZE      = 32
    LEARNING_RATE   = 1e-4
    WEIGHT_DECAY    = 1e-5
    LABEL_SMOOTHING = 0.1
    NUM_WORKERS     = 4
else:
    # CPU / local dev mode — fast iteration
    EPOCHS          = 3           # just a few epochs to verify the pipeline works
    BATCH_SIZE      = 8           # small batch fits in RAM
    LEARNING_RATE   = 1e-4        # same LR is fine
    WEIGHT_DECAY    = 1e-5
    LABEL_SMOOTHING = 0.1
    NUM_WORKERS     = 0           # 0 avoids multiprocessing issues on some OS


def ensure_dirs() -> None:
    """Create all required output directories if they don't exist."""
    for d in [
        DATA_ROOT, RAW_DATA_ROOT, IMAGES_ROOT, MASK_ROOT,
        SHINOVA_CKPT, SHINOVA_LOGS,
        FIGURES_DIR, TABLES_DIR, EXPLANATIONS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def print_config() -> None:
    """Print current configuration (useful at run start)."""
    print(f"{'─'*45}")
    print(f"  ShinovaAI Configuration")
    print(f"{'─'*45}")
    print(f"  Device     : {DEVICE}  ({'GPU — full scale' if _ON_GPU else 'CPU — small scale auto-selected'})")
    print(f"  Epochs     : {EPOCHS}")
    print(f"  Batch size : {BATCH_SIZE}")
    print(f"  LR         : {LEARNING_RATE}")
    print(f"  Workers    : {NUM_WORKERS}")
    print(f"  Image size : {IMAGE_SIZE}×{IMAGE_SIZE}")
    print(f"  Data root  : {DATA_ROOT}")
    print(f"  Ckpt dir   : {SHINOVA_CKPT}")
    print(f"{'─'*45}")
