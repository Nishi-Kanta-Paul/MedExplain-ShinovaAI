#!/usr/bin/env bash
# scripts/train.sh — Full ShinovaAI pipeline: train → evaluate → explain
#
# Usage:
#   bash scripts/train.sh                        # full run with defaults
#   bash scripts/train.sh --epochs 10            # override epochs
#   bash scripts/train.sh --epochs 5 --batch-size 8  # quick local test
#
# Mirrors what colab_dermavit_runner.ipynb runs end-to-end.

set -euo pipefail

# ── Resolve paths ────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# ── Activate virtualenv if present ──────────────────────────────────────────
if [ -d ".venv" ]; then
    source .venv/bin/activate
fi

# ── Print banner ─────────────────────────────────────────────────────────────
echo "════════════════════════════════════════════"
echo "  ShinovaAI — Full Pipeline Runner"
echo "  $(python --version 2>&1)"
echo "  Project: $PROJECT_ROOT"
echo "════════════════════════════════════════════"

# ── Step 1: Train ─────────────────────────────────────────────────────────────
echo ""
echo "▶  [1/3] Training ShinovaAI ..."
python src/main.py --mode train "$@"

# ── Step 2: Evaluate ──────────────────────────────────────────────────────────
echo ""
echo "▶  [2/3] Evaluating best checkpoint ..."
python src/main.py --mode evaluate

# ── Step 3: Explain (first test image) ────────────────────────────────────────
echo ""
echo "▶  [3/3] Generating Grad-CAM + LIME explanation ..."

# Find the first available test image
FIRST_IMAGE=$(find data/processed/test -name "*.jpg" -print -quit 2>/dev/null || true)

if [ -n "$FIRST_IMAGE" ]; then
    python src/main.py --mode explain --image "$FIRST_IMAGE" --no-plot
    echo "   Explanations saved → outputs/explanations/"
else
    echo "   ⚠  No processed test images found. Skipping explain step."
    echo "   Run: python src/main.py --mode explain --image <path>"
fi

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
echo "════════════════════════════════════════════"
echo "  ✅ Pipeline complete!"
echo "  Checkpoints → experiments/ShinovaAI/checkpoints/"
echo "  Metrics     → experiments/ShinovaAI/results.json"
echo "  Figures     → outputs/explanations/"
echo "════════════════════════════════════════════"
