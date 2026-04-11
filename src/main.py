"""
main.py — CLI entry point for ShinovaAI.

Usage:
    python src/main.py --mode train
    python src/main.py --mode evaluate
    python src/main.py --mode explain --image path/to/image.jpg
    python src/main.py --mode train --epochs 10 --batch-size 16 --lr 5e-5
"""

import argparse
import sys
from pathlib import Path

# Allow running as `python src/main.py` from project root.
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    BATCH_SIZE, DEVICE, EPOCHS, LABEL_SMOOTHING,
    LEARNING_RATE, NUM_WORKERS, WEIGHT_DECAY,
    ensure_dirs,
)
from utils import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ShinovaAI — Breast Cancer Classification & Explainability",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["train", "evaluate", "explain"],
        required=True,
        help="Pipeline mode to run.",
    )
    # Shared
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    # Train
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--label-smoothing", type=float, default=LABEL_SMOOTHING)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    # Evaluate / Explain
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pth checkpoint.")
    # Explain
    parser.add_argument("--image", type=str, default=None, help="Image path for explain mode.")
    parser.add_argument(
        "--no-save", action="store_true", help="Skip saving explanation outputs to disk."
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="Skip displaying the matplotlib plot."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    ensure_dirs()

    print(f"[ShinovaAI] Mode: {args.mode} | Device: {DEVICE} | Seed: {args.seed}")

    if args.mode == "train":
        from train import train_model
        model = train_model(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            num_workers=args.num_workers,
        )
        print("[ShinovaAI] Training complete.")

    elif args.mode == "evaluate":
        from evaluate import run_evaluation
        checkpoint = Path(args.checkpoint) if args.checkpoint else None
        metrics = run_evaluation(checkpoint_path=checkpoint, batch_size=args.batch_size)
        print("[ShinovaAI] Evaluation complete:", metrics)

    elif args.mode == "explain":
        if args.image is None:
            print("ERROR: --image is required for explain mode.", file=sys.stderr)
            sys.exit(1)
        from inference import run_inference
        checkpoint = Path(args.checkpoint) if args.checkpoint else None
        run_inference(
            image_path=args.image,
            checkpoint_path=checkpoint,
            save_outputs=not args.no_save,
            show_plot=not args.no_plot,
        )


if __name__ == "__main__":
    main()
