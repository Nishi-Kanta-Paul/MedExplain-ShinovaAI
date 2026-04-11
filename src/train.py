"""
train.py — Training loop for ShinovaAI.
"""

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from config import (
    BATCH_SIZE, DATA_ROOT, DEVICE, EPOCHS, LABEL_SMOOTHING,
    LEARNING_RATE, NUM_WORKERS, SHINOVA_CKPT, SHINOVA_LOGS,
    SHINOVA_RESULTS, WEIGHT_DECAY,
)
from dataset import build_dataloaders, prepare_dataset_from_unzipped
from evaluate import validate
from model import build_model
from utils import save_json


def train_model(
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    label_smoothing: float = LABEL_SMOOTHING,
    num_workers: int = NUM_WORKERS,
) -> nn.Module:
    """Full ShinovaAI training loop.

    Saves:
        - Best checkpoint → experiments/ShinovaAI/checkpoints/best_shinova.pth
        - Training history → experiments/ShinovaAI/logs/train_history.json
        - Final metrics  → experiments/ShinovaAI/results.json

    Returns:
        The trained model (best checkpoint loaded).
    """
    # Ensure output paths exist.
    SHINOVA_CKPT.mkdir(parents=True, exist_ok=True)
    SHINOVA_LOGS.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, class_to_idx = build_dataloaders(
        DATA_ROOT, batch_size=batch_size, num_workers=num_workers
    )

    model = build_model().to(DEVICE)
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    best_auc = -1.0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for images, labels, _ in progress:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            progress.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()

        metrics = validate(model, val_loader, DEVICE)
        train_loss = running_loss / len(train_loader.dataset)
        row = {"epoch": epoch, "train_loss": float(train_loss), **metrics}
        history.append(row)
        print(row)

        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": class_to_idx,
                    "metrics": metrics,
                },
                SHINOVA_CKPT / "best_shinova.pth",
            )

    save_json(history, SHINOVA_LOGS / "train_history.json")
    save_json(history[-1], SHINOVA_RESULTS)

    # Reload best checkpoint before returning.
    ckpt = torch.load(SHINOVA_CKPT / "best_shinova.pth", map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    return model
