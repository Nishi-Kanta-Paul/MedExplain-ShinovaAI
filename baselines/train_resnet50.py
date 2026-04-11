"""
baselines/train_resnet50.py — ResNet-50 baseline for CBIS-DDSM breast cancer classification.
Saves checkpoints and results to experiments/resnet50/.
"""

import sys
from pathlib import Path

# Allow importing from src/
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.models import ResNet50_Weights, resnet50
from tqdm import tqdm

from config import (
    BATCH_SIZE, DATA_ROOT, DEVICE, EPOCHS, EXPERIMENTS_ROOT,
    LABEL_SMOOTHING, LEARNING_RATE, NUM_WORKERS, WEIGHT_DECAY,
)
from dataset import build_dataloaders
from evaluate import validate
from utils import save_json, set_seed

EXP_DIR = EXPERIMENTS_ROOT / "resnet50"
CKPT_DIR = EXP_DIR / "checkpoints"
LOG_DIR = EXP_DIR / "logs"


def build_resnet50(num_classes: int = 2, dropout: float = 0.4) -> nn.Module:
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze layer4
    for param in model.layer4.parameters():
        param.requires_grad = True
    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    return model


def main():
    set_seed(42)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, class_to_idx = build_dataloaders(
        DATA_ROOT, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS
    )

    model = build_resnet50().to(DEVICE)
    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    best_auc, history = -1.0, []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, labels, _ in tqdm(train_loader, desc=f"ResNet-50 Epoch {epoch}/{EPOCHS}"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        scheduler.step()

        metrics = validate(model, val_loader, DEVICE)
        train_loss = running_loss / len(train_loader.dataset)
        row = {"epoch": epoch, "train_loss": float(train_loss), **metrics}
        history.append(row)
        print(row)

        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict(),
                 "class_to_idx": class_to_idx, "metrics": metrics},
                CKPT_DIR / "best_resnet50.pth",
            )

    save_json(history, LOG_DIR / "train_history.json")
    save_json(history[-1], EXP_DIR / "results.json")
    print(f"ResNet-50 best AUC: {best_auc:.4f}")


if __name__ == "__main__":
    main()
