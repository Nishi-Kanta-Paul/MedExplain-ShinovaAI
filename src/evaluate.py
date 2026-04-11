"""
evaluate.py — Metrics computation and model evaluation for ShinovaAI.
"""

from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader

from config import BATCH_SIZE, DATA_ROOT, DEVICE, NUM_WORKERS, SHINOVA_CKPT, SHINOVA_LOGS
from dataset import CBISDDSMFolderDataset, get_val_transforms
from model import build_model
from utils import save_json


def validate(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> dict:
    """Run one evaluation pass and return classification metrics.

    Returns:
        dict with keys: accuracy, precision, sensitivity, specificity, f1, auc
    """
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for images, labels, _ in data_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs[:, 1].cpu().tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", zero_division=0
    )
    accuracy = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0

    tn = sum((p == 0 and y == 0) for p, y in zip(all_preds, all_labels))
    fp = sum((p == 1 and y == 0) for p, y in zip(all_preds, all_labels))
    specificity = tn / max(tn + fp, 1)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "sensitivity": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "auc": float(auc),
    }


def run_evaluation(
    checkpoint_path: Path | None = None,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    save_results: bool = True,
) -> dict:
    """Load a checkpoint and evaluate on the test split.

    Args:
        checkpoint_path: Path to a .pth checkpoint. Defaults to the best ShinovaAI ckpt.
        batch_size: Batch size for the test DataLoader.
        num_workers: Workers for data loading.
        save_results: If True, writes metrics to experiments/ShinovaAI/logs/eval_metrics.json.

    Returns:
        Metrics dict.
    """
    if checkpoint_path is None:
        checkpoint_path = SHINOVA_CKPT / "best_shinova.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    class_to_idx = ckpt.get("class_to_idx", {"benign": 0, "malignant": 1})

    model = build_model().to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])

    test_ds = CBISDDSMFolderDataset(
        DATA_ROOT / "test",
        transform=get_val_transforms(),
        class_to_idx=class_to_idx,
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    metrics = validate(model, test_loader, DEVICE)
    print("Evaluation metrics:", metrics)

    if save_results:
        SHINOVA_LOGS.mkdir(parents=True, exist_ok=True)
        save_json(metrics, SHINOVA_LOGS / "eval_metrics.json")

    return metrics
