"""
dataset.py — Data loading, augmentation, and dataset utilities for ShinovaAI.
"""

import shutil
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import pydicom
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from config import CLASS_NAMES, IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS


# ─────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────

class AddGaussianNoise:
    """Add small Gaussian noise after ToTensor for robustness."""

    def __init__(self, std: float = 0.01):
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor + self.std * torch.randn_like(tensor)


def get_train_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        AddGaussianNoise(0.01),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def get_val_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

class CBISDDSMFolderDataset(Dataset):
    """Folder-based dataset for CBIS-DDSM.

    Expected structure::

        data/processed/{train|test}/{benign|malignant}/*
    """

    def __init__(
        self,
        root_dir: Path,
        transform: Optional[Callable] = None,
        class_to_idx: Optional[dict] = None,
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform

        classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        if not classes:
            raise ValueError(f"No class directories found in {self.root_dir}")

        self.class_to_idx = class_to_idx or {name: i for i, name in enumerate(classes)}
        self.samples: list[tuple[Path, int]] = []

        for class_name in classes:
            class_dir = self.root_dir / class_name
            label = self.class_to_idx[class_name]
            for file_path in sorted(class_dir.rglob("*")):
                if file_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".dcm"}:
                    self.samples.append((file_path, label))

        if not self.samples:
            raise ValueError(f"No valid image files found in {self.root_dir}")

        self.targets = [label for _, label in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _read_image(file_path: Path) -> Image.Image:
        if file_path.suffix.lower() == ".dcm":
            dcm = pydicom.dcmread(str(file_path))
            pixels = dcm.pixel_array.astype(np.float32)
            pixels -= pixels.min()
            pixels = (pixels / (pixels.max() + 1e-8) * 255.0).astype(np.uint8)
            return Image.fromarray(pixels).convert("RGB")
        return Image.open(file_path).convert("RGB")

    def __getitem__(self, idx: int):
        file_path, label = self.samples[idx]
        image = self._read_image(file_path)
        if self.transform is not None:
            image = self.transform(image)
        return image, label, str(file_path)


# ─────────────────────────────────────────────
# Sampler
# ─────────────────────────────────────────────

def build_weighted_sampler(targets: list[int]) -> WeightedRandomSampler:
    """Return a WeightedRandomSampler that balances class frequency."""
    counts = Counter(targets)
    class_weights = {label: 1.0 / count for label, count in counts.items()}
    sample_weights = torch.tensor([class_weights[t] for t in targets], dtype=torch.double)
    return WeightedRandomSampler(
        sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


# ─────────────────────────────────────────────
# DataLoader builders
# ─────────────────────────────────────────────

def build_dataloaders(
    data_root: Path,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> tuple[DataLoader, DataLoader, dict]:
    """Build train and validation DataLoaders from *data_root*.

    Returns:
        (train_loader, val_loader, class_to_idx)
    """
    train_ds = CBISDDSMFolderDataset(
        data_root / "train",
        transform=get_train_transforms(),
    )
    val_ds = CBISDDSMFolderDataset(
        data_root / "test",
        transform=get_val_transforms(),
        class_to_idx=train_ds.class_to_idx,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=build_weighted_sampler(train_ds.targets),
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, train_ds.class_to_idx


# ─────────────────────────────────────────────
# Dataset Preparation Utility
# ─────────────────────────────────────────────

def _normalize_pathology(value: str) -> Optional[str]:
    text = str(value).strip().upper()
    if text.startswith("MALIGNANT"):
        return "malignant"
    if text.startswith("BENIGN"):
        return "benign"
    return None


def prepare_dataset_from_unzipped(
    extracted_root: Path,
    output_root: Path,
    max_per_split: Optional[int] = None,
) -> None:
    """Build data/processed/{train,test}/{benign,malignant} from unzipped CSV metadata.

    Safe to run multiple times; skips rebuild if output already populated.
    """
    train_benign = output_root / "train" / "benign"
    train_malignant = output_root / "train" / "malignant"
    test_benign = output_root / "test" / "benign"
    test_malignant = output_root / "test" / "malignant"

    expected_dirs = [train_benign, train_malignant, test_benign, test_malignant]
    for d in expected_dirs:
        d.mkdir(parents=True, exist_ok=True)

    if any(d.glob("*.jpg") for d in expected_dirs):
        print("Processed dataset already exists. Skipping rebuild.")
        return

    # CSVs live directly in data/raw/ (e.g. data/raw/mass_case_description_train_set.csv)
    csv_root = extracted_root
    # Image pool: data/images/raw_jpeg/ (the nested UID directories)
    image_pool_root = extracted_root.parent / "images" / "raw_jpeg"
    if not csv_root.exists() or not image_pool_root.exists():
        raise FileNotFoundError(
            f"Missing expected unzipped dataset folders under {extracted_root}"
        )

    all_images = list(image_pool_root.rglob("*.jpg")) + list(image_pool_root.rglob("*.png"))
    image_by_name: dict[str, Path] = {}
    for p in all_images:
        image_by_name.setdefault(p.name, p)

    def process_csv(csv_name: str, split: str) -> int:
        csv_path = csv_root / csv_name
        if not csv_path.exists():
            return 0
        df = pd.read_csv(csv_path)
        copied = 0
        for _, row in df.iterrows():
            label = _normalize_pathology(row.get("pathology", ""))
            if label is None:
                continue
            rel_path = str(row.get("image file path", "")).strip()
            filename = Path(rel_path).name
            if filename.lower().endswith(".dcm"):
                filename = filename.replace(".dcm", ".jpg")
            src = image_by_name.get(filename)
            if src is None:
                continue
            dst_dir = output_root / split / label
            stem = src.stem
            dst = dst_dir / f"{split}_{label}_{stem}.jpg"
            if not dst.exists():
                shutil.copy2(src, dst)
                copied += 1
            if max_per_split is not None and copied >= max_per_split:
                break
        return copied

    counts = {
        "train_mass": process_csv("mass_case_description_train_set.csv", "train"),
        "train_calc": process_csv("calc_case_description_train_set.csv", "train"),
        "test_mass": process_csv("mass_case_description_test_set.csv", "test"),
        "test_calc": process_csv("calc_case_description_test_set.csv", "test"),
    }
    summary = {
        "train_benign": len(list(train_benign.glob("*"))),
        "train_malignant": len(list(train_malignant.glob("*"))),
        "test_benign": len(list(test_benign.glob("*"))),
        "test_malignant": len(list(test_malignant.glob("*"))),
        "copy_counts": counts,
    }
    print("Prepared dataset summary:", summary)
