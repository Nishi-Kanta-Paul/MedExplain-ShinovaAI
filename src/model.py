"""
model.py — ShinovaAI model definition (fine-tuned MobileNetV2 for breast cancer classification).
"""

import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from config import DROPOUT, NUM_CLASSES, UNFREEZE_FEATURE_LAYERS


def build_model(
    num_classes: int = NUM_CLASSES,
    dropout: float = DROPOUT,
    unfreeze_feature_layers: int = UNFREEZE_FEATURE_LAYERS,
) -> nn.Module:
    """Build ShinovaAI: a fine-tuned MobileNetV2 for mammography classification.

    Args:
        num_classes: Number of output classes (default: 2 — benign/malignant).
        dropout: Dropout probability before the classifier head.
        unfreeze_feature_layers: Number of trailing feature blocks to unfreeze
            for fine-tuning. Set to 0 to freeze all backbone layers.

    Returns:
        A MobileNetV2 model with a custom classifier head.
    """
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)

    # Freeze all backbone parameters by default.
    for param in model.features.parameters():
        param.requires_grad = False

    # Selectively unfreeze the last N feature blocks.
    if unfreeze_feature_layers > 0:
        for block in list(model.features.children())[-unfreeze_feature_layers:]:
            for param in block.parameters():
                param.requires_grad = True

    # Replace the classifier head.
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model
