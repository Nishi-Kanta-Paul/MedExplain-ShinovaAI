"""
inference.py — Run prediction + Grad-CAM explanation on a single image.
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from config import CLASS_NAMES, DEVICE, EXPLANATIONS_DIR, SHINOVA_CKPT
from dataset import get_val_transforms
from explainability import (
    LimeExplainer,
    build_text_report,
    extract_region_attributes,
    generate_grad_cam,
    overlay_cam_on_image,
)
from model import build_model


def load_model(checkpoint_path: Path | None = None) -> tuple[torch.nn.Module, dict]:
    """Load ShinovaAI from a checkpoint.

    Returns:
        (model, idx_to_class)
    """
    if checkpoint_path is None:
        checkpoint_path = SHINOVA_CKPT / "best_shinova.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    class_to_idx = ckpt.get("class_to_idx", {"benign": 0, "malignant": 1})
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    model = build_model().to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, idx_to_class


def run_inference(
    image_path: str | Path,
    checkpoint_path: Path | None = None,
    save_outputs: bool = True,
    show_plot: bool = True,
    lime_num_samples: int = 500,
) -> dict:
    """Predict + explain a single mammogram image.

    Args:
        image_path: Path to the input image (.jpg/.png/.dcm).
        checkpoint_path: Optional path to a checkpoint. Defaults to best ShinovaAI.
        save_outputs: If True, saves overlay, LIME image, and text report under outputs/explanations/.
        show_plot: If True, displays a 3-panel matplotlib figure.
        lime_num_samples: Number of LIME perturbation samples.

    Returns:
        dict with keys: prediction, confidence, report, gradcam_result, lime_result, attrs
    """
    model, idx_to_class = load_model(checkpoint_path)

    transform = get_val_transforms()
    image = Image.open(str(image_path)).convert("RGB")
    image_rgb = np.array(image.resize((224, 224)))
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # Grad-CAM
    gc = generate_grad_cam(model, input_tensor, model.features[-1])
    pred_name = idx_to_class[gc.pred_class]
    overlay = overlay_cam_on_image(image_rgb, gc.cam, alpha=0.35)

    # LIME
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    lime_engine = LimeExplainer(model, DEVICE, class_names=class_names)
    lime_out = lime_engine.explain(
        image_rgb, top_labels=2, num_samples=lime_num_samples, num_features=8
    )

    # Text report
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    attrs = extract_region_attributes(gc.cam, gray)
    report = build_text_report(pred_name, gc.confidence, attrs)
    print(report)

    # Save outputs
    case_name = Path(image_path).stem
    if save_outputs:
        EXPLANATIONS_DIR.mkdir(parents=True, exist_ok=True)
        plt.imsave(EXPLANATIONS_DIR / f"{case_name}_gradcam.png", overlay)
        plt.imsave(EXPLANATIONS_DIR / f"{case_name}_lime.png", lime_out["visualization"])
        (EXPLANATIONS_DIR / f"{case_name}_report.txt").write_text(report, encoding="utf-8")
        print(f"Saved explanations under: {EXPLANATIONS_DIR}")

    # Plot
    if show_plot:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        axes[0].imshow(image_rgb); axes[0].set_title("Input"); axes[0].axis("off")
        axes[1].imshow(overlay); axes[1].set_title("Grad-CAM"); axes[1].axis("off")
        axes[2].imshow(lime_out["visualization"]); axes[2].set_title("LIME"); axes[2].axis("off")
        plt.tight_layout()
        plt.show()

    return {
        "prediction": pred_name,
        "confidence": gc.confidence,
        "report": report,
        "gradcam_result": gc,
        "lime_result": lime_out,
        "attrs": attrs,
    }
