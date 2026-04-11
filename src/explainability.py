"""
explainability.py — Grad-CAM, LIME, and textual report generation for ShinovaAI.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lime import lime_image
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label, regionprops
from skimage.segmentation import mark_boundaries

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
except Exception:
    GradCAM = None
    ClassifierOutputTarget = None


# ─────────────────────────────────────────────
# Grad-CAM
# ─────────────────────────────────────────────

@dataclass
class GradCamResult:
    cam: np.ndarray
    pred_class: int
    confidence: float


class ManualGradCam:
    """Manual Grad-CAM fallback when pytorch-grad-cam is unavailable."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.hooks = [
            target_layer.register_forward_hook(self._forward_hook),
            target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(self, _module, _inputs, output):
        self.activations = output

    def _backward_hook(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0]

    def close(self):
        for hook in self.hooks:
            hook.remove()

    def __call__(self, input_tensor: torch.Tensor, target_class: int) -> np.ndarray:
        logits = self.model(input_tensor)
        score = logits[:, target_class].sum()
        self.model.zero_grad(set_to_none=True)
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM hooks did not capture tensors.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def generate_grad_cam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module,
    target_class: int | None = None,
) -> GradCamResult:
    """Compute a Grad-CAM heatmap for *input_tensor*.

    Uses pytorch-grad-cam if available, falls back to ManualGradCam.
    """
    model.eval()
    with torch.enable_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        pred_class = int(torch.argmax(probs, dim=1).item())
        confidence = float(probs[0, pred_class].item())

    target = pred_class if target_class is None else target_class

    if GradCAM is not None:
        cam_engine = GradCAM(model=model, target_layers=[target_layer])
        targets = [ClassifierOutputTarget(target)] if ClassifierOutputTarget is not None else None
        cam = cam_engine(input_tensor=input_tensor, targets=targets)[0]
    else:
        cam_engine = ManualGradCam(model=model, target_layer=target_layer)
        try:
            cam = cam_engine(input_tensor, target)
        finally:
            cam_engine.close()

    return GradCamResult(cam=cam, pred_class=pred_class, confidence=confidence)


def overlay_cam_on_image(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Blend a Grad-CAM heatmap onto an RGB image."""
    heatmap = cv2.applyColorMap(np.uint8(cam * 255.0), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    if image_rgb.dtype != np.uint8:
        image_rgb = np.uint8(np.clip(image_rgb, 0, 255))
    return np.uint8((1 - alpha) * image_rgb + alpha * heatmap)


# ─────────────────────────────────────────────
# LIME
# ─────────────────────────────────────────────

class LimeExplainer:
    def __init__(self, model: nn.Module, device: torch.device, class_names: list[str] | None = None):
        self.model = model
        self.device = device
        self.class_names = class_names or ["benign", "malignant"]
        self.explainer = lime_image.LimeImageExplainer()

    def _predict_fn(self, images: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float().to(self.device) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        tensor = (tensor - mean) / std
        self.model.eval()
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1)
        return probs.cpu().numpy()

    def explain(
        self,
        image_rgb: np.ndarray,
        top_labels: int = 2,
        num_samples: int = 500,
        num_features: int = 10,
        positive_only: bool = False,
    ) -> dict:
        explanation = self.explainer.explain_instance(
            image_rgb, self._predict_fn, top_labels=top_labels, num_samples=num_samples
        )
        target = int(explanation.top_labels[0])
        image, mask = explanation.get_image_and_mask(
            target, positive_only=positive_only, hide_rest=False, num_features=num_features
        )
        vis = (mark_boundaries(image / 255.0, mask) * 255.0).astype(np.uint8)
        return {
            "label": target,
            "label_name": self.class_names[target],
            "mask": mask,
            "visualization": vis,
        }


# ─────────────────────────────────────────────
# Text Report
# ─────────────────────────────────────────────

def extract_region_attributes(cam: np.ndarray, grayscale_image: np.ndarray) -> dict:
    """Extract morphological and texture attributes from the highest-activated CAM region."""
    h, w = cam.shape
    threshold = np.percentile(cam, 85)
    binary = cam >= threshold

    labeled = label(binary)
    props = regionprops(labeled)

    if not props:
        cy, cx = h / 2.0, w / 2.0
        area_ratio = 0.0
        eccentricity = 0.0
        region_mask = np.zeros_like(binary, dtype=bool)
    else:
        largest = max(props, key=lambda p: p.area)
        cy, cx = largest.centroid
        area_ratio = float(largest.area) / float(h * w)
        eccentricity = float(largest.eccentricity)
        region_mask = labeled == largest.label

    quadrant = ("upper" if cy < h / 2.0 else "lower") + "-" + ("left" if cx < w / 2.0 else "right")

    region = grayscale_image.copy()
    region[~region_mask] = 0
    levels = 32
    quantized = np.clip((region / 256.0 * levels).astype(np.uint8), 0, levels - 1)
    glcm = graycomatrix(quantized, distances=[1], angles=[0], levels=levels, symmetric=True, normed=True)
    contrast = float(graycoprops(glcm, "contrast")[0, 0])
    homogeneity = float(graycoprops(glcm, "homogeneity")[0, 0])

    shape = "round" if eccentricity < 0.45 else "lobular" if eccentricity < 0.7 else "irregular"
    margin = "circumscribed" if contrast < 2.0 else "microlobulated" if contrast < 4.0 else "spiculated"
    density = "fatty" if homogeneity > 0.75 else "fibroglandular" if homogeneity > 0.55 else "dense"

    return {
        "quadrant": quadrant,
        "area_ratio": area_ratio,
        "shape": shape,
        "margin": margin,
        "density": density,
    }


def build_text_report(prediction: str, confidence: float, attrs: dict) -> str:
    return (
        f"Prediction: {prediction} ({confidence:.1%} confidence). "
        f"Activated region: {attrs['quadrant']} quadrant, area ratio {attrs['area_ratio']:.3f}. "
        f"Visual features: {attrs['shape']} mass, {attrs['margin']} margins, {attrs['density']} density."
    )


# ─────────────────────────────────────────────
# XAI Metrics
# ─────────────────────────────────────────────

def pointing_game_accuracy(cams: list, roi_masks: list) -> float:
    """Fraction of CAMs whose peak pixel falls within the ROI mask."""
    if len(cams) != len(roi_masks):
        raise ValueError("cams and roi_masks must have the same length")
    hits = sum(
        1 for cam, roi in zip(cams, roi_masks)
        if roi[np.unravel_index(np.argmax(cam), cam.shape)] > 0
    )
    return hits / max(len(cams), 1)


def faithfulness_score(
    model: nn.Module,
    images: torch.Tensor,
    cams: list,
    labels: torch.Tensor,
    top_k_ratio: float = 0.1,
) -> float:
    """Mean probability drop after masking the top-k% most activated pixels."""
    model.eval()
    with torch.no_grad():
        base_probs = torch.softmax(model(images), dim=1)

    drops = []
    for i, cam in enumerate(cams):
        c, h, w = images[i].shape
        flat = cam.flatten()
        k = max(1, int(len(flat) * top_k_ratio))
        top_idx = np.argpartition(flat, -k)[-k:]
        mask = np.ones((h * w,), dtype=np.float32)
        mask[top_idx] = 0.0
        mask = torch.from_numpy(mask.reshape(h, w)).to(images.device)
        mask = mask.unsqueeze(0).repeat(c, 1, 1)
        perturbed = images[i] * mask
        with torch.no_grad():
            perturbed_prob = torch.softmax(model(perturbed.unsqueeze(0)), dim=1)[0, labels[i]]
        drops.append(float(base_probs[i, labels[i]] - perturbed_prob))

    return float(np.mean(drops)) if drops else 0.0


def explanation_stability(
    cam_fn,
    image: torch.Tensor,
    n_perturbations: int = 10,
    noise_std: float = 0.01,
) -> float:
    """Mean Pearson correlation of CAMs under small input perturbations."""
    cams = [cam_fn((image + noise_std * torch.randn_like(image)).unsqueeze(0)) for _ in range(n_perturbations)]
    ref = cams[0].flatten()
    corrs = []
    for cam in cams[1:]:
        corr = np.corrcoef(ref, cam.flatten())[0, 1]
        corrs.append(0.0 if np.isnan(corr) else float(corr))
    return float(np.mean(corrs)) if corrs else 0.0
