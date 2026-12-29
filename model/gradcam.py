"""Gradient-based Grad-CAM explainability for ResNet50ASPPUNet.

Targets ``model.dec1.double_conv[-2]`` (matching UNET.ipynb and README.md).
Uses real backward-pass gradients from the trained model — never synthetic maps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .architecture import CLASS_NAMES, ResNet50ASPPUNet


class GradCAMError(RuntimeError):
    """Raised when real Grad-CAM cannot be computed."""


@dataclass(frozen=True)
class GradCAMResult:
    """Outputs of a class-specific Grad-CAM run."""

    class_id: int
    class_name: str
    heatmap_512: np.ndarray        # float32 in [0, 1], shape (512, 512)
    heatmap_original: np.ndarray   # float32 in [0, 1], shape (H_orig, W_orig)
    overlay_image: Image.Image     # RGB PIL Image blended onto original image
    target_layer_name: str


def _apply_jet_colormap(heatmap: np.ndarray) -> np.ndarray:
    """Map a [0, 1] 2D float array to an RGB uint8 image using a jet-like ramp."""
    h = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def _blend_cam(image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap over an RGB uint8 image."""
    colored = _apply_jet_colormap(heatmap).astype(np.float32)
    base = image_rgb.astype(np.float32)
    blended = (1.0 - alpha) * base + alpha * colored
    return np.clip(blended, 0, 255).astype(np.uint8)


def blend_gradcam_overlay(
    original_image: Image.Image,
    heatmap_original: np.ndarray,
    alpha: float = 0.48,
) -> Image.Image:
    """Re-blend a cached [0, 1] Grad-CAM heatmap onto ``original_image`` without recomputing."""
    rgb_np = np.array(original_image.convert("RGB"))
    overlay_np = _blend_cam(rgb_np, heatmap_original, alpha=alpha)
    return Image.fromarray(overlay_np, mode="RGB")


def _set_relu_inplace(model: nn.Module, inplace: bool) -> list[tuple[nn.ReLU, bool]]:
    """Temporarily toggle ReLU ``inplace`` flags so backward hooks stay safe."""
    prev: list[tuple[nn.ReLU, bool]] = []
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            prev.append((module, module.inplace))
            module.inplace = inplace
    return prev


def _restore_relu_inplace(state: list[tuple[nn.ReLU, bool]]) -> None:
    for module, inplace in state:
        module.inplace = inplace


def _compute_cam_with_pytorch_grad_cam(
    model: ResNet50ASPPUNet,
    input_batch: torch.Tensor,
    target_layer: nn.Module,
    class_id: int,
    class_mask: np.ndarray,
) -> np.ndarray:
    """Use ``pytorch_grad_cam`` exactly as in UNET.ipynb when available."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import SemanticSegmentationTarget

    targets = [
        SemanticSegmentationTarget(
            category=class_id,
            mask=class_mask.astype(np.float32),
        )
    ]
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(input_tensor=input_batch, targets=targets)[0, :]
    return np.clip(grayscale_cam.astype(np.float32), 0.0, 1.0)


def _compute_cam_native_hooks(
    model: ResNet50ASPPUNet,
    input_batch: torch.Tensor,
    target_layer: nn.Module,
    class_id: int,
    class_mask: np.ndarray,
) -> np.ndarray:
    """Fallback native PyTorch hook implementation of semantic segmentation Grad-CAM.

    Computes the exact same objective as ``SemanticSegmentationTarget``:
    ``score = (logits[0, class_id] * mask).sum()``, then weights the target
    layer activations by the global-average-pooled gradients and applies ReLU.
    """
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out)

    def backward_hook(
        _module: nn.Module,
        _grad_in: tuple[torch.Tensor | None, ...],
        grad_out: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_out[0] is not None:
            gradients.append(grad_out[0])

    h_fwd = target_layer.register_forward_hook(forward_hook)
    h_bwd = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_batch)
        mask_tensor = torch.from_numpy(class_mask.astype(np.float32)).to(logits.device)
        score = (logits[0, class_id] * mask_tensor).sum()
        score.backward()

        if not activations or not gradients:
            raise GradCAMError("Failed to capture activations or gradients from target layer.")

        acts = activations[0].detach()   # (1, C, H, W)
        grads = gradients[0].detach()    # (1, C, H, W)
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=input_batch.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)
        return cam_np
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)


def generate_gradcam(
    model: ResNet50ASPPUNet,
    device: torch.device,
    input_tensor_cpu: torch.Tensor,
    pred_mask_512: np.ndarray,
    original_image: Image.Image,
    class_id: int,
    alpha: float = 0.48,
) -> GradCAMResult:
    """Generate a real gradient-weighted class activation map for ``class_id``."""
    if class_id not in (1, 2, 3):
        raise GradCAMError(f"Unsupported Grad-CAM class id: {class_id}")

    class_mask = (pred_mask_512 == class_id).astype(np.float32)
    class_name = CLASS_NAMES[class_id]

    if not np.any(class_mask > 0):
        raise GradCAMError(
            f"The model did not predict any pixels for '{class_name}' in this image. "
            "Grad-CAM requires a detected region for the selected class."
        )

    target_layer_name = "model.dec1.double_conv[-2]"
    target_layer = model.dec1.double_conv[-2]

    prev_relu_state = _set_relu_inplace(model, False)
    was_training = model.training
    model.eval()

    try:
        input_batch = input_tensor_cpu.clone().detach().to(device)
        input_batch.requires_grad_(True)

        try:
            heatmap_512 = _compute_cam_with_pytorch_grad_cam(
                model=model,
                input_batch=input_batch,
                target_layer=target_layer,
                class_id=class_id,
                class_mask=class_mask,
            )
        except ImportError:
            heatmap_512 = _compute_cam_native_hooks(
                model=model,
                input_batch=input_batch,
                target_layer=target_layer,
                class_id=class_id,
                class_mask=class_mask,
            )
    except GradCAMError:
        raise
    except RuntimeError as exc:
        if device.type == "cuda" and "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
            raise GradCAMError(
                "CUDA ran out of memory while computing Grad-CAM. "
                "Try again or switch to a smaller GPU workload."
            ) from exc
        raise GradCAMError(f"Grad-CAM computation failed: {exc}") from exc
    finally:
        _restore_relu_inplace(prev_relu_state)
        if was_training:
            model.train()
        else:
            model.eval()

    rgb_image = original_image.convert("RGB")
    orig_w, orig_h = rgb_image.size
    heatmap_pil = Image.fromarray((heatmap_512 * 255.0).astype(np.uint8), mode="L")
    heatmap_orig_u8 = np.array(heatmap_pil.resize((orig_w, orig_h), Image.BILINEAR))
    heatmap_original = heatmap_orig_u8.astype(np.float32) / 255.0

    overlay_np = _blend_cam(np.array(rgb_image), heatmap_original, alpha=alpha)
    overlay_image = Image.fromarray(overlay_np, mode="RGB")

    return GradCAMResult(
        class_id=class_id,
        class_name=class_name,
        heatmap_512=heatmap_512,
        heatmap_original=heatmap_original,
        overlay_image=overlay_image,
        target_layer_name=target_layer_name,
    )
