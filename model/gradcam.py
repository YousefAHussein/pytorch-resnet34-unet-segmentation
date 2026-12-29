"""Gradient-based Grad-CAM for ResNet-50 + ASPP U-Net."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .architecture import CLASS_NAMES, ResNet50ASPPUNet

TARGET_LAYER_NAME = "model.dec1.double_conv[-2]"


class GradCAMError(RuntimeError):
    """Raised when Grad-CAM cannot be computed."""


def _set_relu_inplace(model: nn.Module, inplace: bool) -> list[tuple[nn.ReLU, bool]]:
    prev: list[tuple[nn.ReLU, bool]] = []
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            prev.append((module, module.inplace))
            module.inplace = inplace
    return prev


def compute_gradcam_512(
    model: ResNet50ASPPUNet,
    device: torch.device,
    input_tensor_cpu: torch.Tensor,
    pred_mask_512: np.ndarray,
    class_id: int,
) -> np.ndarray:
    """Return a normalized float32 ``(512, 512)`` Grad-CAM heatmap in ``[0, 1]``."""
    if class_id not in (1, 2, 3):
        raise GradCAMError(f"Unsupported class id: {class_id}")

    class_mask = (pred_mask_512 == class_id).astype(np.float32)
    if not np.any(class_mask > 0):
        raise GradCAMError(f"No predicted pixels for '{CLASS_NAMES[class_id]}'.")

    target_layer = model.dec1.double_conv[-2]
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_m: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out)

    def bwd_hook(
        _m: nn.Module,
        _gin: tuple[torch.Tensor | None, ...],
        gout: tuple[torch.Tensor | None, ...],
    ) -> None:
        if gout[0] is not None:
            gradients.append(gout[0])

    prev_relu_state = _set_relu_inplace(model, False)
    was_training = model.training
    model.eval()
    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        input_batch = input_tensor_cpu.clone().detach().to(device).requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(input_batch)
        mask_tensor = torch.from_numpy(class_mask).to(logits.device)
        score = (logits[0, class_id] * mask_tensor).sum()
        score.backward()

        if not activations or not gradients:
            raise GradCAMError("Failed to capture target layer activations or gradients.")

        acts = activations[0].detach()
        grads = gradients[0].detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_batch.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            return (cam_np - cam_min) / (cam_max - cam_min)
        return np.zeros_like(cam_np, dtype=np.float32)
    except GradCAMError:
        raise
    except RuntimeError as exc:
        if device.type == "cuda" and "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
        raise GradCAMError(f"Grad-CAM failed: {exc}") from exc
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)
        for module, inplace in prev_relu_state:
            module.inplace = inplace
        model.train(was_training)
