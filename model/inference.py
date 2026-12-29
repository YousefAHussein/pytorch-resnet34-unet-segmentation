"""Checkpoint discovery, model loading, and inference helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from utils.preprocessing import preprocess_image, resize_mask_nearest

from .architecture import INPUT_SIZE, NUM_CLASSES, ResNet50ASPPUNet

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CHECKPOINT_PATHS: tuple[Path, ...] = (
    REPO_ROOT / "checkpoints" / "best_resnet50_aspp_unet.pth",
    REPO_ROOT / "kaggle_out" / "resnet50_aspp" / "best_resnet50_aspp_unet.pth",
    REPO_ROOT / "kaggle_out" / "best_resnet50_aspp_unet.pth",
    REPO_ROOT / "best_resnet50_aspp_unet.pth",
)


class CheckpointLoadError(RuntimeError):
    """Raised when the trained checkpoint cannot be loaded cleanly."""


@dataclass(frozen=True)
class ModelBundle:
    """Loaded model and runtime metadata."""

    model: ResNet50ASPPUNet
    device: torch.device
    checkpoint_path: Path
    parameter_count: int


@dataclass(frozen=True)
class InferenceResult:
    """Outputs from a segmentation forward pass (single-pass or H-Flip TTA)."""

    mask_original: np.ndarray   # (H_orig, W_orig) int64 class IDs (argmax)
    mask_512: np.ndarray        # (512, 512) int64 class IDs (argmax)
    probs_512: np.ndarray       # (4, 512, 512) float32 softmax probabilities
    input_tensor: torch.Tensor  # (1, 3, 512, 512) CPU tensor (normalized)
    inference_ms: float
    device_used: str
    use_tta: bool
    original_size: tuple[int, int]  # (width, height)


def apply_confidence_threshold(
    probs_512: np.ndarray,
    threshold: float = 0.0,
) -> np.ndarray:
    """Convert (C, H, W) probabilities to a class mask with optional FG threshold.

    When ``threshold <= 0.0``, returns standard ``argmax``.
    Otherwise, foreground pixels whose winning class probability falls below
    ``threshold`` fall back to Background (class 0).
    """
    pred = np.argmax(probs_512, axis=0).astype(np.int64)
    if threshold > 0.0:
        max_prob = np.max(probs_512, axis=0)
        low_conf_fg = (pred > 0) & (max_prob < threshold)
        pred[low_conf_fg] = 0
    return pred


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_checkpoint(explicit_path: Optional[str | Path] = None) -> Optional[Path]:
    """Locate the trained checkpoint file without modifying it."""
    if explicit_path is not None:
        candidate = Path(explicit_path)
        return candidate if candidate.is_file() else None

    for path in DEFAULT_CHECKPOINT_PATHS:
        if path.is_file():
            return path
    return None


def _extract_state_dict(checkpoint_obj: object) -> dict[str, torch.Tensor]:
    """Extract a state_dict from either raw weights or a wrapped checkpoint dict."""
    if not isinstance(checkpoint_obj, dict):
        raise CheckpointLoadError(
            "Checkpoint file does not contain a PyTorch state dictionary."
        )

    for key in ("model_state_dict", "state_dict"):
        if key in checkpoint_obj and isinstance(checkpoint_obj[key], dict):
            return checkpoint_obj[key]

    return checkpoint_obj  # Raw model.state_dict() saved by UNET.ipynb


def load_model(
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
) -> ModelBundle:
    """Instantiate ResNet50ASPPUNet and load trained weights strictly."""
    if not checkpoint_path.is_file():
        raise CheckpointLoadError(f"Checkpoint file not found: {checkpoint_path}")

    target_device = device if device is not None else get_device()
    model = ResNet50ASPPUNet(num_classes=NUM_CLASSES, pretrained=False)

    try:
        try:
            raw_ckpt = torch.load(
                checkpoint_path,
                map_location=target_device,
                weights_only=True,
            )
        except TypeError:
            raw_ckpt = torch.load(checkpoint_path, map_location=target_device)

        state_dict = _extract_state_dict(raw_ckpt)
        model.load_state_dict(state_dict, strict=True)
    except CheckpointLoadError:
        raise
    except RuntimeError as exc:
        raise CheckpointLoadError(
            "Checkpoint architecture is incompatible with ResNet50ASPPUNet "
            f"(4 classes). Details: {exc}"
        ) from exc
    except Exception as exc:
        raise CheckpointLoadError(
            f"Failed to load checkpoint '{checkpoint_path.name}': {exc}"
        ) from exc

    model.to(target_device)
    model.eval()
    param_count = sum(p.numel() for p in model.parameters())

    return ModelBundle(
        model=model,
        device=target_device,
        checkpoint_path=checkpoint_path,
        parameter_count=param_count,
    )


def _forward_probs(
    model: ResNet50ASPPUNet,
    input_batch: torch.Tensor,
    use_tta: bool,
) -> torch.Tensor:
    logits = model(input_batch)
    probs = torch.softmax(logits, dim=1)
    if use_tta:
        flipped_input = torch.flip(input_batch, dims=[3])
        flipped_logits = model(flipped_input)
        flipped_probs = torch.flip(torch.softmax(flipped_logits, dim=1), dims=[3])
        probs = 0.5 * (probs + flipped_probs)
    return probs


def run_inference(
    bundle: ModelBundle,
    image: Image.Image,
    use_tta: bool = False,
) -> InferenceResult:
    """Run 512x512 segmentation inference (optionally with H-Flip TTA)."""
    rgb_image = image.convert("RGB")
    original_size = rgb_image.size  # (width, height)

    input_tensor_cpu = preprocess_image(rgb_image, size=INPUT_SIZE)
    device = bundle.device
    device_used = str(device)

    start = time.perf_counter()
    try:
        input_batch = input_tensor_cpu.to(device)
        with torch.inference_mode():
            probs_tensor = _forward_probs(bundle.model, input_batch, use_tta=use_tta)
            probs_512 = probs_tensor.squeeze(0).cpu().numpy().astype(np.float32)
    except RuntimeError as exc:
        if device.type == "cuda" and "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
            cpu_device = torch.device("cpu")
            bundle.model.to(cpu_device)
            with torch.inference_mode():
                probs_tensor = _forward_probs(
                    bundle.model,
                    input_tensor_cpu.to(cpu_device),
                    use_tta=use_tta,
                )
                probs_512 = probs_tensor.squeeze(0).cpu().numpy().astype(np.float32)
            bundle.model.to(device)
            device_used = "cpu (CUDA OOM fallback)"
        else:
            raise

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    mask_512 = np.argmax(probs_512, axis=0).astype(np.int64)
    mask_original = resize_mask_nearest(mask_512, original_size)

    return InferenceResult(
        mask_original=mask_original,
        mask_512=mask_512,
        probs_512=probs_512,
        input_tensor=input_tensor_cpu,
        inference_ms=elapsed_ms,
        device_used=device_used,
        use_tta=use_tta,
        original_size=original_size,
    )
