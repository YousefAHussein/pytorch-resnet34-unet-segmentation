"""Checkpoint loading and single-pass segmentation inference."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from utils.preprocessing import preprocess_image

from .architecture import INPUT_SIZE, NUM_CLASSES, ResNet50ASPPUNet

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CHECKPOINT_PATHS: tuple[Path, ...] = (
    REPO_ROOT / "checkpoints" / "best_resnet50_aspp_unet.pth",
    REPO_ROOT / "kaggle_out" / "resnet50_aspp" / "best_resnet50_aspp_unet.pth",
    REPO_ROOT / "kaggle_out" / "best_resnet50_aspp_unet.pth",
    REPO_ROOT / "best_resnet50_aspp_unet.pth",
)


class CheckpointLoadError(RuntimeError):
    """Raised when the trained checkpoint cannot be loaded."""


@dataclass(frozen=True)
class ModelBundle:
    model: ResNet50ASPPUNet
    device: torch.device
    checkpoint_path: Path


@dataclass(frozen=True)
class InferenceResult:
    mask_512: np.ndarray        # (512, 512) int64 class IDs
    probs_512: np.ndarray       # (4, 512, 512) float32 softmax probabilities
    input_tensor: torch.Tensor  # (1, 3, 512, 512) normalized CPU tensor
    inference_ms: float
    device_used: str
    original_size: tuple[int, int]  # (width, height)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_checkpoint(explicit_path: Optional[str | Path] = None) -> Optional[Path]:
    if explicit_path is not None:
        candidate = Path(explicit_path)
        return candidate if candidate.is_file() else None
    for path in DEFAULT_CHECKPOINT_PATHS:
        if path.is_file():
            return path
    return None


def _extract_state_dict(checkpoint_obj: object) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint_obj, dict):
        raise CheckpointLoadError("Checkpoint file does not contain a state dictionary.")
    for key in ("model_state_dict", "state_dict"):
        if key in checkpoint_obj and isinstance(checkpoint_obj[key], dict):
            return checkpoint_obj[key]
    return checkpoint_obj


def load_model(checkpoint_path: Path, device: Optional[torch.device] = None) -> ModelBundle:
    if not checkpoint_path.is_file():
        raise CheckpointLoadError(f"Checkpoint file not found: {checkpoint_path}")

    target_device = device if device is not None else get_device()
    model = ResNet50ASPPUNet(num_classes=NUM_CLASSES, pretrained=False)

    try:
        raw_ckpt = torch.load(checkpoint_path, map_location=target_device, weights_only=True)
    except TypeError:
        raw_ckpt = torch.load(checkpoint_path, map_location=target_device)

    try:
        model.load_state_dict(_extract_state_dict(raw_ckpt), strict=True)
    except RuntimeError as exc:
        raise CheckpointLoadError(
            f"Checkpoint architecture mismatch for ResNet50ASPPUNet: {exc}"
        ) from exc

    model.to(target_device)
    model.eval()
    return ModelBundle(model=model, device=target_device, checkpoint_path=checkpoint_path)


def run_inference(bundle: ModelBundle, image: Image.Image) -> InferenceResult:
    rgb_image = image.convert("RGB")
    original_size = rgb_image.size
    input_tensor_cpu = preprocess_image(rgb_image, size=INPUT_SIZE)
    device = bundle.device
    device_used = str(device)

    start = time.perf_counter()
    try:
        with torch.inference_mode():
            logits = bundle.model(input_tensor_cpu.to(device))
            probs_512 = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.float32)
    except RuntimeError as exc:
        if device.type == "cuda" and "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
            cpu = torch.device("cpu")
            bundle.model.to(cpu)
            with torch.inference_mode():
                logits = bundle.model(input_tensor_cpu.to(cpu))
                probs_512 = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.float32)
            bundle.model.to(device)
            device_used = "cpu (CUDA OOM fallback)"
        else:
            raise

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    mask_512 = np.argmax(probs_512, axis=0).astype(np.int64)
    return InferenceResult(
        mask_512=mask_512,
        probs_512=probs_512,
        input_tensor=input_tensor_cpu,
        inference_ms=elapsed_ms,
        device_used=device_used,
        original_size=original_size,
    )
