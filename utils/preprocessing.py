"""Exact preprocessing and postprocessing matching UNET.ipynb."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from model.architecture import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE


def preprocess_image(image: Image.Image, size: int = INPUT_SIZE) -> torch.Tensor:
    """Convert PIL image to RGB, resize to 512x512 (bilinear), normalize for ImageNet.

    Returns a float32 tensor with shape ``(1, 3, size, size)`` on CPU.
    """
    rgb = image.convert("RGB")
    resized = rgb.resize((size, size), Image.BILINEAR)
    tensor = TF.to_tensor(resized)
    normalized = TF.normalize(tensor, mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD))
    return normalized.unsqueeze(0)


def resize_mask_nearest(mask: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Resize a 2D integer class mask back to ``(width, height)`` with nearest-neighbor."""
    mask_u8 = mask.astype(np.uint8)
    pil_mask = Image.fromarray(mask_u8, mode="L")
    resized = pil_mask.resize(target_size, Image.NEAREST)
    return np.array(resized, dtype=np.int64)
