"""Visualization, class filtering, coverage analysis, and export helpers."""

from __future__ import annotations

import io
from typing import Iterable

import numpy as np
from PIL import Image

from model.architecture import (
    CLASS_COLORS,
    CLASS_HEX,
    CLASS_NAMES,
    FOREGROUND_CLASS_IDS,
)


def filter_mask_classes(mask: np.ndarray, visible_classes: Iterable[int]) -> np.ndarray:
    """Return a copy of ``mask`` keeping only ``visible_classes``; others become 0."""
    visible_set = set(int(c) for c in visible_classes)
    filtered = np.zeros_like(mask, dtype=np.int64)
    for cls_id in visible_set:
        filtered[mask == cls_id] = cls_id
    return filtered


def mask_to_color(
    mask: np.ndarray,
    visible_classes: Iterable[int] | None = None,
    highlight_contours: bool = False,
) -> Image.Image:
    """Convert an integer class mask ``(H, W)`` into an RGB PIL Image."""
    if visible_classes is not None:
        active_mask = filter_mask_classes(mask, visible_classes)
    else:
        active_mask = mask

    rgb = np.zeros((*active_mask.shape, 3), dtype=np.uint8)
    # Fill background first
    rgb[:, :] = CLASS_COLORS[0]
    for cls_id in FOREGROUND_CLASS_IDS:
        cls_region = active_mask == cls_id
        if np.any(cls_region):
            rgb[cls_region] = CLASS_COLORS[cls_id]

    if highlight_contours:
        _draw_fast_contours(rgb, active_mask)

    return Image.fromarray(rgb, mode="RGB")


def _draw_fast_contours(rgb: np.ndarray, mask: np.ndarray) -> None:
    """Highlight foreground object boundaries with resolution-scaled thickness."""
    h, w = mask.shape
    edges = np.zeros((h, w), dtype=bool)
    edges[:-1, :] |= mask[:-1, :] != mask[1:, :]
    edges[1:, :] |= mask[1:, :] != mask[:-1, :]
    edges[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    edges[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    fg_edges = edges & (mask > 0)
    if not np.any(fg_edges):
        return

    thickness = min(8, max(2, round(min(h, w) / 250)))
    radius = max(1, thickness // 2)
    dilated = fg_edges
    for _ in range(radius):
        next_mask = dilated.copy()
        next_mask[:-1, :] |= dilated[1:, :]
        next_mask[1:, :] |= dilated[:-1, :]
        next_mask[:, :-1] |= dilated[:, 1:]
        next_mask[:, 1:] |= dilated[:, :-1]
        dilated = next_mask
    rgb[dilated] = (248, 250, 252)


def create_overlay(
    image: Image.Image,
    mask: np.ndarray,
    alpha: float = 0.50,
    visible_classes: Iterable[int] | None = None,
    dim_background: bool = False,
    highlight_contours: bool = True,
) -> Image.Image:
    """Blend predicted segmentation colors over the original RGB image.

    Only foreground pixels are tinted so the original scene stays crisp,
    unless ``dim_background`` is enabled to spotlight detections.
    """
    rgb_img = np.array(image.convert("RGB"), dtype=np.float32)
    if visible_classes is not None:
        active_mask = filter_mask_classes(mask, visible_classes)
    else:
        active_mask = mask

    color_arr = np.array(
        mask_to_color(active_mask, highlight_contours=False),
        dtype=np.float32,
    )

    out = rgb_img.copy()
    if dim_background:
        bg_region = active_mask == 0
        out[bg_region] *= 0.42

    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
    fg_region = active_mask > 0
    if np.any(fg_region):
        out[fg_region] = (1.0 - alpha_clamped) * out[fg_region] + alpha_clamped * color_arr[fg_region]

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    if highlight_contours:
        _draw_fast_contours(out_u8, active_mask)

    return Image.fromarray(out_u8, mode="RGB")


def compute_class_coverage(mask: np.ndarray) -> dict[str, dict[str, float | int | str]]:
    """Compute actual pixel count and percentage coverage per foreground class."""
    total_pixels = int(mask.size)
    if total_pixels == 0:
        return {}

    coverage: dict[str, dict[str, float | int | str]] = {}
    for cls_id in FOREGROUND_CLASS_IDS:
        name = CLASS_NAMES[cls_id]
        px_count = int(np.sum(mask == cls_id))
        pct = (px_count / total_pixels) * 100.0
        coverage[name] = {
            "class_id": cls_id,
            "pixels": px_count,
            "percentage": pct,
            "hex": CLASS_HEX[cls_id],
        }
    return coverage


def pil_to_png_bytes(image: Image.Image) -> bytes:
    """Encode a PIL Image to PNG bytes suitable for Streamlit downloads."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
