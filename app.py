"""FastAPI backend for Segmentation Studio (ResNet-50 + ASPP U-Net)."""

from __future__ import annotations

import base64
import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from model.architecture import CLASS_NAMES, FOREGROUND_CLASS_IDS, INPUT_SIZE
from model.gradcam import TARGET_LAYER_NAME, GradCAMError, compute_gradcam_512
from model.inference import ModelBundle, find_checkpoint, get_device, load_model, run_inference
from utils.preprocessing import resize_mask_nearest

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML = STATIC_DIR / "index.html"

CLASS_ACCENT: dict[int, str] = {1: "#F43F5E", 2: "#38BDF8", 3: "#10B981"}
TARGET_CLASS_MAP: dict[str, int] = {"person": 1, "car": 2, "motorbike": 3}

_bundle: Optional[ModelBundle] = None
_load_error: Optional[str] = None


def _raw_u8_b64(array_u8: np.ndarray) -> str:
    arr = np.ascontiguousarray(array_u8, dtype=np.uint8)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _png_b64(array_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(array_u8, mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _read_upload_rgb(raw_bytes: bytes) -> Image.Image:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        return Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


def _require_bundle() -> ModelBundle:
    if _bundle is None:
        raise HTTPException(status_code=503, detail=_load_error or "Model checkpoint not loaded.")
    return _bundle


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global _bundle, _load_error
    ckpt = find_checkpoint()
    if ckpt is None:
        _load_error = (
            "Checkpoint 'best_resnet50_aspp_unet.pth' not found in checkpoints/."
        )
        _bundle = None
    else:
        try:
            _bundle = load_model(ckpt, device=get_device())
            _load_error = None
        except Exception as exc:
            _load_error = f"Failed to load checkpoint: {exc}"
            _bundle = None
    yield


app = FastAPI(title="Segmentation Studio", lifespan=lifespan)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    if not INDEX_HTML.is_file():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(str(INDEX_HTML))


@app.get("/api/health")
async def health() -> JSONResponse:
    device = str(_bundle.device) if _bundle is not None else str(get_device())
    return JSONResponse(
        {
            "status": "ready" if _bundle is not None else "missing_checkpoint",
            "model": "ResNet-50 + ASPP U-Net",
            "resolution": f"{INPUT_SIZE}×{INPUT_SIZE}",
            "input_size": INPUT_SIZE,
            "device": device.upper(),
            "checkpoint": _bundle.checkpoint_path.name if _bundle is not None else None,
            "error": _load_error,
        }
    )


@app.post("/api/segment")
async def segment(file: UploadFile = File(...)) -> JSONResponse:
    bundle = _require_bundle()
    image = _read_upload_rgb(await file.read())
    result = run_inference(bundle, image)
    orig_w, orig_h = result.original_size

    mask_orig = resize_mask_nearest(result.mask_512, (orig_w, orig_h))
    total_px = int(mask_orig.size)
    classes = [
        {
            "id": cid,
            "name": CLASS_NAMES[cid],
            "color": CLASS_ACCENT[cid],
            "pixels": (px := int(np.sum(mask_orig == cid))),
            "percentage": round((px / total_px * 100.0) if total_px > 0 else 0.0, 2),
        }
        for cid in FOREGROUND_CLASS_IDS
    ]

    mask_u8 = np.ascontiguousarray(result.mask_512, dtype=np.uint8)
    mask_h, mask_w = mask_u8.shape
    conf_u8 = np.ascontiguousarray(
        np.clip(np.round(np.max(result.probs_512, axis=0) * 255.0), 0, 255),
        dtype=np.uint8,
    )
    return JSONResponse(
        {
            "inference_ms": round(result.inference_ms, 1),
            "width": orig_w,
            "height": orig_h,
            "model_size": INPUT_SIZE,
            "mask_w": int(mask_w),
            "mask_h": int(mask_h),
            "device": str(result.device_used).upper(),
            "classes": classes,
            "class_ids_b64": _raw_u8_b64(mask_u8),
            "confidences_b64": _raw_u8_b64(conf_u8),
        }
    )


@app.post("/api/gradcam")
async def gradcam(
    file: UploadFile = File(...),
    target_class: str = Form("person"),
) -> JSONResponse:
    bundle = _require_bundle()
    key = target_class.strip().lower()
    if key not in TARGET_CLASS_MAP:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid target_class '{target_class}'. Choose person, car, or motorbike.",
        )

    class_id = TARGET_CLASS_MAP[key]
    class_name = CLASS_NAMES[class_id]
    image = _read_upload_rgb(await file.read())
    seg = run_inference(bundle, image)

    if not np.any(seg.mask_512 == class_id):
        return JSONResponse(
            {
                "has_pixels": False,
                "target_class": key,
                "class_id": class_id,
                "class_name": class_name,
                "target_layer": TARGET_LAYER_NAME,
                "heatmap_b64": None,
                "message": f"No pixels predicted for {class_name} in this image.",
            }
        )

    try:
        heatmap_512 = compute_gradcam_512(
            model=bundle.model,
            device=bundle.device,
            input_tensor_cpu=seg.input_tensor,
            pred_mask_512=seg.mask_512,
            class_id=class_id,
        )
    except GradCAMError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    heatmap_u8 = np.clip(np.round(heatmap_512 * 255.0), 0, 255).astype(np.uint8)
    return JSONResponse(
        {
            "has_pixels": True,
            "target_class": key,
            "class_id": class_id,
            "class_name": class_name,
            "target_layer": TARGET_LAYER_NAME,
            "heatmap_b64": _png_b64(heatmap_u8),
            "message": None,
        }
    )
