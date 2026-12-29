"""FastAPI backend for Segmentation Studio (ResNet-50 + ASPP U-Net).

Serves the single-page HTML/CSS/JS workbench at ``/`` and exposes:
  - GET  /api/health
  - POST /api/segment
  - POST /api/gradcam
"""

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
from model.gradcam import GradCAMError, generate_gradcam
from model.inference import (
    ModelBundle,
    find_checkpoint,
    get_device,
    load_model,
    run_inference,
)
from utils.preprocessing import preprocess_image

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML = STATIC_DIR / "index.html"

CLASS_ACCENT: dict[int, str] = {
    1: "#F43F5E",  # Person
    2: "#38BDF8",  # Car
    3: "#10B981",  # Motorbike
}

TARGET_CLASS_MAP: dict[str, int] = {
    "person": 1,
    "car": 2,
    "motorbike": 3,
}

_bundle: Optional[ModelBundle] = None
_load_error: Optional[str] = None


def _pil_to_b64_png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _read_upload_rgb(raw_bytes: bytes) -> Image.Image:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        return img
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


def _require_bundle() -> ModelBundle:
    if _bundle is None:
        detail = _load_error or "Model checkpoint not loaded."
        raise HTTPException(status_code=503, detail=detail)
    return _bundle


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global _bundle, _load_error
    ckpt = find_checkpoint()
    if ckpt is None:
        _load_error = (
            "Checkpoint 'best_resnet50_aspp_unet.pth' not found. "
            "Place it inside checkpoints/ and restart the server."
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
    device_str = str(_bundle.device) if _bundle is not None else str(get_device())
    return JSONResponse(
        {
            "status": "ready" if _bundle is not None else "missing_checkpoint",
            "model": "ResNet-50 + ASPP U-Net",
            "resolution": f"{INPUT_SIZE}×{INPUT_SIZE}",
            "input_size": INPUT_SIZE,
            "device": device_str.upper(),
            "checkpoint": _bundle.checkpoint_path.name if _bundle is not None else None,
            "error": _load_error,
        }
    )


@app.post("/api/segment")
async def segment(file: UploadFile = File(...)) -> JSONResponse:
    bundle = _require_bundle()
    raw = await file.read()
    image = _read_upload_rgb(raw)

    result = run_inference(bundle, image, use_tta=False)
    orig_w, orig_h = result.original_size

    # 512x512 compact class-ID mask (0..3) and max-probability confidence map (0..255).
    # Sending both lets the client apply opacity, class toggles, confidence threshold,
    # dim-background, and live coverage counts at 60 FPS with zero round-trips.
    mask_512_u8 = result.mask_512.astype(np.uint8)
    max_prob_512 = np.max(result.probs_512, axis=0)
    conf_512_u8 = np.clip(np.round(max_prob_512 * 255.0), 0, 255).astype(np.uint8)

    mask_b64 = _pil_to_b64_png(Image.fromarray(mask_512_u8, mode="L"))
    conf_b64 = _pil_to_b64_png(Image.fromarray(conf_512_u8, mode="L"))

    total_orig_pixels = int(result.mask_original.size)
    classes_info = []
    for cls_id in FOREGROUND_CLASS_IDS:
        px_count = int(np.sum(result.mask_original == cls_id))
        pct = (px_count / total_orig_pixels * 100.0) if total_orig_pixels > 0 else 0.0
        classes_info.append(
            {
                "id": cls_id,
                "name": CLASS_NAMES[cls_id],
                "color": CLASS_ACCENT[cls_id],
                "pixels": px_count,
                "percentage": round(pct, 2),
            }
        )

    return JSONResponse(
        {
            "inference_ms": round(result.inference_ms, 1),
            "width": orig_w,
            "height": orig_h,
            "model_size": INPUT_SIZE,
            "device": str(result.device_used).upper(),
            "classes": classes_info,
            "mask_b64": mask_b64,
            "conf_b64": conf_b64,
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
    raw = await file.read()
    image = _read_upload_rgb(raw)

    # Run inference to get the predicted 512x512 mask and normalized input tensor.
    seg_result = run_inference(bundle, image, use_tta=False)
    input_tensor_cpu = seg_result.input_tensor
    pred_mask_512 = seg_result.mask_512

    if not np.any(pred_mask_512 == class_id):
        return JSONResponse(
            {
                "has_pixels": False,
                "target_class": key,
                "class_id": class_id,
                "class_name": class_name,
                "target_layer": "model.dec1.double_conv[-2]",
                "heatmap_b64": None,
                "message": f"No pixels predicted for {class_name} in this image.",
            }
        )

    try:
        cam_res = generate_gradcam(
            model=bundle.model,
            device=bundle.device,
            input_tensor_cpu=input_tensor_cpu,
            pred_mask_512=pred_mask_512,
            original_image=image,
            class_id=class_id,
            alpha=0.5,
        )
    except GradCAMError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    heatmap_u8 = np.clip(np.round(cam_res.heatmap_512 * 255.0), 0, 255).astype(np.uint8)
    heatmap_b64 = _pil_to_b64_png(Image.fromarray(heatmap_u8, mode="L"))

    return JSONResponse(
        {
            "has_pixels": True,
            "target_class": key,
            "class_id": class_id,
            "class_name": class_name,
            "target_layer": cam_res.target_layer_name,
            "heatmap_b64": heatmap_b64,
            "message": None,
        }
    )
