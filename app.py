"""Segmentation Studio — Interactive Semantic Segmentation Web Application.

Powered by the trained PyTorch ResNet-50 + ASPP U-Net model from:
https://github.com/YousefAHussein/pytorch-resnet34-unet-segmentation
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

import streamlit as st
from PIL import Image, UnidentifiedImageError

from model.architecture import (
    CLASS_HEX,
    CLASS_NAMES,
    CLASS_NAMES_WITH_BG,
    FOREGROUND_CLASS_IDS,
    INPUT_SIZE,
    VALIDATION_METRICS,
)
from model.gradcam import GradCAMError, generate_gradcam
from model.inference import (
    CheckpointLoadError,
    InferenceResult,
    ModelBundle,
    apply_confidence_threshold,
    find_checkpoint,
    get_device,
    load_model,
    run_inference,
)
from utils.preprocessing import resize_mask_nearest
from utils.visualization import (
    compute_class_coverage,
    create_overlay,
    mask_to_color,
    pil_to_png_bytes,
)

REPO_URL = "https://github.com/YousefAHussein/pytorch-resnet34-unet-segmentation"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"

st.set_page_config(
    page_title="Segmentation Studio | ResNet-50 + ASPP U-Net",
    page_icon=str(LOGO_PATH) if LOGO_PATH.is_file() else "🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _logo_data_uri() -> Optional[str]:
    if not LOGO_PATH.is_file():
        return None
    b64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
            --bg-root: #060B18;
            --bg-card: #0D1528;
            --bg-card-elevated: #111C34;
            --border-subtle: rgba(148, 163, 184, 0.14);
            --border-accent: rgba(56, 189, 248, 0.35);
            --text-primary: #F1F5F9;
            --text-secondary: #94A3B8;
            --text-muted: #64748B;
            --accent-cyan: #38BDF8;
            --accent-blue: #3B82F6;
            --accent-emerald: #34D399;
            --accent-rose: #F43F5E;
            --accent-amber: #F59E0B;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--text-primary);
        }

        .stApp {
            background:
                radial-gradient(circle at 12% 0%, rgba(56, 189, 248, 0.08), transparent 36%),
                radial-gradient(circle at 88% 4%, rgba(59, 130, 246, 0.09), transparent 38%),
                var(--bg-root);
        }

        #MainMenu, footer, header[data-testid="stHeader"] {
            visibility: hidden;
            height: 0;
        }

        .block-container {
            max-width: 1320px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }

        /* Header bar */
        .studio-header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 1rem 1.35rem;
            margin-bottom: 1.5rem;
            background: rgba(13, 21, 40, 0.82);
            border: 1px solid var(--border-subtle);
            border-radius: 16px;
            backdrop-filter: blur(12px);
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
        }

        .brand-group {
            display: flex;
            align-items: center;
            gap: 0.9rem;
        }

        .brand-logo {
            width: 44px;
            height: 44px;
            border-radius: 11px;
            border: 1px solid rgba(56, 189, 248, 0.35);
            box-shadow: 0 4px 16px rgba(56, 189, 248, 0.16);
        }

        .brand-title {
            font-size: 1.15rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: #F8FAFC;
            line-height: 1.15;
        }

        .brand-subtitle {
            font-size: 0.8rem;
            color: var(--text-secondary);
            margin-top: 0.15rem;
            letter-spacing: 0.01em;
        }

        .status-group {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.6rem;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.38rem 0.78rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid var(--border-subtle);
            color: var(--text-primary);
            font-family: 'JetBrains Mono', monospace;
        }

        .status-pill.ready {
            border-color: rgba(52, 211, 153, 0.4);
            color: #6EE7B7;
            background: rgba(16, 185, 129, 0.09);
        }

        .status-pill.warning {
            border-color: rgba(245, 158, 11, 0.45);
            color: #FCD34D;
            background: rgba(245, 158, 11, 0.09);
        }

        .status-pill.device {
            border-color: rgba(56, 189, 248, 0.38);
            color: #7DD3FC;
            background: rgba(56, 189, 248, 0.08);
        }

        .dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }
        .dot.green { background: #34D399; box-shadow: 0 0 8px #34D399; }
        .dot.amber { background: #F59E0B; box-shadow: 0 0 8px #F59E0B; }
        .dot.cyan  { background: #38BDF8; box-shadow: 0 0 8px #38BDF8; }

        /* Hero section */
        .hero-card {
            padding: 1.85rem 2rem;
            border-radius: 18px;
            background: linear-gradient(135deg, rgba(17, 28, 52, 0.92), rgba(10, 17, 34, 0.95));
            border: 1px solid var(--border-subtle);
            margin-bottom: 1.25rem;
            box-shadow: 0 16px 38px rgba(0, 0, 0, 0.25);
        }

        .hero-eyebrow {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--accent-cyan);
            margin-bottom: 0.55rem;
        }

        .hero-heading {
            font-size: 2rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: #F8FAFC;
            margin: 0 0 0.55rem 0;
            line-height: 1.18;
        }

        .hero-copy {
            font-size: 0.96rem;
            color: var(--text-secondary);
            max-width: 780px;
            line-height: 1.62;
            margin: 0;
        }

        /* Section headers */
        .section-heading {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin: 2rem 0 0.9rem 0;
            padding-bottom: 0.55rem;
            border-bottom: 1px solid var(--border-subtle);
        }

        .section-title {
            font-size: 1.18rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            color: #F8FAFC;
            margin: 0;
        }

        .section-tag {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--accent-cyan);
            font-family: 'JetBrains Mono', monospace;
        }

        /* Generic surface cards */
        .studio-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
        }

        .panel-label {
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--text-secondary);
            margin-bottom: 0.5rem;
        }

        /* Legend pills */
        .legend-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin: 0.6rem 0 0.95rem 0;
        }

        .legend-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.34rem 0.72rem;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid var(--border-subtle);
            font-size: 0.8rem;
            font-weight: 500;
            color: #E2E8F0;
        }

        .legend-swatch {
            width: 11px;
            height: 11px;
            border-radius: 3px;
            border: 1px solid rgba(255, 255, 255, 0.25);
            display: inline-block;
        }

        /* Coverage bars */
        .coverage-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
        }

        .coverage-top {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin-bottom: 0.5rem;
        }

        .coverage-name {
            font-size: 0.92rem;
            font-weight: 600;
            color: #F8FAFC;
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
        }

        .coverage-pct {
            font-size: 1.35rem;
            font-weight: 700;
            color: #F8FAFC;
            font-family: 'JetBrains Mono', monospace;
        }

        .progress-track {
            width: 100%;
            height: 8px;
            background: rgba(148, 163, 184, 0.14);
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 0.45rem;
        }

        .progress-fill {
            height: 100%;
            border-radius: 999px;
        }

        .coverage-sub {
            font-size: 0.76rem;
            color: var(--text-muted);
            font-family: 'JetBrains Mono', monospace;
        }

        /* Validation metric cards */
        .metric-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 1.2rem 1.3rem;
            text-align: left;
            position: relative;
            overflow: hidden;
        }

        .metric-card::before {
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 2px;
            background: linear-gradient(90deg, var(--accent-cyan), var(--accent-blue));
            opacity: 0.85;
        }

        .metric-label {
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--text-secondary);
            margin-bottom: 0.4rem;
        }

        .metric-value {
            font-size: 1.85rem;
            font-weight: 800;
            color: #F8FAFC;
            font-family: 'JetBrains Mono', monospace;
            line-height: 1.1;
        }

        .metric-note {
            font-size: 0.76rem;
            color: var(--text-muted);
            margin-top: 0.38rem;
        }

        /* Per-class table */
        .spec-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 0.75rem;
        }

        .spec-item {
            background: rgba(13, 21, 40, 0.82);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }

        .spec-key {
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--text-muted);
            margin-bottom: 0.25rem;
        }

        .spec-val {
            font-size: 0.92rem;
            font-weight: 600;
            color: #F1F5F9;
        }

        /* Buttons */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #0284C7, #2563EB);
            color: #FFFFFF;
            border: 1px solid rgba(125, 211, 252, 0.4);
            border-radius: 10px;
            font-weight: 600;
            padding: 0.62rem 1.25rem;
            transition: all 0.18s ease;
            box-shadow: 0 6px 20px rgba(37, 99, 235, 0.28);
        }

        div.stButton > button[kind="primary"]:hover {
            border-color: #7DD3FC;
            box-shadow: 0 8px 24px rgba(56, 189, 248, 0.36);
            transform: translateY(-1px);
        }

        div.stDownloadButton > button {
            background: #111C34;
            color: #E2E8F0;
            border: 1px solid var(--border-accent);
            border-radius: 10px;
            font-weight: 600;
            width: 100%;
        }

        div.stDownloadButton > button:hover {
            background: rgba(56, 189, 248, 0.12);
            border-color: #38BDF8;
            color: #FFFFFF;
        }

        /* Images inside workspace */
        [data-testid="stImage"] img {
            border-radius: 12px;
            border: 1px solid var(--border-subtle);
        }

        /* Upload zone */
        [data-testid="stFileUploaderDropzone"] {
            background: rgba(13, 21, 40, 0.72);
            border: 1px dashed rgba(56, 189, 248, 0.42);
            border-radius: 14px;
            padding: 1.2rem;
        }

        .empty-state {
            text-align: center;
            padding: 2.6rem 1.5rem;
            background: rgba(13, 21, 40, 0.55);
            border: 1px dashed rgba(148, 163, 184, 0.24);
            border-radius: 16px;
            color: var(--text-secondary);
        }

        .repo-link {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            margin-top: 0.9rem;
            padding: 0.5rem 1rem;
            border-radius: 10px;
            background: rgba(56, 189, 248, 0.1);
            border: 1px solid rgba(56, 189, 248, 0.35);
            color: #7DD3FC !important;
            text-decoration: none !important;
            font-size: 0.85rem;
            font-weight: 600;
        }

        .repo-link:hover {
            background: rgba(56, 189, 248, 0.18);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_cached_model_bundle(checkpoint_str: str) -> ModelBundle:
    """Load and cache the trained ResNet50ASPPUNet model once across interactions."""
    return load_model(Path(checkpoint_str), device=get_device())


def _render_section_header(title: str, tag: str) -> None:
    st.markdown(
        f"""
        <div class="section-heading">
            <h2 class="section-title">{title}</h2>
            <span class="section-tag">{tag}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_header(model_ready: bool, device_label: str) -> None:
    logo_uri = _logo_data_uri()
    logo_html = (
        f'<img src="{logo_uri}" class="brand-logo" alt="Segmentation Studio logo" />'
        if logo_uri
        else ""
    )
    status_cls = "ready" if model_ready else "warning"
    dot_cls = "green" if model_ready else "amber"
    status_text = "MODEL READY" if model_ready else "CHECKPOINT MISSING"

    st.markdown(
        f"""
        <div class="studio-header">
            <div class="brand-group">
                {logo_html}
                <div>
                    <div class="brand-title">SEGMENTATION STUDIO</div>
                    <div class="brand-subtitle">ResNet-50 + ASPP U-Net | Multi-Class Semantic Segmentation</div>
                </div>
            </div>
            <div class="status-group">
                <span class="status-pill {status_cls}">
                    <span class="dot {dot_cls}"></span>{status_text}
                </span>
                <span class="status-pill device">
                    <span class="dot cyan"></span>DEVICE: {device_label.upper()}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_legend() -> None:
    chips = []
    for cls_id in [0, 1, 2, 3]:
        name = CLASS_NAMES[cls_id]
        hex_color = CLASS_HEX[cls_id]
        chips.append(
            f'<span class="legend-chip">'
            f'<span class="legend-swatch" style="background:{hex_color};"></span>'
            f'{name}</span>'
        )
    st.markdown(f'<div class="legend-row">{"".join(chips)}</div>', unsafe_allow_html=True)


def _render_missing_checkpoint_notice() -> None:
    st.markdown(
        """
        <div class="studio-card" style="border-color: rgba(245, 158, 11, 0.45); margin-bottom: 1rem;">
            <div style="font-weight:700; color:#FCD34D; margin-bottom:0.35rem;">
                Trained model checkpoint not found
            </div>
            <div style="color:#CBD5E1; font-size:0.9rem; line-height:1.55;">
                Place <code>best_resnet50_aspp_unet.pth</code> in one of the following locations and refresh the app:
                <ul style="margin:0.45rem 0 0 1.15rem; padding:0;">
                    <li><code>checkpoints/best_resnet50_aspp_unet.pth</code> (recommended)</li>
                    <li><code>kaggle_out/resnet50_aspp/best_resnet50_aspp_unet.pth</code></li>
                    <li><code>kaggle_out/best_resnet50_aspp_unet.pth</code></li>
                    <li><code>best_resnet50_aspp_unet.pth</code> (repository root)</li>
                </ul>
                Inference and Grad-CAM remain disabled until a valid trained checkpoint is present.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _image_signature(uploaded_file: object) -> str:
    return f"{uploaded_file.name}:{uploaded_file.size}"  # type: ignore[attr-defined]


def main() -> None:
    _inject_custom_css()

    checkpoint_path = find_checkpoint()
    bundle: Optional[ModelBundle] = None
    load_error: Optional[str] = None
    active_device = get_device()

    if checkpoint_path is not None:
        try:
            bundle = get_cached_model_bundle(str(checkpoint_path))
            active_device = bundle.device
        except CheckpointLoadError as exc:
            load_error = str(exc)

    _render_header(model_ready=(bundle is not None), device_label=str(active_device))

    if checkpoint_path is None:
        _render_missing_checkpoint_notice()
    elif load_error is not None:
        st.error(f"Checkpoint loading error: {load_error}")

    # --- HERO SECTION ---
    st.markdown(
        """
        <div class="hero-card">
            <span class="hero-eyebrow">Computer Vision Showcase</span>
            <h1 class="hero-heading">Pixel-level scene understanding with ResNet-50 + ASPP U-Net.</h1>
            <p class="hero-copy">
                Semantic segmentation classifies every pixel in an image into a semantic category.
                Upload a street, vehicle, or portrait photograph to run inference with a trained PyTorch
                <strong>ResNet-50 + ASPP U-Net</strong> model detecting <strong>Person</strong>, <strong>Car</strong>,
                and <strong>Motorbike</strong> regions against the background, then inspect the model's
                focus using gradient-based <strong>Grad-CAM</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    upload_col, action_col = st.columns([3, 1.2], gap="medium")
    with upload_col:
        uploaded_file = st.file_uploader(
            "Upload an image (JPG, JPEG, or PNG)",
            type=["jpg", "jpeg", "png"],
            help="Images are converted to RGB and resized to 512×512 with ImageNet normalization before inference.",
        )

    uploaded_image: Optional[Image.Image] = None
    if uploaded_file is not None:
        try:
            uploaded_image = Image.open(uploaded_file).convert("RGB")
            sig = _image_signature(uploaded_file)
            if st.session_state.get("active_image_sig") != sig:
                st.session_state["active_image_sig"] = sig
                st.session_state.pop("inference_result", None)
                st.session_state.pop("gradcam_cache", None)
        except (UnidentifiedImageError, OSError) as exc:
            st.error(f"Could not read the uploaded image: {exc}")
            uploaded_image = None

    with action_col:
        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
        run_clicked = st.button(
            "Run Segmentation",
            type="primary",
            use_container_width=True,
            disabled=(uploaded_image is None or bundle is None),
        )
        if uploaded_image is not None:
            w, h = uploaded_image.size
            st.caption(f"Loaded RGB image: {w} × {h} px")
        elif bundle is not None:
            st.caption(f"Checkpoint: `{bundle.checkpoint_path.name}`")

    if run_clicked and uploaded_image is not None and bundle is not None:
        current_tta = bool(st.session_state.get("use_hflip_tta", False))
        with st.spinner("Running ResNet-50 + ASPP U-Net segmentation inference..."):
            try:
                result = run_inference(bundle, uploaded_image, use_tta=current_tta)
                st.session_state["inference_result"] = result
                st.session_state["gradcam_cache"] = {}
            except Exception as exc:
                st.error(f"Inference failed: {exc}")

    # --- IMAGE WORKSPACE ---
    _render_section_header("Image Workspace", "Original · Mask · Overlay")
    _render_legend()

    inference_result: Optional[InferenceResult] = st.session_state.get("inference_result")

    if uploaded_image is None:
        st.markdown(
            """
            <div class="empty-state">
                <div style="font-size:1.05rem; font-weight:600; color:#E2E8F0; margin-bottom:0.35rem;">
                    No image uploaded yet
                </div>
                <div style="font-size:0.88rem;">
                    Upload a JPG, JPEG, or PNG image above and click <strong>Run Segmentation</strong> to generate predictions.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif inference_result is None:
        preview_left, preview_right = st.columns([1.2, 1], gap="large")
        with preview_left:
            st.markdown('<div class="panel-label">Uploaded Preview</div>', unsafe_allow_html=True)
            st.image(uploaded_image, use_container_width=True)
        with preview_right:
            msg = (
                "Click <strong>Run Segmentation</strong> to execute the trained model and inspect the predicted mask, overlay, class coverage, and Grad-CAM heatmap."
                if bundle is not None
                else "Inference is unavailable until <code>best_resnet50_aspp_unet.pth</code> is placed in <code>checkpoints/</code>."
            )
            st.markdown(
                f"""
                <div class="studio-card" style="margin-top:1.5rem;">
                    <div style="font-weight:700; color:#F8FAFC; margin-bottom:0.45rem;">Ready for inference</div>
                    <div style="color:#94A3B8; font-size:0.9rem; line-height:1.6;">{msg}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        # Controls bar
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.25, 1.0, 1.0, 1.25], gap="medium")
        with ctrl1:
            view_mode = st.radio(
                "Visualization Mode",
                options=["Triple View", "Overlay Focus", "Mask Focus"],
                horizontal=True,
            )
        with ctrl2:
            overlay_opacity = st.slider(
                "Overlay Opacity",
                min_value=0.0,
                max_value=1.0,
                value=0.52,
                step=0.02,
            )
        with ctrl3:
            conf_threshold = st.slider(
                "Confidence Threshold",
                min_value=0.0,
                max_value=0.90,
                value=0.00,
                step=0.05,
                help="Pixels predicted as foreground with winning probability below this threshold fall back to Background.",
            )
        with ctrl4:
            opt_a, opt_b, opt_c = st.columns(3)
            with opt_a:
                dim_background = st.toggle("Dim BG", value=False)
            with opt_b:
                highlight_contours = st.toggle("Contours", value=True)
            with opt_c:
                use_hflip_tta = st.toggle("H-Flip TTA", value=False, key="use_hflip_tta")

        # Re-run inference automatically when H-Flip TTA toggle changes
        if bundle is not None and inference_result.use_tta != use_hflip_tta:
            with st.spinner("Updating segmentation with H-Flip TTA..." if use_hflip_tta else "Running single-pass segmentation..."):
                try:
                    inference_result = run_inference(bundle, uploaded_image, use_tta=use_hflip_tta)
                    st.session_state["inference_result"] = inference_result
                    st.session_state["gradcam_cache"] = {}
                except Exception as exc:
                    st.error(f"Inference failed: {exc}")

        active_mask_512 = apply_confidence_threshold(
            inference_result.probs_512,
            threshold=conf_threshold,
        )
        active_mask_original = resize_mask_nearest(active_mask_512, uploaded_image.size)

        # Show / hide individual classes
        cls_cols = st.columns(4)
        visible_classes: list[int] = []
        for idx, cls_id in enumerate([0, 1, 2, 3]):
            with cls_cols[idx]:
                if st.checkbox(CLASS_NAMES[cls_id], value=True, key=f"vis_cls_{cls_id}"):
                    visible_classes.append(cls_id)

        mask_image = mask_to_color(
            active_mask_original,
            visible_classes=visible_classes,
            highlight_contours=highlight_contours,
        )
        overlay_image = create_overlay(
            uploaded_image,
            active_mask_original,
            alpha=overlay_opacity,
            visible_classes=visible_classes,
            dim_background=dim_background,
            highlight_contours=highlight_contours,
        )

        if view_mode == "Triple View":
            c1, c2, c3 = st.columns(3, gap="medium")
            with c1:
                st.markdown('<div class="panel-label">Original Image</div>', unsafe_allow_html=True)
                st.image(uploaded_image, use_container_width=True)
            with c2:
                st.markdown('<div class="panel-label">Predicted Segmentation Mask</div>', unsafe_allow_html=True)
                st.image(mask_image, use_container_width=True)
            with c3:
                st.markdown('<div class="panel-label">Segmentation Overlay</div>', unsafe_allow_html=True)
                st.image(overlay_image, use_container_width=True)
        elif view_mode == "Overlay Focus":
            st.markdown('<div class="panel-label">Segmentation Overlay (Focus View)</div>', unsafe_allow_html=True)
            st.image(overlay_image, use_container_width=True)
        else:
            st.markdown('<div class="panel-label">Predicted Segmentation Mask (Focus View)</div>', unsafe_allow_html=True)
            st.image(mask_image, use_container_width=True)

        meta_col, dl1, dl2 = st.columns([2, 1, 1], gap="medium")
        with meta_col:
            tta_label = "On" if inference_result.use_tta else "Off"
            st.caption(
                f"Inference time: **{inference_result.inference_ms:.1f} ms** on "
                f"`{inference_result.device_used}` · Model input: `512×512` · TTA: `{tta_label}` "
                f"→ Mask resized via nearest-neighbor to `{uploaded_image.size[0]}×{uploaded_image.size[1]}`."
            )
        with dl1:
            st.download_button(
                "Download Mask (PNG)",
                data=pil_to_png_bytes(mask_image),
                file_name="segmentation_mask.png",
                mime="image/png",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                "Download Overlay (PNG)",
                data=pil_to_png_bytes(overlay_image),
                file_name="segmentation_overlay.png",
                mime="image/png",
                use_container_width=True,
            )

        # --- CLASS ANALYSIS ---
        _render_section_header(
            "Class Analysis",
            "Predicted Pixel Coverage · Not Accuracy or Confidence",
        )
        coverage = compute_class_coverage(active_mask_original)
        cov_cols = st.columns(3, gap="medium")
        for col, cls_id in zip(cov_cols, FOREGROUND_CLASS_IDS):
            name = CLASS_NAMES[cls_id]
            stats = coverage[name]
            pct = float(stats["percentage"])
            px = int(stats["pixels"])
            hex_color = str(stats["hex"])
            with col:
                st.markdown(
                    f"""
                    <div class="coverage-card">
                        <div class="coverage-top">
                            <span class="coverage-name">
                                <span class="legend-swatch" style="background:{hex_color};"></span>{name}
                            </span>
                            <span class="coverage-pct">{pct:.2f}%</span>
                        </div>
                        <div class="progress-track">
                            <div class="progress-fill" style="width:{min(pct, 100.0):.2f}%; background:{hex_color};"></div>
                        </div>
                        <div class="coverage-sub">{px:,} pixels of {active_mask_original.size:,} total</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # --- EXPLAINABILITY (GRAD-CAM) ---
        _render_section_header(
            "Explainability (Grad-CAM)",
            "Target Layer: model.dec1.double_conv[-2]",
        )
        if bundle is None:
            st.info("Grad-CAM requires the loaded trained model checkpoint.")
        else:
            cam_ctrl, cam_info = st.columns([1.2, 2.2], gap="large")
            with cam_ctrl:
                selected_cls_name = st.selectbox(
                    "Select foreground class for Grad-CAM",
                    options=["Person", "Car", "Motorbike"],
                    index=0,
                )
                selected_cls_id = {"Person": 1, "Car": 2, "Motorbike": 3}[selected_cls_name]
                cam_alpha = st.slider(
                    "Heatmap Blend",
                    min_value=0.15,
                    max_value=0.85,
                    value=0.48,
                    step=0.03,
                )
                run_cam_clicked = st.button(
                    f"Generate Grad-CAM ({selected_cls_name})",
                    use_container_width=True,
                )
            with cam_info:
                st.markdown(
                    """
                    <div class="studio-card">
                        <div style="font-weight:700; color:#F8FAFC; margin-bottom:0.35rem;">
                            What does Grad-CAM visualize?
                        </div>
                        <div style="color:#94A3B8; font-size:0.88rem; line-height:1.58;">
                            Gradient-weighted Class Activation Mapping (Grad-CAM) backpropagates gradients from
                            the predicted pixels of the selected class to <code>model.dec1.double_conv[-2]</code>.
                            Warmer regions (yellow/red) indicate stronger positive influence on the model's
                            segmentation decision for that class.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            gradcam_cache: dict[tuple[int, float], object] = st.session_state.setdefault("gradcam_cache", {})
            cache_key = (selected_cls_id, round(cam_alpha, 2))

            if run_cam_clicked:
                with st.spinner(f"Computing real Grad-CAM gradients for {selected_cls_name}..."):
                    try:
                        cam_res = generate_gradcam(
                            model=bundle.model,
                            device=bundle.device,
                            input_tensor_cpu=inference_result.input_tensor,
                            pred_mask_512=active_mask_512,
                            original_image=uploaded_image,
                            class_id=selected_cls_id,
                            alpha=cam_alpha,
                        )
                        gradcam_cache[cache_key] = cam_res
                        st.session_state["last_cam_key"] = cache_key
                    except GradCAMError as exc:
                        st.warning(str(exc))

            active_cam = gradcam_cache.get(cache_key)
            if active_cam is not None:
                g_left, g_right = st.columns(2, gap="medium")
                with g_left:
                    st.markdown('<div class="panel-label">Original Image</div>', unsafe_allow_html=True)
                    st.image(uploaded_image, use_container_width=True)
                with g_right:
                    st.markdown(
                        f'<div class="panel-label">Grad-CAM Heatmap — {active_cam.class_name}</div>',
                        unsafe_allow_html=True,
                    )
                    st.image(active_cam.overlay_image, use_container_width=True)

    # --- MODEL PERFORMANCE (VALIDATION SET) ---
    _render_section_header(
        "Model Performance",
        "PASCAL VOC 2012 Validation Set · 545 Images",
    )
    st.caption(
        "These metrics are **offline validation-set results** recorded at the best checkpoint "
        f"(epoch {VALIDATION_METRICS['best_epoch']} of {VALIDATION_METRICS['total_epochs']}, Single-Pass; "
        f"H-Flip TTA FG mIoU: **{VALIDATION_METRICS['tta']['fg_miou']*100:.2f}%**) — "  # type: ignore[index]
        "**not** accuracy for the currently uploaded image."
    )

    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Foreground Mean IoU</div>
                <div class="metric-value">{VALIDATION_METRICS['fg_miou']*100:.2f}%</div>
                <div class="metric-note">Mean of Person, Car, and Motorbike IoU</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Foreground Dice</div>
                <div class="metric-value">{VALIDATION_METRICS['fg_dice']*100:.2f}%</div>
                <div class="metric-note">Mean foreground F1 / Dice score</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Pixel Accuracy</div>
                <div class="metric-value">{VALIDATION_METRICS['pixel_accuracy']*100:.2f}%</div>
                <div class="metric-note">All valid pixels across 545 val images</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    pc_cols = st.columns(3, gap="medium")
    per_class = VALIDATION_METRICS["per_class"]
    for col, cls_id in zip(pc_cols, FOREGROUND_CLASS_IDS):
        name = CLASS_NAMES[cls_id]
        hex_color = CLASS_HEX[cls_id]
        cls_metrics = per_class[name]  # type: ignore[index]
        iou_pct = cls_metrics["iou"] * 100
        dice_pct = cls_metrics["dice"] * 100
        with col:
            st.markdown(
                f"""
                <div class="studio-card">
                    <div class="coverage-name" style="margin-bottom:0.75rem;">
                        <span class="legend-swatch" style="background:{hex_color};"></span>{name} (Validation)
                    </div>
                    <div style="display:flex; justify-content:space-between; margin-bottom:0.35rem;">
                        <span style="color:#94A3B8; font-size:0.84rem;">IoU</span>
                        <span style="font-family:'JetBrains Mono',monospace; font-weight:700; color:#F8FAFC;">{iou_pct:.2f}%</span>
                    </div>
                    <div class="progress-track">
                        <div class="progress-fill" style="width:{iou_pct:.2f}%; background:{hex_color};"></div>
                    </div>
                    <div style="display:flex; justify-content:space-between; margin:0.55rem 0 0.35rem 0;">
                        <span style="color:#94A3B8; font-size:0.84rem;">Dice</span>
                        <span style="font-family:'JetBrains Mono',monospace; font-weight:700; color:#F8FAFC;">{dice_pct:.2f}%</span>
                    </div>
                    <div class="progress-track">
                        <div class="progress-fill" style="width:{dice_pct:.2f}%; background:{hex_color}; opacity:0.75;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --- ABOUT THE PROJECT ---
    _render_section_header("About the Project", "Architecture & Configuration")
    st.markdown(
        f"""
        <div class="spec-grid">
            <div class="spec-item"><div class="spec-key">Architecture</div><div class="spec-val">ResNet-50 + ASPP U-Net</div></div>
            <div class="spec-item"><div class="spec-key">Framework</div><div class="spec-val">PyTorch</div></div>
            <div class="spec-item"><div class="spec-key">Dataset</div><div class="spec-val">VOC 2012 + SBD (trainaug)</div></div>
            <div class="spec-item"><div class="spec-key">Input Resolution</div><div class="spec-val">512 × 512</div></div>
            <div class="spec-item"><div class="spec-key">Training Epochs</div><div class="spec-val">45 (best: epoch 35)</div></div>
            <div class="spec-item"><div class="spec-key">Encoder</div><div class="spec-val">Pretrained ResNet-50 + ASPP</div></div>
            <div class="spec-item"><div class="spec-key">Decoder</div><div class="spec-val">Bilinear U-Net Decoder</div></div>
            <div class="spec-item"><div class="spec-key">Classes</div><div class="spec-val">{", ".join(CLASS_NAMES_WITH_BG)}</div></div>
        </div>
        <a class="repo-link" href="{REPO_URL}" target="_blank" rel="noopener noreferrer">
            View Source on GitHub →
        </a>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
