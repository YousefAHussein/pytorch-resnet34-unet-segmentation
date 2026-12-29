"""Segmentation Studio — Minimal Matte Obsidian Workbench UI.

Powered by PyTorch ResNet-50 + ASPP U-Net (512x512, 4 classes).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import streamlit as st
from PIL import Image, UnidentifiedImageError

from model.architecture import CLASS_NAMES, FOREGROUND_CLASS_IDS, INPUT_SIZE
from model.gradcam import GradCAMError, blend_gradcam_overlay, generate_gradcam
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

CLASS_ACCENT: dict[int, str] = {
    1: "#F43F5E",  # Person
    2: "#38BDF8",  # Car
    3: "#10B981",  # Motorbike
}

st.set_page_config(
    page_title="Segmentation Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_workbench_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
            --bg: #0A0C0F;
            --surface: #111418;
            --surface-hover: #171B21;
            --border: #232730;
            --text: #F3F4F6;
            --muted: #8B949E;
            --person: #F43F5E;
            --car: #38BDF8;
            --motorbike: #10B981;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
            color: var(--text);
        }

        .stApp {
            background-color: var(--bg);
        }

        /* Minimal chrome */
        #MainMenu, footer, .stAppDeployButton {
            visibility: hidden;
            height: 0;
        }
        header[data-testid="stHeader"] {
            background: transparent;
            height: 1.5rem;
        }

        /* Main canvas padding */
        .block-container {
            padding-top: 0.75rem;
            padding-bottom: 1.25rem;
            padding-left: 1.75rem;
            padding-right: 1.75rem;
            max-width: 100%;
        }

        /* Left control rail */
        section[data-testid="stSidebar"] {
            background-color: var(--surface);
            border-right: 1px solid var(--border);
            width: 300px !important;
            min-width: 280px !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 1rem;
            padding-left: 1rem;
            padding-right: 1rem;
            padding-bottom: 1.25rem;
        }

        .rail-label {
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--muted);
            margin: 0.9rem 0 0.4rem 0;
        }
        .rail-label.first {
            margin-top: 0;
        }
        .rail-divider {
            height: 1px;
            background: var(--border);
            margin: 0.85rem 0;
        }

        /* Flat hairline top header bar */
        .workbench-header {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem 1rem;
            padding: 0 0 0.65rem 0;
            margin-bottom: 0.85rem;
            border-bottom: 1px solid var(--border);
        }
        .workbench-title {
            font-size: 1.05rem !important;
            font-weight: 600 !important;
            letter-spacing: -0.015em;
            color: var(--text);
            margin: 0 !important;
            padding: 0 !important;
            line-height: 1.25 !important;
        }
        .workbench-meta {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-size: 0.75rem;
            color: var(--muted);
            white-space: nowrap;
        }

        /* Notice banner */
        .notice-box {
            background: var(--surface);
            border: 1px solid #3B3220;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.85rem;
            font-size: 0.84rem;
            color: #E5E7EB;
        }
        .notice-box code {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-size: 0.78rem;
            color: #FCD34D;
        }

        /* File uploader in sidebar */
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
            background: var(--bg);
            border: 1px dashed var(--border);
            border-radius: 8px;
            padding: 0.6rem 0.75rem;
        }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #3B4252;
        }
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] section > button {
            border-radius: 6px;
            border: 1px solid var(--border);
            background: var(--surface);
            color: var(--text);
            font-size: 0.78rem;
        }
        section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] {
            background: var(--bg);
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 0.25rem 0.5rem;
        }

        /* Compact checkboxes & toggles */
        [data-testid="stCheckbox"] label,
        [data-testid="stCheckbox"] label p,
        [data-testid="stToggle"] label,
        [data-testid="stToggle"] label p {
            white-space: nowrap;
            font-size: 0.84rem;
            color: var(--text);
        }
        section[data-testid="stSidebar"] [data-testid="stCheckbox"] {
            margin-bottom: -0.35rem;
        }
        section[data-testid="stSidebar"] .stSlider {
            padding-top: 0.15rem;
            padding-bottom: 0.15rem;
        }
        section[data-testid="stSidebar"] .stSlider label p {
            font-size: 0.82rem;
            color: var(--text);
        }

        /* Coverage bars inside sidebar */
        .cov-list {
            display: flex;
            flex-direction: column;
            gap: 0.52rem;
        }
        .cov-row {
            display: flex;
            flex-direction: column;
            gap: 0.2rem;
        }
        .cov-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.78rem;
        }
        .cov-name {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            color: var(--text);
            font-weight: 500;
        }
        .cov-dot {
            width: 8px;
            height: 8px;
            border-radius: 2px;
            display: inline-block;
            flex-shrink: 0;
        }
        .cov-nums {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-size: 0.72rem;
            color: var(--muted);
        }
        .cov-nums strong {
            color: var(--text);
            font-weight: 600;
        }
        .cov-track {
            width: 100%;
            height: 4px;
            background: #1B1F27;
            border-radius: 4px;
            overflow: hidden;
        }
        .cov-fill {
            height: 100%;
            border-radius: 4px;
        }

        /* Subtle export buttons */
        section[data-testid="stSidebar"] div.stDownloadButton > button {
            background: var(--bg);
            color: var(--text);
            border: 1px solid var(--border);
            border-radius: 8px;
            font-size: 0.8rem;
            font-weight: 500;
            padding: 0.45rem 0.75rem;
            width: 100%;
            box-shadow: none;
            transition: background 0.12s ease, border-color 0.12s ease;
        }
        section[data-testid="stSidebar"] div.stDownloadButton > button:hover {
            background: var(--surface-hover);
            border-color: #3A4150;
            color: #FFFFFF;
        }

        /* Clean hairline tabs */
        div[data-baseweb="tab-list"] {
            gap: 1.25rem;
            border-bottom: 1px solid var(--border);
            margin-bottom: 0.85rem;
        }
        button[data-baseweb="tab"] {
            background: transparent !important;
            padding: 0.4rem 0.1rem 0.55rem 0.1rem !important;
            font-size: 0.84rem !important;
            font-weight: 500 !important;
            color: var(--muted) !important;
            border: none !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: var(--text) !important;
        }
        div[data-baseweb="tab-highlight"] {
            background-color: var(--text) !important;
            height: 1.5px !important;
        }
        div[data-baseweb="tab-border"] {
            background-color: transparent !important;
        }

        /* Viewport-fitted image frames */
        .panel-caption {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--muted);
            margin-bottom: 0.35rem;
        }
        [data-testid="stImage"] {
            display: flex;
            justify-content: center;
        }
        [data-testid="stImage"] img {
            border-radius: 8px;
            border: 1px solid var(--border);
            max-height: calc(100vh - 175px);
            width: auto;
            max-width: 100%;
            object-fit: contain;
        }

        /* Clean centered empty state */
        .empty-stage {
            height: calc(100vh - 145px);
            min-height: 360px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            background: var(--surface);
            border: 1px dashed var(--border);
            border-radius: 8px;
            padding: 2rem;
        }
        .empty-title {
            font-size: 0.96rem;
            font-weight: 600;
            color: var(--text);
            margin-bottom: 0.35rem;
        }
        .empty-sub {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-size: 0.76rem;
            color: var(--muted);
        }

        .mono-meta {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-size: 0.72rem;
            color: var(--muted);
            margin-top: 0.3rem;
        }

        /* Tighten vertical gaps inside tabs */
        div[data-testid="stTabs"] [data-testid="stVerticalBlock"] {
            gap: 0.6rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_cached_model_bundle(checkpoint_str: str) -> ModelBundle:
    """Load and cache the trained ResNet50ASPPUNet model once across interactions."""
    return load_model(Path(checkpoint_str), device=get_device())


def _image_signature(uploaded_file: object) -> str:
    return f"{uploaded_file.name}:{uploaded_file.size}"  # type: ignore[attr-defined]


def _render_sidebar_coverage(
    coverage: Optional[dict[str, dict[str, float | int | str]]],
    total_pixels: int,
) -> None:
    rows = []
    for cls_id in FOREGROUND_CLASS_IDS:
        name = CLASS_NAMES[cls_id]
        accent = CLASS_ACCENT[cls_id]
        if coverage is not None and name in coverage:
            pct = float(coverage[name]["percentage"])
            px = int(coverage[name]["pixels"])
            nums = f"<strong>{pct:.1f}%</strong> · {px:,} px"
            width = min(pct, 100.0)
        else:
            nums = "<strong>—</strong>"
            width = 0.0
        rows.append(
            f'<div class="cov-row">'
            f'  <div class="cov-head">'
            f'    <span class="cov-name"><span class="cov-dot" style="background:{accent};"></span>{name}</span>'
            f'    <span class="cov-nums">{nums}</span>'
            f'  </div>'
            f'  <div class="cov-track"><div class="cov-fill" style="width:{width:.2f}%; background:{accent};"></div></div>'
            f'</div>'
        )
    footer = (
        f'<div class="mono-meta">{total_pixels:,} px total</div>'
        if total_pixels > 0
        else ""
    )
    st.markdown(f'<div class="cov-list">{"".join(rows)}</div>{footer}', unsafe_allow_html=True)


def main() -> None:
    _inject_workbench_css()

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

    # --- LEFT SIDEBAR (CONTROL RAIL) ---
    with st.sidebar:
        st.markdown('<div class="rail-label first">Input Image</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )

        uploaded_image: Optional[Image.Image] = None
        image_sig: Optional[str] = None
        if uploaded_file is not None:
            try:
                uploaded_image = Image.open(uploaded_file).convert("RGB")
                image_sig = _image_signature(uploaded_file)
                if st.session_state.get("active_image_sig") != image_sig:
                    st.session_state["active_image_sig"] = image_sig
                    st.session_state.pop("inference_result", None)
                    st.session_state["gradcam_cache"] = {}
                    st.session_state.pop("last_cam_key", None)
                w, h = uploaded_image.size
                st.markdown(
                    f'<div class="mono-meta">{w} × {h} px · RGB</div>',
                    unsafe_allow_html=True,
                )
            except (UnidentifiedImageError, OSError) as exc:
                st.error(f"Could not read image: {exc}")
                uploaded_image = None

        st.markdown('<div class="rail-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="rail-label first">Classes</div>', unsafe_allow_html=True)
        visible_classes: list[int] = [0]
        for cls_id in FOREGROUND_CLASS_IDS:
            if st.checkbox(CLASS_NAMES[cls_id], value=True, key=f"vis_cls_{cls_id}"):
                visible_classes.append(cls_id)

        st.markdown('<div class="rail-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="rail-label first">Display Controls</div>', unsafe_allow_html=True)
        overlay_opacity = st.slider(
            "Overlay Opacity",
            min_value=0.0,
            max_value=1.0,
            value=0.52,
            step=0.02,
        )
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=0.90,
            value=0.00,
            step=0.05,
        )
        dim_background = st.toggle(
            "Dim Background",
            value=False,
            help="Darkens background pixels in Overlay so detected subjects stand out.",
        )

        # Auto-run segmentation immediately on upload
        inference_result: Optional[InferenceResult] = st.session_state.get("inference_result")
        if uploaded_image is not None and bundle is not None and inference_result is None:
            with st.spinner("Segmenting..."):
                try:
                    inference_result = run_inference(bundle, uploaded_image, use_tta=False)
                    st.session_state["inference_result"] = inference_result
                    st.session_state["gradcam_cache"] = {}
                except Exception as exc:
                    st.error(f"Inference failed: {exc}")
                    inference_result = None

        active_mask_512 = None
        active_mask_original = None
        mask_image: Optional[Image.Image] = None
        overlay_image: Optional[Image.Image] = None
        coverage = None
        total_pixels = 0

        if uploaded_image is not None and inference_result is not None:
            active_mask_512 = apply_confidence_threshold(
                inference_result.probs_512,
                threshold=conf_threshold,
            )
            active_mask_original = resize_mask_nearest(active_mask_512, uploaded_image.size)
            mask_image = mask_to_color(active_mask_original, visible_classes=visible_classes)
            overlay_image = create_overlay(
                uploaded_image,
                active_mask_original,
                alpha=overlay_opacity,
                visible_classes=visible_classes,
                dim_background=dim_background,
            )
            coverage = compute_class_coverage(active_mask_original)
            total_pixels = int(active_mask_original.size)

        st.markdown('<div class="rail-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="rail-label first">Class Coverage</div>', unsafe_allow_html=True)
        _render_sidebar_coverage(coverage, total_pixels)

        st.markdown('<div class="rail-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="rail-label first">Export</div>', unsafe_allow_html=True)
        st.download_button(
            "Download Mask PNG",
            data=pil_to_png_bytes(mask_image) if mask_image is not None else b"",
            file_name="segmentation_mask.png",
            mime="image/png",
            disabled=(mask_image is None),
            use_container_width=True,
        )
        st.download_button(
            "Download Overlay PNG",
            data=pil_to_png_bytes(overlay_image) if overlay_image is not None else b"",
            file_name="segmentation_overlay.png",
            mime="image/png",
            disabled=(overlay_image is None),
            use_container_width=True,
        )

    # --- MAIN CANVAS (SINGLE-VIEWPORT STAGE) ---
    device_str = str(active_device).upper()
    if inference_result is not None:
        meta_text = (
            f"ResNet-50 + ASPP · {INPUT_SIZE}×{INPUT_SIZE} · {device_str} · "
            f"{inference_result.inference_ms:.0f} ms"
        )
    elif bundle is not None:
        meta_text = f"ResNet-50 + ASPP · {INPUT_SIZE}×{INPUT_SIZE} · {device_str} · Ready"
    else:
        meta_text = f"ResNet-50 + ASPP · {INPUT_SIZE}×{INPUT_SIZE} · Checkpoint Missing"

    st.markdown(
        f"""
        <div class="workbench-header">
            <div class="workbench-title">Segmentation Studio</div>
            <span class="workbench-meta">{meta_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if checkpoint_path is None:
        st.markdown(
            """
            <div class="notice-box">
                Checkpoint <code>best_resnet50_aspp_unet.pth</code> not found.
                Place it in <code>checkpoints/</code> and refresh.
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif load_error is not None:
        st.error(f"Checkpoint loading error: {load_error}")

    if uploaded_image is None or inference_result is None or overlay_image is None or mask_image is None:
        st.markdown(
            """
            <div class="empty-stage">
                <div class="empty-title">Drop an image in the sidebar to begin</div>
                <div class="empty-sub">JPG · JPEG · PNG · Auto-runs ResNet-50 + ASPP at 512×512</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    tab_overlay, tab_compare, tab_mask, tab_gradcam = st.tabs(
        ["Overlay", "Compare", "Mask", "Grad-CAM"]
    )

    with tab_overlay:
        st.image(overlay_image, use_container_width=True)

    with tab_compare:
        c1, c2, c3 = st.columns(3, gap="small")
        with c1:
            st.markdown('<div class="panel-caption">Original</div>', unsafe_allow_html=True)
            st.image(uploaded_image, use_container_width=True)
        with c2:
            st.markdown('<div class="panel-caption">Mask</div>', unsafe_allow_html=True)
            st.image(mask_image, use_container_width=True)
        with c3:
            st.markdown('<div class="panel-caption">Overlay</div>', unsafe_allow_html=True)
            st.image(overlay_image, use_container_width=True)

    with tab_mask:
        st.image(mask_image, use_container_width=True)

    with tab_gradcam:
        if bundle is None:
            st.info("Grad-CAM requires a loaded checkpoint.")
            return

        cam_c1, cam_c2, cam_c3 = st.columns([1.1, 1.4, 1.5], gap="medium", vertical_alignment="center")
        with cam_c1:
            selected_cls_name = st.selectbox(
                "Class",
                options=["Person", "Car", "Motorbike"],
                index=0,
                label_visibility="collapsed",
            )
            selected_cls_id = {"Person": 1, "Car": 2, "Motorbike": 3}[selected_cls_name]
        with cam_c2:
            cam_alpha = st.slider(
                "Blend",
                min_value=0.15,
                max_value=0.85,
                value=0.48,
                step=0.03,
            )
        with cam_c3:
            cam_status_slot = st.empty()

        gradcam_cache: dict[tuple[str, int], object] = st.session_state.setdefault("gradcam_cache", {})
        cache_key = (image_sig or "", selected_cls_id)

        cam_warning: Optional[str] = None
        if cache_key not in gradcam_cache and active_mask_512 is not None:
            with cam_status_slot.container():
                with st.spinner(f"Computing {selected_cls_name} Grad-CAM..."):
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
                        cam_warning = str(exc)
        elif cache_key in gradcam_cache:
            st.session_state["last_cam_key"] = cache_key

        if cam_warning is not None:
            cam_status_slot.markdown(
                f'<div class="mono-meta" style="color:#F59E0B;">{cam_warning}</div>',
                unsafe_allow_html=True,
            )
        elif cache_key in gradcam_cache:
            cam_status_slot.markdown(
                f'<div class="mono-meta">Layer: model.dec1.double_conv[-2] · {selected_cls_name}</div>',
                unsafe_allow_html=True,
            )

        # Keep container mounted with previous heatmap if newly selected class is absent.
        active_cam = gradcam_cache.get(cache_key)
        if active_cam is None:
            last_key = st.session_state.get("last_cam_key")
            if last_key is not None and last_key[0] == (image_sig or ""):
                active_cam = gradcam_cache.get(last_key)

        cam_stage = st.container()
        with cam_stage:
            if active_cam is not None:
                blended = blend_gradcam_overlay(
                    uploaded_image,
                    active_cam.heatmap_original,
                    alpha=cam_alpha,
                )
                st.image(blended, use_container_width=True)
            else:
                st.markdown(
                    """
                    <div class="empty-stage" style="height: calc(100vh - 235px);">
                        <div class="empty-title">No pixels detected for this class</div>
                        <div class="empty-sub">Select a detected foreground class above to inspect Grad-CAM.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
