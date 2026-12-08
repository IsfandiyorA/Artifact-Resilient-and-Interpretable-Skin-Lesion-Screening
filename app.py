import os
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from pytorch_grad_cam import LayerCAM, EigenCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.model import load_calibration, load_trained_model, predict_proba, val_transform
from src.preprocessing import assess_image_quality, preprocess_lesion_image

st.set_page_config(
    page_title="SkinLesionAI — Automated Dermoscopic Screening",
    layout="wide",
)

USE_TTA = True
CAM_OPACITY = 0.50


@st.cache_resource
def get_trained_model_and_calibration():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "models", "best_efficientnet_dullrazor.pth")
    calib_path = os.path.join(base_dir, "models", "calibration.json")
    model, device = load_trained_model(model_path)
    calib = load_calibration(calib_path)
    return model, device, calib


def is_border_artifact(grayscale_cam: np.ndarray) -> bool:
    """Checks whether the heatmap focus has shifted to the outer edges of the frame."""
    h, w = grayscale_cam.shape
    border = int(h * 0.12)
    center_region = grayscale_cam[border : h - border, border : w - border]
    return float(center_region.max()) < 0.45


def generate_smart_heatmap(
    model,
    input_tensor,
    prob_malignant: float,
) -> tuple[np.ndarray, str, str]:
    """Automatically selects the XAI method and returns (heatmap, method_name, explanation)."""
    target_layers = [model.features[-2]]

    if prob_malignant >= DEFAULT_THRESHOLD:
        with LayerCAM(model=model, target_layers=target_layers) as cam:
            heatmap = cam(
                input_tensor=input_tensor,
                targets=[ClassifierOutputTarget(1)],
                eigen_smooth=True,
            )[0, :]
        if not is_border_artifact(heatmap):
            return (
                heatmap,
                "LayerCAM (Malignant target)",
                "Highlighted regions indicate features that increased the malignancy risk score (LayerCAM).",
            )

    with EigenCAM(model=model, target_layers=target_layers) as cam:
        heatmap = cam(
            input_tensor=input_tensor,
            targets=None,
            eigen_smooth=True,
        )[0, :]
    return (
        heatmap,
        "EigenCAM (Class-agnostic fallback)",
        "Shows the primary visually salient structures in the image (EigenCAM — class-agnostic map "
        "used for low-risk predictions or border artifacts).",
    )


try:
    model, device, calib = get_trained_model_and_calibration()
except FileNotFoundError as exc:
    st.error(f"Failed to load model: {exc}")
    st.stop()

DEFAULT_THRESHOLD = float(calib["threshold"])
BORDERLINE_THRESHOLD = float(calib["borderline_threshold"])
TEMPERATURE = float(calib["temperature"])
USE_COLOR_CONSTANCY = bool(calib.get("use_color_constancy", False))

st.title("SkinLesionAI")
st.caption(
    "Upload a dermoscopic skin lesion image — the system automatically checks image quality, "
    "removes hair artifacts, estimates malignancy risk (mel/bcc), and highlights model attention regions."
)

uploaded_file = st.file_uploader(
    "Choose an image (JPG or PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    try:
        raw_img = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("Could not read the image. Please upload a valid JPG or PNG file.")
        st.stop()

    with st.spinner("Analyzing image..."):
        raw_img_np = np.array(raw_img)
        quality = assess_image_quality(raw_img_np)

        # 1. Unified preprocessing: vignette/square crop -> adaptive DullRazor -> 224x224
        prep = preprocess_lesion_image(
            raw_img_np,
            size=224,
            use_dullrazor=True,
            use_smart_crop=True,
            use_color_constancy=USE_COLOR_CONSTANCY,
        )
        processed_img = prep["processed_img"]
        input_tensor = val_transform(processed_img).unsqueeze(0).to(device)

        # 2. Prediction (4x TTA + Temperature Scaling)
        prob_malignant = predict_proba(
            model=model,
            img_np=processed_img,
            device=device,
            transform_fn=val_transform,
            use_tta=USE_TTA,
            temperature=TEMPERATURE,
        )

        # 3. XAI heatmap
        grayscale_cam, _, cam_caption = generate_smart_heatmap(
            model, input_tensor, prob_malignant
        )
        rgb_img_float = (processed_img / 255.0).astype(np.float32)
        visualization = show_cam_on_image(
            rgb_img_float,
            grayscale_cam,
            use_rgb=True,
            image_weight=1.0 - CAM_OPACITY,
        )

    # Image quality warning (if blurry, too dark, or overexposed)
    if not quality["is_good"]:
        st.info(
            "Image quality notice (prediction reliability may be reduced): "
            + " ".join(quality["warnings"])
        )

    # --- Verdict ---
    st.subheader("Analysis Result")
    st.progress(
        min(max(prob_malignant, 0.0), 1.0),
        text=f"Malignancy risk score (mel/bcc): {prob_malignant:.1%}",
    )

    if prob_malignant >= DEFAULT_THRESHOLD:
        st.error(
            f"**Elevated Malignancy Risk (score: {prob_malignant:.1%}, threshold {DEFAULT_THRESHOLD:.0%})** — "
            "features consistent with melanoma or basal cell carcinoma (mel/bcc) were detected. "
            "An in-person evaluation by a dermatologist is strongly recommended."
        )
    elif prob_malignant >= BORDERLINE_THRESHOLD:
        st.warning(
            f"**Borderline / Moderate Signal (score: {prob_malignant:.1%}, threshold {DEFAULT_THRESHOLD:.0%})** — "
            "below the high-risk threshold, but if the lesion changes in shape, color, or size, please consult a dermatologist."
        )
    else:
        st.success(
            f"**Low Risk (malignancy score: {prob_malignant:.1%}, threshold {DEFAULT_THRESHOLD:.0%})** — "
            "no high-risk features detected. Consult a dermatologist if you notice any changes in the lesion."
        )

    # --- Visualization ---
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Uploaded Image**")
        st.image(raw_img, use_container_width=True)
    with col2:
        st.markdown("**Model Attention Map**")
        st.image(visualization, use_container_width=True)
        st.caption(cam_caption)

st.markdown("---")
st.caption(
    "Disclaimer: SkinLesionAI is a research tool for preliminary dermoscopic screening. "
    "It does not replace an in-person consultation with a dermatologist and does not provide a medical diagnosis."
)
