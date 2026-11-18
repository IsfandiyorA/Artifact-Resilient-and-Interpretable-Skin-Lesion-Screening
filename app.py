import streamlit as st
from PIL import Image
import numpy as np
from src.utils import dull_razor
from src.model import load_model, predict_and_gradcam

# Page configuration
st.set_page_config(
    page_title="AI Skin Lesion Screening System",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 AI-Powered Skin Lesion Screening System")
st.write(
    "Upload a dermoscopic image for automated hair artifact removal, AI classification, and Grad-CAM visual explainability.")

# Sidebar settings for interactive display controls
st.sidebar.header("⚙️ Display Controls")
image_width = st.sidebar.slider(
    "Image Display Width (px)",
    min_value=200,
    max_value=800,
    value=400,
    step=50,
    help="Adjust the visual size of images dynamically"
)


# Cache models instance to prevent redundant loading
@st.cache_resource
def get_cached_model():
    return load_model()


model = get_cached_model()

uploaded_file = st.file_uploader("Choose a dermoscopic image (JPG / PNG)...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    # Step 1: Image Preprocessing Pipeline
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Original Image")
        st.image(image, width=image_width)

    with col2:
        st.subheader("2. Preprocessed Image (DullRazor)")
        processed_np = dull_razor(image_np)
        st.image(processed_np, width=image_width)

    st.divider()

    # Step 2: AI Inference & Visual Explainability
    if st.button("🚀 Run AI Analysis & Grad-CAM", type="primary"):
        with st.spinner("Analyzing image using EfficientNet-B0 backbone..."):
            pred_label, confidence, heatmap = predict_and_gradcam(processed_np, model)

        st.subheader("3. Diagnostic Results & Grad-CAM Explainability")
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.metric(label="Predicted Class", value=pred_label)
            st.metric(label="Model Confidence", value=f"{confidence:.2f}%")

            if pred_label == "Malignant":
                st.error(
                    "⚠️ High Risk: Features associated with malignancy detected. Immediate dermatological evaluation recommended.")
            else:
                st.success("✅ Low Risk: Lesion features classified as benign.")

        with res_col2:
            st.image(
                heatmap,
                caption="Grad-CAM Heatmap Overlay (red regions indicate key predictive features)",
                width=image_width
            )