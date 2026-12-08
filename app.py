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
    page_title="SkinLesionAI — Автоматический скрининг",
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
    """Проверяет, не сместился ли фокус тепловой карты на самые края кадра."""
    h, w = grayscale_cam.shape
    border = int(h * 0.12)
    center_region = grayscale_cam[border : h - border, border : w - border]
    return float(center_region.max()) < 0.45


def generate_smart_heatmap(
    model,
    input_tensor,
    prob_malignant: float,
) -> tuple[np.ndarray, str, str]:
    """Автоматически выбирает метод XAI и возвращает (heatmap, method_name, explanation)."""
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
                "Яркие области показывают участки, усилившие оценку риска злокачественности (LayerCAM).",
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
        "Показаны основные визуально значимые структуры снимка (EigenCAM — не привязана к классу; "
        "используется при низкой оценке риска или краевых артефактах).",
    )


try:
    model, device, calib = get_trained_model_and_calibration()
except FileNotFoundError as exc:
    st.error(f"Не удалось загрузить модель: {exc}")
    st.stop()

DEFAULT_THRESHOLD = float(calib["threshold"])
BORDERLINE_THRESHOLD = float(calib["borderline_threshold"])
TEMPERATURE = float(calib["temperature"])
USE_COLOR_CONSTANCY = bool(calib.get("use_color_constancy", False))

st.title("SkinLesionAI")
st.caption(
    "Загрузите дерматоскопическое фото образования кожи — система автоматически проверит качество снимка, "
    "очистит его от волос, оценит риск злокачественности (mel/bcc) и покажет зоны внимания модели."
)

uploaded_file = st.file_uploader(
    "Выберите изображение (JPG или PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    try:
        raw_img = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("Не удалось прочитать изображение. Проверьте, что загружен корректный файл JPG или PNG.")
        st.stop()

    with st.spinner("Анализируем изображение..."):
        raw_img_np = np.array(raw_img)
        quality = assess_image_quality(raw_img_np)

        # 1. Единая предобработка: обрезка виньетки/квадрат -> адаптивный DullRazor -> Shades of Gray -> 224x224
        prep = preprocess_lesion_image(
            raw_img_np,
            size=224,
            use_dullrazor=True,
            use_smart_crop=True,
            use_color_constancy=USE_COLOR_CONSTANCY,
        )
        processed_img = prep["processed_img"]
        input_tensor = val_transform(processed_img).unsqueeze(0).to(device)

        # 2. Предсказание (4x TTA + Temperature Scaling)
        prob_malignant = predict_proba(
            model=model,
            img_np=processed_img,
            device=device,
            transform_fn=val_transform,
            use_tta=USE_TTA,
            temperature=TEMPERATURE,
        )

        # 3. Тепловая карта XAI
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

    # Предупреждение о качестве снимка (если кадр нечёткий или тёмный)
    if not quality["is_good"]:
        st.info(
            "Внимание к качеству снимка (надёжность оценки может быть снижена): "
            + " ".join(quality["warnings"])
        )

    # --- Вердикт ---
    st.subheader("Результат анализа")
    st.progress(min(max(prob_malignant, 0.0), 1.0), text=f"Оценка риска злокачественности (mel/bcc): {prob_malignant:.1%}")

    if prob_malignant >= DEFAULT_THRESHOLD:
        st.error(
            f"**Повышенный риск злокачественного образования (оценка: {prob_malignant:.1%}, порог {DEFAULT_THRESHOLD:.0%})** — "
            "выявлены признаки, характерные для меланомы или базальноклеточной карциномы (mel/bcc). "
            "Рекомендуется очная консультация врача-дерматолога."
        )
    elif prob_malignant >= BORDERLINE_THRESHOLD:
        st.warning(
            f"**Пограничный / умеренный сигнал (оценка: {prob_malignant:.1%}, порог {DEFAULT_THRESHOLD:.0%})** — "
            "ниже порога срабатывания, но при изменении формы, цвета или размера образования стоит показать его врачу."
        )
    else:
        st.success(
            f"**Низкий риск (оценка злокачественности: {prob_malignant:.1%}, порог {DEFAULT_THRESHOLD:.0%})** — "
            "признаков высокого риска не обнаружено. При любых изменениях образования обратитесь к врачу."
        )

    # --- Визуализация ---
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Загруженное фото**")
        st.image(raw_img, use_container_width=True)
    with col2:
        st.markdown("**Зоны внимания нейросети**")
        st.image(visualization, use_container_width=True)
        st.caption(cam_caption)

st.markdown("---")
st.caption(
    "Дисклеймер: SkinLesionAI — исследовательский инструмент первичного дерматоскопического скрининга. "
    "Он не заменяет очную консультацию врача-дерматолога и не ставит медицинский диагноз."
)
