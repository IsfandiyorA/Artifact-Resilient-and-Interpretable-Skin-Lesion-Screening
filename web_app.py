import base64
import io
import os
import threading
from contextlib import asynccontextmanager

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pytorch_grad_cam import EigenCAM, LayerCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.model import load_calibration, load_trained_model, predict_proba, val_transform
from src.preprocessing import assess_image_quality, preprocess_lesion_image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, "web")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_efficientnet_dullrazor.pth")
CALIB_PATH = os.path.join(BASE_DIR, "models", "calibration.json")

USE_TTA = True
CAM_OPACITY = 0.50
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

_state = {
    "model": None,
    "device": None,
    "calib": None,
}
_infer_lock = threading.Lock()


def _np_rgb_to_data_url(img_np: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_np).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _pil_to_data_url(pil_img: Image.Image, max_side: int = 900) -> str:
    img = pil_img.copy()
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _is_border_artifact(grayscale_cam: np.ndarray) -> bool:
    h, w = grayscale_cam.shape
    border = int(h * 0.12)
    center_region = grayscale_cam[border : h - border, border : w - border]
    return float(center_region.max()) < 0.45


def _generate_smart_heatmap(
    model,
    input_tensor,
    prob_malignant: float,
    threshold: float,
) -> tuple[np.ndarray, str, str]:
    target_layers = [model.features[-2]]

    if prob_malignant >= threshold:
        with LayerCAM(model=model, target_layers=target_layers) as cam:
            heatmap = cam(
                input_tensor=input_tensor,
                targets=[ClassifierOutputTarget(1)],
                eigen_smooth=True,
            )[0, :]
        if not _is_border_artifact(heatmap):
            return (
                heatmap,
                "LayerCAM",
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
        "EigenCAM",
        "Shows the primary visually salient structures in the image (EigenCAM — class-agnostic map "
        "used for low-risk predictions or border artifacts).",
    )


def _heatmap_to_colored_rgb(grayscale_cam: np.ndarray) -> np.ndarray:
    heatmap_uint8 = np.uint8(np.clip(grayscale_cam, 0.0, 1.0) * 255)
    colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    model, device = load_trained_model(MODEL_PATH)
    calib = load_calibration(CALIB_PATH)
    _state["model"] = model
    _state["device"] = device
    _state["calib"] = calib
    yield


app = FastAPI(title="SkinLesionAI", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(os.path.join(WEB_DIR, "index.html"))


@app.get("/api/health")
async def health():
    device = _state["device"]
    calib = _state["calib"] or {}
    return {
        "status": "ok" if _state["model"] is not None else "loading",
        "device": str(device) if device is not None else "unknown",
        "threshold": float(calib.get("threshold", 0.286)),
        "borderline_threshold": float(calib.get("borderline_threshold", 0.186)),
    }


@app.post("/api/analyze")
async def analyze_lesion(file: UploadFile = File(...)):
    if _state["model"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 20 MB limit.")

    try:
        raw_img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Could not read the image. Please upload a valid JPG, PNG, or BMP file.",
        )

    raw_img_np = np.array(raw_img)
    quality = assess_image_quality(raw_img_np)

    calib = _state["calib"]
    threshold = float(calib["threshold"])
    borderline_threshold = float(calib["borderline_threshold"])
    temperature = float(calib["temperature"])
    use_color_constancy = bool(calib.get("use_color_constancy", False))

    prep = preprocess_lesion_image(
        raw_img_np,
        size=224,
        use_dullrazor=True,
        use_smart_crop=True,
        use_color_constancy=use_color_constancy,
    )
    processed_img = prep["processed_img"]

    model = _state["model"]
    device = _state["device"]

    with _infer_lock:
        input_tensor = val_transform(processed_img).unsqueeze(0).to(device)
        prob_malignant = predict_proba(
            model=model,
            img_np=processed_img,
            device=device,
            transform_fn=val_transform,
            use_tta=USE_TTA,
            temperature=temperature,
        )
        grayscale_cam, cam_method, cam_caption = _generate_smart_heatmap(
            model, input_tensor, prob_malignant, threshold
        )

    rgb_img_float = (processed_img / 255.0).astype(np.float32)
    overlay_img = show_cam_on_image(
        rgb_img_float,
        grayscale_cam,
        use_rgb=True,
        image_weight=1.0 - CAM_OPACITY,
    )
    heatmap_rgb = _heatmap_to_colored_rgb(grayscale_cam)

    # Upscale 224x224 outputs cleanly for sharp interactive viewing
    display_size = (512, 512)
    processed_display = cv2.resize(processed_img, display_size, interpolation=cv2.INTER_CUBIC)
    overlay_display = cv2.resize(overlay_img, display_size, interpolation=cv2.INTER_CUBIC)
    heatmap_display = cv2.resize(heatmap_rgb, display_size, interpolation=cv2.INTER_CUBIC)

    if prob_malignant >= threshold:
        risk_level = "high"
        verdict_title = "Elevated Malignancy Risk"
        verdict_message = (
            "Features consistent with melanoma or basal cell carcinoma (mel/bcc) were detected. "
            "An in-person evaluation by a dermatologist is strongly recommended."
        )
    elif prob_malignant >= borderline_threshold:
        risk_level = "borderline"
        verdict_title = "Borderline / Moderate Signal"
        verdict_message = (
            "Below the high-risk threshold, but if the lesion changes in shape, color, or size, "
            "please consult a dermatologist."
        )
    else:
        risk_level = "low"
        verdict_title = "Low Risk"
        verdict_message = (
            "No high-risk features detected. Consult a dermatologist if you notice any changes "
            "in the lesion."
        )

    return {
        "probability": round(prob_malignant, 4),
        "risk_level": risk_level,
        "threshold": threshold,
        "borderline_threshold": borderline_threshold,
        "verdict_title": verdict_title,
        "verdict_message": verdict_message,
        "quality": {
            "is_good": bool(quality["is_good"]),
            "warnings": list(quality["warnings"]),
        },
        "cam_method": cam_method,
        "cam_caption": cam_caption,
        "images": {
            "original": _pil_to_data_url(raw_img),
            "processed": _np_rgb_to_data_url(processed_display),
            "overlay": _np_rgb_to_data_url(overlay_display),
            "heatmap": _np_rgb_to_data_url(heatmap_display),
        },
    }


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("web_app:app", host=host, port=port, reload=False)
