import cv2
import numpy as np


def shades_of_gray(img: np.ndarray, power: int = 6) -> np.ndarray:
    """
    Цветовая константность Shades of Gray (Minkowski norm).
    Выравнивает баланс белого между разными дерматоскопами и клиниками
    (снижает domain shift между HAM10000, PH2 и др.).
    """
    img_f = img.astype(np.float32)
    img_p = np.power(img_f, power)
    rgb_vec = np.power(np.mean(img_p, axis=(0, 1)), 1.0 / power)
    rgb_norm = float(np.sqrt(np.sum(np.power(rgb_vec, 2.0))))
    if rgb_norm < 1e-6:
        return img

    rgb_vec = rgb_vec / rgb_norm
    scale = (1.0 / np.sqrt(3.0)) / np.maximum(rgb_vec, 1e-6)
    balanced = img_f * scale
    return np.clip(balanced, 0, 255).astype(np.uint8)


def dullrazor(img: np.ndarray, max_dim: int = 640) -> np.ndarray:
    """
    Морфологический алгоритм удаления волос (DullRazor) с адаптивным размером ядра.
    Если изображение слишком большое (например, 4K со смартфона), предварительно
    масштабирует его до `max_dim`, чтобы ядро соответствовало толщине волос и
    не тормозило `cv2.inpaint`.
    """
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest > max_dim:
        scale = max_dim / longest
        img = cv2.resize(
            img,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = img.shape[:2]

    # Масштабируем ядро пропорционально размеру (для 450px HAM10000 -> 9x9)
    kernel_size = int(round(min(h, w) * 0.02))
    kernel_size = max(5, min(15, kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)

    inpaint_radius = max(1, kernel_size // 7)
    return cv2.inpaint(img, mask, inpaintRadius=inpaint_radius, flags=cv2.INPAINT_TELEA)


def assess_image_quality(img_np: np.ndarray, ref_size: int = 512) -> dict:
    """
    Автоматически проверяет резкость и яркость снимка.
    Метрики считаются на приведённом к `ref_size` изображении, чтобы оценка
    резкости (дисперсия Лапласиана) не зависела от разрешения камеры.
    """
    h, w = img_np.shape[:2]
    longest = max(h, w)
    if longest != ref_size:
        scale = ref_size / longest
        eval_img = cv2.resize(
            img_np,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
        )
    else:
        eval_img = img_np

    gray = cv2.cvtColor(eval_img, cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())

    warnings = []
    if sharpness < 40.0:
        warnings.append("Снимок размытый — детали текстуры кожи могут быть потеряны.")
    if brightness < 35.0:
        warnings.append("Снимок слишком тёмный — плохое освещение может исказить оценку.")
    elif brightness > 235.0:
        warnings.append("Снимок пересвечен — возможна засветка области поражения.")

    return {
        "sharpness": sharpness,
        "brightness": brightness,
        "is_good": len(warnings) == 0,
        "warnings": warnings,
    }


def has_dark_vignette(img_np: np.ndarray) -> bool:
    """Автоматически определяет, есть ли на фото тёмные углы дерматоскопа."""
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    patch_h, patch_w = max(10, int(h * 0.08)), max(10, int(w * 0.08))

    corners = [
        gray[:patch_h, :patch_w],
        gray[:patch_h, -patch_w:],
        gray[-patch_h:, :patch_w],
        gray[-patch_h:, -patch_w:],
    ]
    corner_mean = float(np.mean([c.mean() for c in corners]))
    center_mean = float(gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].mean())

    return corner_mean < 60 or corner_mean < (center_mean * 0.55)


def smart_crop_square(
    img_np: np.ndarray,
    size: int | None = 224,
) -> tuple[np.ndarray, bool]:
    """
    Обрезает рамку тёмной виньетки (если обнаружена), вырезает центральный квадрат
    без искажения пропорций и при необходимости масштабирует до `(size, size)`.
    """
    vignette_detected = has_dark_vignette(img_np)
    h, w = img_np.shape[:2]

    if vignette_detected:
        crop_h, crop_w = int(h * 0.10), int(w * 0.10)
        img_np = img_np[crop_h : h - crop_h, crop_w : w - crop_w]

    ch, cw = img_np.shape[:2]
    min_dim = min(ch, cw)
    start_y = (ch - min_dim) // 2
    start_x = (cw - min_dim) // 2
    square = img_np[start_y : start_y + min_dim, start_x : start_x + min_dim]

    if size is not None:
        interp = cv2.INTER_AREA if min_dim >= size else cv2.INTER_LINEAR
        square = cv2.resize(square, (size, size), interpolation=interp)

    return square, vignette_detected


def preprocess_lesion_image(
    img_np: np.ndarray,
    size: int = 224,
    use_dullrazor: bool = True,
    use_smart_crop: bool = True,
    use_color_constancy: bool = False,
) -> dict:
    """
    Единый пайплайн предобработки для валидации, теста, XAI и веб-приложения:
    1. Обрезка виньетки и центральный квадрат (без искажения пропорций)
    2. Адаптивный DullRazor (удаление волос)
    3. Цветовая нормализация Shades of Gray
    4. Масштабирование к `size x size`
    """
    if use_smart_crop:
        cropped, vignette_cropped = smart_crop_square(img_np, size=None)
    else:
        cropped = img_np
        vignette_cropped = False

    cleaned = dullrazor(cropped) if use_dullrazor else cropped
    normalized = shades_of_gray(cleaned) if use_color_constancy else cleaned

    if size is not None:
        ch, cw = normalized.shape[:2]
        interp = cv2.INTER_AREA if min(ch, cw) >= size else cv2.INTER_LINEAR
        processed = cv2.resize(normalized, (size, size), interpolation=interp)
    else:
        processed = normalized

    return {
        "cropped_img": cropped,
        "cleaned_img": cleaned,
        "processed_img": processed,
        "vignette_cropped": vignette_cropped,
    }
