import argparse
import os
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from src.model import load_calibration, load_trained_model, predict_proba, val_transform
from src.preprocessing import preprocess_lesion_image

PH2_CLASS_NAMES = {
    0: "Common Nevus",
    1: "Atypical Nevus",
    2: "Melanoma",
}


def parse_ph2_metadata(txt_path: str) -> pd.DataFrame:
    """Парсит официальную таблицу PH2_dataset.txt -> DataFrame(image_id, clinical_dx, label)."""
    rows = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("||") or "Name" in line:
                continue
            raw_parts = [p.strip() for p in line.split("||")]
            if len(raw_parts) < 4:
                continue
            image_id = raw_parts[1]
            clinical_str = raw_parts[3]
            if not image_id.startswith("IMD") or not clinical_str.isdigit():
                continue
            clinical_dx = int(clinical_str)
            rows.append(
                {
                    "image_id": image_id,
                    "clinical_dx": clinical_dx,
                    "class_name": PH2_CLASS_NAMES.get(clinical_dx, str(clinical_dx)),
                    "label": 1 if clinical_dx == 2 else 0,
                }
            )
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Внешняя валидация SkinLesionAI на датасете PH2")
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--no-color-constancy", action="store_true")
    return parser.parse_args()


def evaluate_ph2():
    args = parse_args()
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ph2_dir = os.path.join(base_dir, "data", "ph2")
    txt_path = os.path.join(ph2_dir, "PH2_dataset.txt")
    img_dir = os.path.join(ph2_dir, "images")
    model_path = args.model_path or os.path.join(base_dir, "models", "best_efficientnet_dullrazor.pth")
    calib_path = os.path.join(base_dir, "models", "calibration.json")
    calib = load_calibration(calib_path)

    use_tta = not args.no_tta
    use_color_constancy = bool(calib.get("use_color_constancy", False)) and not args.no_color_constancy
    temperature = calib["temperature"]
    cal_thresh = calib["threshold"]

    df = parse_ph2_metadata(txt_path)
    model, device = load_trained_model(model_path)

    probs = []
    targets = []
    clinical_dxs = []

    for _, row in df.iterrows():
        img_path = os.path.join(img_dir, f"{row['image_id']}.bmp")
        if not os.path.exists(img_path):
            continue
        raw_np = np.array(Image.open(img_path).convert("RGB"))
        processed = preprocess_lesion_image(
            raw_np,
            size=224,
            use_dullrazor=True,
            use_smart_crop=True,
            use_color_constancy=use_color_constancy,
        )["processed_img"]
        prob = predict_proba(
            model,
            processed,
            device=device,
            transform_fn=val_transform,
            use_tta=use_tta,
            temperature=temperature,
        )
        probs.append(prob)
        targets.append(int(row["label"]))
        clinical_dxs.append(int(row["clinical_dx"]))

    probs = np.array(probs)
    targets = np.array(targets)
    clinical_dxs = np.array(clinical_dxs)

    roc_auc = roc_auc_score(targets, probs)
    pr_auc = average_precision_score(targets, probs)
    fpr, tpr, thresholds = roc_curve(targets, probs)
    youden_idx = int(np.argmax(tpr - fpr))
    youden_thresh = float(thresholds[youden_idx])

    print(f"\n=== ВНЕШНЯЯ ВАЛИДАЦИЯ НА PH2 ({len(targets)} снимков) ===")
    print(
        f"Модель: {os.path.basename(model_path)} | Режим: {'TTA x4' if use_tta else 'Single'} | "
        f"T={temperature} | ShadesOfGray={use_color_constancy} | Устройство: {device}"
    )
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"PR-AUC Score:  {pr_auc:.4f}")
    print(
        f"Оптимальный порог на PH2 (Youden's J): {youden_thresh:.3f} "
        f"(Sens={tpr[youden_idx]:.2%}, Spec={1.0 - fpr[youden_idx]:.2%})"
    )

    print(f"\n--- Разбивка по клиническим группам PH2 (порог calibration.json = {cal_thresh:.3f}) ---")
    for dx_code, name in PH2_CLASS_NAMES.items():
        mask = clinical_dxs == dx_code
        grp_probs = probs[mask]
        flagged = int((grp_probs >= cal_thresh).sum())
        print(
            f"  {name:<15} (n={mask.sum():>2}): средняя оценка={grp_probs.mean():.1%}, "
            f"сработал риск (>={cal_thresh:.0%}): {flagged}/{mask.sum()} ({flagged / max(1, mask.sum()):.1%})"
        )

    for thresh in sorted({round(cal_thresh, 3), 0.50, round(youden_thresh, 3)}, reverse=True):
        preds = (probs >= thresh).astype(int)
        cm = confusion_matrix(targets, preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        print(f"\n================ ПОРОГ ВЕРОЯТНОСТИ: {thresh} ================")
        print(classification_report(targets, preds, target_names=["Benign (Nevus)", "Melanoma"]))
        print(f"Пропущено меланом (FN): {fn} из {fn + tp} | Найдено (TP): {tp}")
        print(f"Sensitivity: {tp / max(1, tp + fn):.2%} | Specificity: {tn / max(1, tn + fp):.2%}")


if __name__ == "__main__":
    evaluate_ph2()
