import argparse
import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from src.dataset import HAM10000Dataset, get_data_splits
from src.model import load_calibration, load_trained_model, val_transform


def predict_batch_probs(model, images, use_tta: bool = True, temperature: float = 1.0) -> torch.Tensor:
    """Предсказание откалиброванных вероятностей класса 1 для батча (с опциональным 4x TTA на GPU)."""
    temp = max(0.05, float(temperature))
    if not use_tta:
        return torch.softmax(model(images) / temp, dim=1)[:, 1]

    views = [
        images,
        torch.flip(images, dims=[3]),
        torch.flip(images, dims=[2]),
        torch.flip(images, dims=[2, 3]),
    ]
    probs_sum = torch.zeros(images.size(0), device=images.device)
    for view in views:
        probs_sum += torch.softmax(model(view) / temp, dim=1)[:, 1]
    return probs_sum / len(views)


def find_optimal_thresholds(targets: np.ndarray, probs: np.ndarray) -> dict:
    fpr, tpr, thresholds = roc_curve(targets, probs)

    youden_idx = int(np.argmax(tpr - fpr))
    youden_thresh = float(thresholds[youden_idx])

    valid_90 = np.where(tpr >= 0.90)[0]
    sens90_idx = int(valid_90[0]) if len(valid_90) > 0 else youden_idx
    sens90_thresh = float(thresholds[sens90_idx])

    return {
        "youden": (youden_thresh, float(tpr[youden_idx]), float(1.0 - fpr[youden_idx])),
        "sens90": (sens90_thresh, float(tpr[sens90_idx]), float(1.0 - fpr[sens90_idx])),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Оценка модели SkinLesionAI на тестовой выборке")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-tta", action="store_true", help="Отключить 4x TTA")
    parser.add_argument("--no-color-constancy", action="store_true")
    parser.add_argument("--model-path", type=str, default=None)
    return parser.parse_args()


def evaluate():
    args = parse_args()
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "data", "HAM10000_metadata.csv")
    img_dir = os.path.join(base_dir, "data", "images")
    cache_dir = os.path.join(base_dir, "data", "cache")
    model_path = args.model_path or os.path.join(base_dir, "models", "best_efficientnet_dullrazor.pth")
    calib_path = os.path.join(base_dir, "models", "calibration.json")
    calib = load_calibration(calib_path)
    use_tta = not args.no_tta
    use_color_constancy = bool(calib.get("use_color_constancy", False)) and not args.no_color_constancy
    temperature = calib["temperature"]
    cal_thresh = calib["threshold"]

    _, _, test_df = get_data_splits(csv_path)

    test_dataset = HAM10000Dataset(
        test_df,
        img_dir,
        transform=val_transform,
        use_dullrazor=True,
        use_smart_crop=True,
        use_color_constancy=use_color_constancy,
        cache_dir=cache_dir,
    )
    model, device = load_trained_model(model_path)

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    all_probs = []
    all_targets = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            probs = predict_batch_probs(model, images, use_tta=use_tta, temperature=temperature)
            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(labels.numpy())

    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)

    roc_auc = roc_auc_score(all_targets, all_probs)
    pr_auc = average_precision_score(all_targets, all_probs)
    opt = find_optimal_thresholds(all_targets, all_probs)

    print(
        f"\nРежим: {'TTA x4' if use_tta else 'Single'} | T={temperature} | "
        f"ShadesOfGray={use_color_constancy} | Устройство: {device}"
    )
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"PR-AUC Score:  {pr_auc:.4f}")
    print(
        f"Оптимальный порог (Youden's J): {opt['youden'][0]:.3f} "
        f"(Sens={opt['youden'][1]:.2%}, Spec={opt['youden'][2]:.2%})"
    )
    print(
        f"Порог для Recall >= 90%:        {opt['sens90'][0]:.3f} "
        f"(Sens={opt['sens90'][1]:.2%}, Spec={opt['sens90'][2]:.2%})"
    )

    for thresh in sorted({round(cal_thresh, 3), 0.50, round(opt["youden"][0], 3)}, reverse=True):
        preds = (all_probs >= thresh).astype(int)
        cm = confusion_matrix(all_targets, preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        print(f"\n================ ПОРОГ ВЕРОЯТНОСТИ: {thresh} ================")
        print(
            classification_report(
                all_targets,
                preds,
                target_names=["Benign", "Malignant (mel/bcc)"],
            )
        )
        print(f"Пропущено злокачественных (FN): {fn} из {fn + tp} | Найдено (TP): {tp}")
        print(f"Sensitivity: {tp / max(1, tp + fn):.2%} | Specificity: {tn / max(1, tn + fp):.2%}")


if __name__ == "__main__":
    evaluate()
