import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_curve
from torchvision import models, transforms


class FocalLoss(nn.Module):
    """Focal Loss с поклассовым балансированием alpha для борьбы с дисбалансом."""

    def __init__(self, alpha=0.75, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)

        if isinstance(self.alpha, (float, int)):
            pos_weight = torch.as_tensor(self.alpha, device=inputs.device, dtype=inputs.dtype)
            neg_weight = torch.as_tensor(1.0 - self.alpha, device=inputs.device, dtype=inputs.dtype)
            alpha_t = torch.where(targets == 1, pos_weight, neg_weight)
        elif self.alpha is not None:
            alpha_tensor = torch.as_tensor(self.alpha, device=inputs.device, dtype=inputs.dtype)
            alpha_t = alpha_tensor[targets]
        else:
            alpha_t = 1.0

        focal_loss = alpha_t * ((1.0 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


def load_model(num_classes=2, pretrained=True):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def load_trained_model(model_path: str, device=None, num_classes: int = 2):
    """Безопасно загружает обученную модель без скачивания ImageNet-весов."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights file not found: {model_path}")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(num_classes=num_classes, pretrained=False).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, device


def fit_temperature_and_threshold(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> dict:
    """
    Подбирает Temperature Scaling (минимизация NLL на валидации) и оптимальные пороги
    (Youden's J и пограничный порог для высокой чувствительности).
    """
    logits = logits.detach().float().cpu()
    targets = targets.detach().long().cpu()

    log_temp = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.1, max=10.0)
        loss = F.cross_entropy(logits / temp, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(torch.exp(log_temp).clamp(min=0.1, max=10.0).item())

    probs = torch.softmax(logits / temperature, dim=1)[:, 1].numpy()
    targets_np = targets.numpy()

    fpr, tpr, thresholds = roc_curve(targets_np, probs)
    youden_idx = int(np.argmax(tpr - fpr))
    opt_threshold = float(np.clip(thresholds[youden_idx], 0.05, 0.95))

    valid_92 = np.where(tpr >= 0.92)[0]
    borderline = (
        float(np.clip(thresholds[int(valid_92[0])], 0.05, opt_threshold))
        if len(valid_92) > 0
        else round(opt_threshold * 0.7, 3)
    )

    return {
        "temperature": round(temperature, 4),
        "threshold": round(opt_threshold, 3),
        "borderline_threshold": round(min(borderline, opt_threshold * 0.85), 3),
        "val_sensitivity_at_threshold": round(float(tpr[youden_idx]), 4),
        "val_specificity_at_threshold": round(float(1.0 - fpr[youden_idx]), 4),
    }


def save_calibration(calibration_path: str, data: dict):
    os.makedirs(os.path.dirname(calibration_path), exist_ok=True)
    with open(calibration_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_calibration(calibration_path: str) -> dict:
    defaults = {
        "temperature": 1.0,
        "threshold": 0.38,
        "borderline_threshold": 0.25,
    }
    if not os.path.exists(calibration_path):
        return defaults
    try:
        with open(calibration_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        defaults.update(loaded)
    except (OSError, json.JSONDecodeError):
        pass
    return defaults


def predict_proba(
    model: nn.Module,
    img_np,
    device,
    transform_fn=None,
    use_tta: bool = True,
    temperature: float = 1.0,
) -> float:
    """
    Возвращает откалиброванную вероятность класса 1 (злокачественное образование).
    При `use_tta=True` усредняет предсказания по 4 детерминированным отражениям одним батчем.
    """
    if transform_fn is None:
        transform_fn = val_transform

    if use_tta:
        views = [
            img_np,
            img_np[:, ::-1, :].copy(),
            img_np[::-1, :, :].copy(),
            img_np[::-1, ::-1, :].copy(),
        ]
        batch = torch.stack([transform_fn(v) for v in views]).to(device)
    else:
        batch = transform_fn(img_np).unsqueeze(0).to(device)

    temp = max(0.05, float(temperature))
    with torch.no_grad():
        outputs = model(batch)
        probs = torch.softmax(outputs / temp, dim=1)[:, 1]
        return float(probs.mean().item())


# Усиленные аугментации для обучающего набора (устойчивость к разным дерматоскопам)
train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(45),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.10)),
])

# Валидационный трансформ (без искажений)
val_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# Алиас для совместимости
transform = val_transform
