import argparse
import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from src.dataset import HAM10000Dataset, get_data_splits
from src.model import (
    FocalLoss,
    fit_temperature_and_threshold,
    load_model,
    save_calibration,
    train_transform,
    val_transform,
)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(model, dataloader, criterion, optimizer, device, scaler=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    use_amp = scaler is not None and device.type == "cuda"

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_logits = []
    all_targets = []
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            all_logits.append(outputs.float().cpu())
            all_targets.append(labels.cpu())

    logits_tensor = torch.cat(all_logits, dim=0)
    targets_tensor = torch.cat(all_targets, dim=0)

    all_probs = torch.softmax(logits_tensor, dim=1)[:, 1].numpy()
    all_targets_np = targets_tensor.numpy()
    preds = (all_probs >= 0.50).astype(int)

    val_loss = running_loss / len(all_targets_np)
    val_acc = float((preds == all_targets_np).mean())
    val_auc = (
        float(roc_auc_score(all_targets_np, all_probs))
        if len(np.unique(all_targets_np)) > 1
        else 0.0
    )
    val_pr_auc = (
        float(average_precision_score(all_targets_np, all_probs))
        if len(np.unique(all_targets_np)) > 1
        else 0.0
    )

    cm = confusion_matrix(all_targets_np, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)

    return {
        "loss": val_loss,
        "acc": val_acc,
        "roc_auc": val_auc,
        "pr_auc": val_pr_auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "logits": logits_tensor,
        "targets": targets_tensor,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение EfficientNet-B0 для SkinLesionAI")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (эпохи)")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-dullrazor", action="store_true")
    parser.add_argument("--use-color-constancy", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "data", "HAM10000_metadata.csv")
    img_dir = os.path.join(base_dir, "data", "images")
    cache_dir = None if args.no_cache else os.path.join(base_dir, "data", "cache")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_dullrazor = not args.no_dullrazor
    use_color_constancy = args.use_color_constancy
    print(
        f"Устройство: {device} | seed={args.seed} | DullRazor={use_dullrazor} | "
        f"ShadesOfGray={use_color_constancy} | Cache={'on' if cache_dir else 'off'}",
        flush=True,
    )

    train_df, val_df, test_df = get_data_splits(csv_path, random_state=args.seed)
    print(f"Split (StratifiedGroupKFold): Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}", flush=True)

    train_dataset = HAM10000Dataset(
        train_df,
        img_dir,
        transform=train_transform,
        use_dullrazor=use_dullrazor,
        use_smart_crop=False,
        use_color_constancy=use_color_constancy,
        cache_dir=cache_dir,
    )
    val_dataset = HAM10000Dataset(
        val_df,
        img_dir,
        transform=val_transform,
        use_dullrazor=use_dullrazor,
        use_smart_crop=True,
        use_color_constancy=use_color_constancy,
        cache_dir=cache_dir,
    )

    pin_memory = device.type == "cuda"
    persistent_workers = args.num_workers > 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    model = load_model().to(device)
    criterion = FocalLoss(alpha=args.alpha, gamma=args.gamma)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    best_val_auc = -1.0
    best_val_logits = None
    best_val_targets = None
    epochs_no_improve = 0
    save_path = os.path.join(models_dir, "best_efficientnet_dullrazor.pth")
    calib_path = os.path.join(models_dir, "calibration.json")

    print("\nНачало обучения EfficientNet-B0 (Shades of Gray + CosineLR + AMP + Focal Loss)...", flush=True)
    for epoch in range(args.epochs):
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler=scaler)
        val_metrics = validate_epoch(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f"Epoch [{epoch + 1}/{args.epochs}] (lr={current_lr:.2e}) | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f}, ROC-AUC: {val_metrics['roc_auc']:.4f}, "
            f"PR-AUC: {val_metrics['pr_auc']:.4f}, "
            f"Sens: {val_metrics['sensitivity']:.2%}, Spec: {val_metrics['specificity']:.2%}",
            flush=True,
        )

        if val_metrics["roc_auc"] > best_val_auc:
            best_val_auc = val_metrics["roc_auc"]
            best_val_logits = val_metrics["logits"]
            best_val_targets = val_metrics["targets"]
            epochs_no_improve = 0
            torch.save(model.state_dict(), save_path)
            print(f"  --> Сохранена лучшая модель (ROC-AUC={best_val_auc:.4f}) в {save_path}", flush=True)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"\nEarly Stopping: ROC-AUC не улучшался {args.patience} эпох подряд.", flush=True)
                break

    # Автоматическая калибровка Temperature Scaling на лучшем чекпоинте (val_df)
    if best_val_logits is not None and best_val_targets is not None:
        calib = fit_temperature_and_threshold(best_val_logits, best_val_targets)
        calib["val_roc_auc"] = round(best_val_auc, 4)
        calib["use_color_constancy"] = use_color_constancy
        save_calibration(calib_path, calib)
        print(
            f"\nКалибровка сохранена в {calib_path}: "
            f"T={calib['temperature']}, threshold={calib['threshold']}, "
            f"borderline={calib['borderline_threshold']}",
            flush=True,
        )

    print(f"\nОбучение завершено! Лучший Val ROC-AUC: {best_val_auc:.4f}", flush=True)


if __name__ == "__main__":
    main()
