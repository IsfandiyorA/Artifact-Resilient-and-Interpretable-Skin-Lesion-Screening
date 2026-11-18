import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from src.dataset import HAM10000Dataset, get_data_splits
from src.model import load_model, transform

def evaluate():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "data", "HAM10000_metadata.csv")
    img_dir = os.path.join(base_dir, "data", "images")
    model_path = os.path.join(base_dir, "models", "best_efficientnet_dullrazor.pth")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используемое устройство: {device}")

    # Загрузка отложенной тестовой выборки
    _, _, test_df = get_data_splits(csv_path)
    print(f"Размер тестовой выборки: {len(test_df)}")

    test_dataset = HAM10000Dataset(test_df, img_dir, transform=transform, use_dullrazor=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

    # Загрузка чекпоинта
    model = load_model().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_preds = []
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(labels.numpy())

    print("\n================ МЕТРИКИ НА ТЕСТОВОМ НАБОРЕ ================")
    print(classification_report(all_targets, all_preds, target_names=['Benign (Доброкачественное)', 'Melanoma (Меланома)']))

    auc = roc_auc_score(all_targets, all_probs)
    print(f"ROC-AUC Score: {auc:.4f}")

    # Матрица ошибок
    cm = confusion_matrix(all_targets, all_preds)
    print("\nМатрица ошибок (Confusion Matrix):")
    print(f"True Negatives (Доброкачественные определены верно): {cm[0][0]}")
    print(f"False Positives (Доброкачественные ошибочно названы меланомой): {cm[0][1]}")
    print(f"False Negatives (Меланомы пропущены!): {cm[1][0]}")
    print(f"True Positives (Меланомы определены верно): {cm[1][1]}")

if __name__ == "__main__":
    evaluate()