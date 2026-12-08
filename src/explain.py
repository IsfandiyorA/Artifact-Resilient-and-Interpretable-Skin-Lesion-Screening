import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.dataset import get_data_splits
from src.model import load_trained_model, val_transform
from src.preprocessing import preprocess_lesion_image


def generate_gradcam(
    image_path: str,
    output_path: str = "gradcam_result.png",
    model=None,
    device=None,
):
    base_dir = str(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    model_path = str(os.path.join(base_dir, "models", "best_efficientnet_dullrazor.pth"))

    if model is None:
        model, device = load_trained_model(model_path, device=device)
    elif device is None:
        device = next(model.parameters()).device

    # Последний MBConv-блок EfficientNet-B0 для более точной локализации
    target_layers = [model.features[-2]]

    # Загрузка и единая предобработка изображения
    raw_img = Image.open(image_path).convert("RGB")
    raw_img_np = np.array(raw_img)
    prep = preprocess_lesion_image(raw_img_np, size=224, use_dullrazor=True, use_smart_crop=True)
    processed_img = prep["processed_img"]

    # Подготовка тензора
    input_tensor = val_transform(processed_img).unsqueeze(0).to(device)

    # Генерация Grad-CAM++
    with GradCAMPlusPlus(model=model, target_layers=target_layers) as cam:
        targets = [ClassifierOutputTarget(1)]  # Класс 1 = Malignant
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]

    # Наложение тепловой карты (нормализация 0..1 в float32)
    rgb_img_float = (processed_img / 255.0).astype(np.float32)
    visualization = show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)

    # Предсказание модели
    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.softmax(output, dim=1)[0, 1].item()

    # Сохранение результата
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(rgb_img_float)
    axes[0].set_title("Обработанное фото (DullRazor)")
    axes[0].axis("off")

    axes[1].imshow(visualization)
    axes[1].set_title(f"Grad-CAM++ (Меланома prob: {prob:.2%})")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Тепловая карта сохранена в {output_path}")
    print(f"Вероятность меланомы: {prob:.4f}")


if __name__ == "__main__":
    base_dir = str(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    csv_path = os.path.join(base_dir, "data", "HAM10000_metadata.csv")
    model_path = os.path.join(base_dir, "models", "best_efficientnet_dullrazor.pth")

    _, _, test_df = get_data_splits(csv_path)

    model, device = load_trained_model(model_path)

    # Поиск реальной меланомы из теста с уверенностью >= 70%
    mel_df = test_df[test_df["dx"] == "mel"]
    found = False

    for _, row in mel_df.iterrows():
        img_path = os.path.join(base_dir, "data", "images", f"{row['image_id']}.jpg")
        if not os.path.exists(img_path):
            continue

        raw_np = np.array(Image.open(img_path).convert("RGB"))
        processed = preprocess_lesion_image(raw_np, size=224)["processed_img"]
        tensor = val_transform(processed).unsqueeze(0).to(device)

        with torch.no_grad():
            prob = torch.softmax(model(tensor), dim=1)[0, 1].item()

        if prob >= 0.70:
            print(f"Найдена уверенная меланома: {row['image_id']} (prob={prob:.2%})")
            generate_gradcam(
                img_path,
                output_path="gradcam_melanoma_confident.png",
                model=model,
                device=device,
            )
            found = True
            break

    if not found:
        print("Меланома с вероятностью >= 70% не найдена. Снизьте порог поиска (например, до 0.60).")