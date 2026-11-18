import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.model import load_model, transform
from src.utils import dullrazor


def generate_gradcam(image_path: str, output_path: str = "gradcam_result.png"):
    base_dir = str(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    model_path = str(os.path.join(base_dir, "models", "best_efficientnet_dullrazor.pth"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Загрузка модели
    model = load_model().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Целевой слой EfficientNet-B0 (последний сверточный блок)
    target_layers = [model.features[-1]]

    # Загрузка и предобработка изображения
    raw_img = Image.open(image_path).convert('RGB')
    raw_img_np = np.array(raw_img)

    # Применение DullRazor
    cleaned_img = dullrazor(raw_img_np)

    # Подготовка тензора
    input_tensor = transform(cleaned_img).unsqueeze(0).to(device)

    # Генерация Grad-CAM
    cam = GradCAM(model=model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(1)]  # Класс 1 = Melanoma

    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]

    # Подготовка изображения для визуализации (нормализация 0..1)
    rgb_img_float = cv2.resize(cleaned_img, (224, 224)) / 255.0
    visualization = show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True)

    # Предсказание модели
    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.softmax(output, dim=1)[0, 1].item()

    # Отображение и сохранение
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(rgb_img_float)
    axes[0].set_title("Обработанное фото (DullRazor)")
    axes[0].axis('off')

    axes[1].imshow(visualization)
    axes[1].set_title(f"Grad-CAM (Меланома prob: {prob:.2%})")
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Тепловая карта сохранена в {output_path}")
    print(f"Вероятность меланомы: {prob:.4f}")


if __name__ == "__main__":
    # Выбираем существующее изображение из датасета
    test_image = os.path.join("data", "images", "ISIC_0024306.jpg")
    if os.path.exists(test_image):
        generate_gradcam(test_image)
    else:
        print(f"Файл {test_image} не найден. Проверьте путь к изображению.")