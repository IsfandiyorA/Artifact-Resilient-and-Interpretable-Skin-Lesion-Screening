import os
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch

from src.dataset import LABEL_MAP, get_data_splits
from src.model import (
    FocalLoss,
    fit_temperature_and_threshold,
    load_calibration,
    load_model,
    load_trained_model,
    predict_proba,
    save_calibration,
)
from src.preprocessing import (
    assess_image_quality,
    dullrazor,
    has_dark_vignette,
    preprocess_lesion_image,
    shades_of_gray,
    smart_crop_square,
)


class TestFocalLossAndModel(unittest.TestCase):
    def test_focal_loss_scalar_alpha_weights_classes(self):
        criterion = FocalLoss(alpha=0.75, gamma=2.0)
        logits = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
        loss_neg = criterion(logits[:1], torch.tensor([0])).item()
        loss_pos = criterion(logits[1:], torch.tensor([1])).item()
        self.assertAlmostEqual(loss_pos / loss_neg, 3.0, places=5)

    def test_focal_loss_sequence_alpha(self):
        criterion = FocalLoss(alpha=[0.2, 0.8], gamma=2.0)
        logits = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
        loss_neg = criterion(logits[:1], torch.tensor([0])).item()
        loss_pos = criterion(logits[1:], torch.tensor([1])).item()
        self.assertAlmostEqual(loss_pos / loss_neg, 4.0, places=5)

    def test_load_model_and_predict_proba(self):
        model = load_model(num_classes=2, pretrained=False).eval()
        device = torch.device("cpu")
        img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

        p_single = predict_proba(model, img, device=device, use_tta=False)
        p_tta = predict_proba(model, img, device=device, use_tta=True)

        self.assertGreaterEqual(p_single, 0.0)
        self.assertLessEqual(p_single, 1.0)
        self.assertGreaterEqual(p_tta, 0.0)
        self.assertLessEqual(p_tta, 1.0)

    def test_load_trained_model_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_trained_model("models/nonexistent_checkpoint.pth")


class TestPreprocessing(unittest.TestCase):
    def test_vignette_detection_and_smart_crop(self):
        img = np.full((450, 600, 3), 180, dtype=np.uint8)
        img[:50, :50] = 5
        img[:50, -50:] = 5
        img[-50:, :50] = 5
        img[-50:, -50:] = 5

        self.assertTrue(has_dark_vignette(img))
        cropped, detected = smart_crop_square(img, size=224)
        self.assertTrue(detected)
        self.assertEqual(cropped.shape, (224, 224, 3))

    def test_dullrazor_downscales_large_images(self):
        img_large = np.full((1200, 1600, 3), 160, dtype=np.uint8)
        cleaned = dullrazor(img_large, max_dim=640)
        self.assertLessEqual(max(cleaned.shape[:2]), 640)
        self.assertEqual(cleaned.shape[2], 3)

    def test_preprocess_lesion_image_output_contract(self):
        img = np.random.randint(60, 200, (450, 600, 3), dtype=np.uint8)
        res = preprocess_lesion_image(img, size=224, use_dullrazor=True, use_smart_crop=True)
        self.assertEqual(res["processed_img"].shape, (224, 224, 3))
        self.assertIsInstance(res["vignette_cropped"], bool)

    def test_assess_image_quality_dark_warning(self):
        dark_img = np.full((300, 400, 3), 10, dtype=np.uint8)
        quality = assess_image_quality(dark_img)
        self.assertFalse(quality["is_good"])
        self.assertTrue(len(quality["warnings"]) >= 1)

    def test_shades_of_gray_preserves_neutral_and_balances_cast(self):
        neutral = np.full((64, 64, 3), 128, dtype=np.uint8)
        out_neutral = shades_of_gray(neutral)
        self.assertTrue(np.allclose(out_neutral, neutral, atol=1))

        warm = np.zeros((64, 64, 3), dtype=np.uint8)
        warm[:, :, 0] = 180
        warm[:, :, 1] = 120
        warm[:, :, 2] = 60
        out_warm = shades_of_gray(warm)
        # После выравнивания каналы должны быть близки друг к другу
        self.assertLess(abs(int(out_warm[:, :, 0].mean()) - int(out_warm[:, :, 2].mean())), 5)

    def test_temperature_calibration_and_persistence(self):
        logits = torch.tensor([[2.0, -2.0], [1.5, -1.5], [-2.0, 2.0], [-1.2, 1.2]])
        targets = torch.tensor([0, 0, 1, 1])
        calib = fit_temperature_and_threshold(logits, targets)
        self.assertGreater(calib["temperature"], 0.0)
        self.assertGreaterEqual(calib["threshold"], 0.05)
        self.assertLessEqual(calib["threshold"], 0.95)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "calibration.json")
            save_calibration(path, calib)
            loaded = load_calibration(path)
            self.assertAlmostEqual(loaded["temperature"], calib["temperature"], places=4)
            self.assertAlmostEqual(loaded["threshold"], calib["threshold"], places=3)


class TestDataSplits(unittest.TestCase):
    def test_stratified_group_split_no_leakage(self):
        rows = []
        # 100 уникальных lesion_id, по 2 снимка на каждое образование, ~20% злокачественных
        for lesion_idx in range(100):
            dx = "mel" if lesion_idx % 5 == 0 else "nv"
            for dup in range(2):
                rows.append(
                    {
                        "lesion_id": f"HAM_{lesion_idx:04d}",
                        "image_id": f"ISIC_{lesion_idx:04d}_{dup}",
                        "dx": dx,
                    }
                )

        df = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "meta.csv")
            df.to_csv(csv_path, index=False)
            train_df, val_df, test_df = get_data_splits(csv_path, random_state=42)

        train_lesions = set(train_df["lesion_id"])
        val_lesions = set(val_df["lesion_id"])
        test_lesions = set(test_df["lesion_id"])

        self.assertTrue(train_lesions.isdisjoint(val_lesions))
        self.assertTrue(train_lesions.isdisjoint(test_lesions))
        self.assertTrue(val_lesions.isdisjoint(test_lesions))

        # Доля злокачественных во всех сплитах близка к 0.20
        for split_df in (train_df, val_df, test_df):
            ratio = split_df["dx"].map(LABEL_MAP).mean()
            self.assertGreater(ratio, 0.10)
            self.assertLess(ratio, 0.30)


if __name__ == "__main__":
    unittest.main()
