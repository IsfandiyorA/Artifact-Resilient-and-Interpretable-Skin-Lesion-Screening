import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedGroupKFold
from PIL import Image
import numpy as np
from src.preprocessing import dullrazor, shades_of_gray, smart_crop_square

# Map diagnostic classes to binary labels (0: Benign, 1: Malignant)
# Malignant lesions (mel, bcc) -> 1, others -> 0
LABEL_MAP = {
    "nv": 0,
    "bkl": 0,
    "df": 0,
    "vasc": 0,
    "akiec": 0,
    "mel": 1,
    "bcc": 1,
}


class HAM10000Dataset(Dataset):
    """
    Custom PyTorch Dataset for HAM10000 skin lesion images.
    Supports optional vignette/square cropping, DullRazor hair removal, Shades of Gray
    color constancy, and disk caching for fast multi-epoch training.
    """

    def __init__(
        self,
        df,
        img_dir,
        transform=None,
        use_dullrazor=True,
        use_smart_crop=False,
        use_color_constancy=False,
        cache_dir=None,
    ):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.use_dullrazor = use_dullrazor
        self.use_smart_crop = use_smart_crop
        self.use_color_constancy = use_color_constancy
        self.label_map = LABEL_MAP

        self.cache_subdir = None
        if cache_dir is not None:
            key = (
                f"crop{int(use_smart_crop)}"
                f"_dr{int(use_dullrazor)}"
                f"_sog{int(use_color_constancy)}"
            )
            self.cache_subdir = os.path.join(cache_dir, key)
            os.makedirs(self.cache_subdir, exist_ok=True)

    def __len__(self):
        return len(self.df)

    def _load_preprocessed(self, img_id: str) -> np.ndarray:
        if self.cache_subdir is not None:
            cache_path = os.path.join(self.cache_subdir, f"{img_id}.jpg")
            if os.path.exists(cache_path):
                return np.array(Image.open(cache_path).convert("RGB"))

        img_path = os.path.join(self.img_dir, f"{img_id}.jpg")
        image_np = np.array(Image.open(img_path).convert("RGB"))

        if self.use_smart_crop:
            image_np, _ = smart_crop_square(image_np, size=None)
        if self.use_dullrazor:
            image_np = dullrazor(image_np)
        if self.use_color_constancy:
            image_np = shades_of_gray(image_np)

        if self.cache_subdir is not None:
            cache_path = os.path.join(self.cache_subdir, f"{img_id}.jpg")
            tmp_path = f"{cache_path}.{os.getpid()}.tmp"
            try:
                Image.fromarray(image_np).save(tmp_path, format="JPEG", quality=95)
                os.replace(tmp_path, cache_path)
            except OSError:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        return image_np

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row["image_id"]
        image_np = self._load_preprocessed(img_id)

        if self.transform:
            image_tensor = self.transform(image_np)
        else:
            image_tensor = torch.tensor(image_np).permute(2, 0, 1).float() / 255.0

        label_str = row["dx"]
        label = self.label_map.get(label_str, 0)

        return image_tensor, torch.tensor(label, dtype=torch.long)


def get_data_splits(csv_path, test_size=0.15, val_size=0.15, random_state=42):
    """
    Splits metadata using StratifiedGroupKFold based on `lesion_id` to prevent data leakage
    while preserving the benign/malignant class ratio across train, val, and test splits.
    Returns: train_df, val_df, test_df
    """
    df = pd.read_csv(csv_path)
    targets = df["dx"].map(LABEL_MAP).fillna(0).astype(int)

    n_splits_test = max(2, int(round(1.0 / test_size)))
    sgkf_test = StratifiedGroupKFold(
        n_splits=n_splits_test, shuffle=True, random_state=random_state
    )
    train_val_idx, test_idx = next(sgkf_test.split(df, y=targets, groups=df["lesion_id"]))

    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    actual_test_ratio = len(test_df) / len(df)
    adjusted_val_size = val_size / max(1e-6, 1.0 - actual_test_ratio)
    n_splits_val = max(2, int(round(1.0 / adjusted_val_size)))

    train_val_targets = train_val_df["dx"].map(LABEL_MAP).fillna(0).astype(int)
    sgkf_val = StratifiedGroupKFold(
        n_splits=n_splits_val, shuffle=True, random_state=random_state
    )
    train_idx, val_idx = next(
        sgkf_val.split(train_val_df, y=train_val_targets, groups=train_val_df["lesion_id"])
    )

    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    return train_df, val_df, test_df
