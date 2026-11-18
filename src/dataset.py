import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from PIL import Image
import numpy as np
from src.utils import dull_razor


class HAM10000Dataset(Dataset):
    """
    Custom PyTorch Dataset for HAM10000 skin lesion images.
    Applies optional DullRazor preprocessing and PyTorch transforms.
    """

    def __init__(self, df, img_dir, transform=None, use_dullrazor=True):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.use_dullrazor = use_dullrazor

        # Map diagnostic classes to binary labels (0: Benign, 1: Malignant)
        # Melanoic lesions (mel, bcc) -> Malignant (1), others -> Benign (0)
        self.label_map = {
            'nv': 0, 'bkl': 0, 'df': 0, 'vasc': 0, 'akiec': 0,
            'mel': 1, 'bcc': 1
        }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row['image_id']
        img_path = os.path.join(self.img_dir, f"{img_id}.jpg")

        # Load image
        image = Image.open(img_path).convert("RGB")
        image_np = np.array(image)

        # Step 1: Preprocessing (Hair Removal via DullRazor)
        if self.use_dullrazor:
            image_np = dull_razor(image_np)

        # Step 2: Apply PyTorch Transformations
        if self.transform:
            image_tensor = self.transform(image_np)
        else:
            image_tensor = torch.tensor(image_np).permute(2, 0, 1).float() / 255.0

        label_str = row['dx']
        label = self.label_map.get(label_str, 0)

        return image_tensor, torch.tensor(label, dtype=torch.long)


def get_data_splits(csv_path, test_size=0.15, val_size=0.15, random_state=42):
    """
    Splits metadata using GroupShuffleSplit based on `lesion_id` to prevent data leakage.
    Returns: train_df, val_df, test_df
    """
    df = pd.read_csv(csv_path)

    # 1. First split: Separate Test Set (15%)
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(df, groups=df['lesion_id']))

    train_val_df = df.iloc[train_val_idx]
    test_df = df.iloc[test_idx]

    # 2. Second split: Separate Train (70%) and Validation (15%)
    adjusted_val_size = val_size / (1.0 - test_size)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=adjusted_val_size, random_state=random_state)
    train_idx, val_idx = next(gss_val.split(train_val_df, groups=train_val_df['lesion_id']))

    train_df = train_val_df.iloc[train_idx]
    val_df = train_val_df.iloc[val_idx]

    return train_df, val_df, test_df