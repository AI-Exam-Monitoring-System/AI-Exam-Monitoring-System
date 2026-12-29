import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


class KeypointsCSVDataset(Dataset):
    def __init__(self, csv_path, img_dir, img_size=224, padding=0.25, transform=None):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        if not os.path.isdir(img_dir):
            raise FileNotFoundError(f"Image directory not found: {img_dir}")

        self.df = pd.read_csv(csv_path).dropna().reset_index(drop=True)
        self.img_dir = img_dir
        self.img_size = img_size
        self.padding = padding
        self.transform = transform

        self.img_col = self.df.columns[0]
        self.coord_cols = self.df.columns[1:]

    def __len__(self):
        return len(self.df)

    def _get_padded_crop_box(self, pts, img_w, img_h):
        min_x, min_y = pts[:, 0].min().item(), pts[:, 1].min().item()
        max_x, max_y = pts[:, 0].max().item(), pts[:, 1].max().item()

        box_w = max(1.0, max_x - min_x)
        box_h = max(1.0, max_y - min_y)

        x1 = max(0.0, min_x - box_w * self.padding)
        y1 = max(0.0, min_y - box_h * self.padding)
        x2 = min(float(img_w), max_x + box_w * self.padding)
        y2 = min(float(img_h), max_y + box_h * self.padding)
        return x1, y1, x2, y2

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, str(row[self.img_col]).strip())
        image = Image.open(img_path).convert("RGB")
        img_w, img_h = image.size

        coords = row[self.coord_cols].to_numpy(dtype=np.float32)
        pts = torch.tensor(coords.reshape(-1, 2), dtype=torch.float32)

        x1, y1, x2, y2 = self._get_padded_crop_box(pts, img_w, img_h)
        crop_w, crop_h = max(1.0, x2 - x1), max(1.0, y2 - y1)

        cropped = image.crop((x1, y1, x2, y2)).resize(
            (self.img_size, self.img_size), Image.BILINEAR
        )

        pts[:, 0] = (pts[:, 0] - x1) / crop_w
        pts[:, 1] = (pts[:, 1] - y1) / crop_h
        pts = torch.clamp(pts, 0.0, 1.0)

        if self.transform:
            cropped = self.transform(cropped)

        return cropped, pts.view(-1)
