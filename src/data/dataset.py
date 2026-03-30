from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.coco_parser import ParsedSample


@dataclass(frozen=True)
class DatasetConfig:
    normalize_keypoints: bool = True
    missing_value: float = -1.0


class GarmentKeypointDataset(Dataset):
    """PyTorch dataset with COCO keypoints and alignment-safe augmentations."""

    def __init__(
        self,
        samples: List[ParsedSample],
        transform=None,
        config: DatasetConfig | None = None,
    ) -> None:
        if not samples:
            raise ValueError("Dataset received 0 samples. Check annotation parsing and split logic.")
        self.samples = samples
        self.transform = transform
        self.config = config or DatasetConfig()

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _normalize_xy(x: float, y: float, width: int, height: int) -> tuple[float, float]:
        return x / max(width, 1), y / max(height, 1)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str | int]:
        sample = self.samples[idx]
        image = cv2.imread(sample.image_path)
        if image is None:
            raise FileNotFoundError(f"Image unreadable: {sample.image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        keypoints_xy = [(float(x), float(y)) for x, y, _ in sample.keypoints_xyv]
        visibility = [int(v) for _, _, v in sample.keypoints_xyv]

        if self.transform is not None:
            transformed = self.transform(image=image, keypoints=keypoints_xy)
            image = transformed["image"]
            keypoints_xy = transformed["keypoints"]
            h, w = image.shape[:2]

        keypoints_xyv_out = []
        for (x, y), v in zip(keypoints_xy, visibility):
            if v == 0:
                xn, yn = self.config.missing_value, self.config.missing_value
            else:
                xn, yn = (x, y)
                if self.config.normalize_keypoints:
                    xn, yn = self._normalize_xy(xn, yn, w, h)
            keypoints_xyv_out.append([float(xn), float(yn), float(v)])

        image_tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0
        keypoints_tensor = torch.tensor(keypoints_xyv_out, dtype=torch.float32)

        return {
            "image": image_tensor,
            "keypoints": keypoints_tensor,
            "image_id": sample.image_id,
            "annotation_id": sample.annotation_id,
            "garment_type": sample.garment_type,
        }
