from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class KeypointHeatmapLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mse = nn.MSELoss(reduction="none")

    def forward(self, pred_heatmaps: torch.Tensor, target_heatmaps: torch.Tensor, visibility: torch.Tensor | None = None) -> torch.Tensor:
        loss = self.mse(pred_heatmaps, target_heatmaps)
        if visibility is not None:
            mask = (visibility > 0).float().unsqueeze(-1).unsqueeze(-1)
            loss = loss * mask
            denom = mask.sum() * pred_heatmaps.shape[-1] * pred_heatmaps.shape[-2]
            return loss.sum() / torch.clamp(denom, min=1.0)
        return loss.mean()


class KeypointRegressionLoss(nn.Module):
    def __init__(self, beta: float = 1.0) -> None:
        super().__init__()
        self.loss = nn.SmoothL1Loss(reduction="none", beta=beta)

    def forward(self, pred_coords: torch.Tensor, target_coords: torch.Tensor, visibility: torch.Tensor) -> torch.Tensor:
        mask = (visibility > 0).float().unsqueeze(-1)
        l = self.loss(pred_coords, target_coords) * mask
        denom = torch.clamp(mask.sum() * 2.0, min=1.0)
        return l.sum() / denom


class EdgeDistanceLoss(nn.Module):
    """Distance-to-edge penalty sampled at predicted keypoint coordinates."""

    def __init__(self, method: Literal["canny", "sobel"] = "canny") -> None:
        super().__init__()
        self.method = method

    @staticmethod
    def _to_gray_u8(img: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return gray

    def _edge_binary(self, gray_u8: np.ndarray) -> np.ndarray:
        if self.method == "sobel":
            gx = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
            mag = cv2.magnitude(gx, gy)
            _, edges = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return edges.astype(np.uint8)
        return cv2.Canny(gray_u8, 100, 200)

    def _distance_map_tensor(self, images: torch.Tensor) -> torch.Tensor:
        # images: [B,3,H,W] in [0,1]
        imgs = (images.detach().cpu().permute(0, 2, 3, 1).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        b, h, w, _ = imgs.shape
        dist_maps = []
        norm = float(np.hypot(h, w))

        for i in range(b):
            gray = self._to_gray_u8(imgs[i])
            edge = self._edge_binary(gray)
            # distanceTransform computes distance to nearest zero pixel.
            inv = np.where(edge > 0, 0, 255).astype(np.uint8)
            dist = cv2.distanceTransform(inv, distanceType=cv2.DIST_L2, maskSize=3)
            dist = np.clip(dist / max(norm, 1.0), 0.0, 1.0)
            dist_maps.append(dist)

        dm = np.stack(dist_maps, axis=0)
        return torch.from_numpy(dm).to(images.device).unsqueeze(1).float()

    def forward(self, images: torch.Tensor, pred_coords: torch.Tensor, visibility: torch.Tensor) -> torch.Tensor:
        dist_map = self._distance_map_tensor(images)  # [B,1,H,W], lower better

        grid = pred_coords * 2.0 - 1.0
        grid = grid.unsqueeze(2)  # [B,K,1,2]
        sampled = F.grid_sample(dist_map, grid, mode="bilinear", align_corners=True).squeeze(1).squeeze(-1)

        mask = (visibility > 0).float()
        loss = sampled * mask
        return loss.sum() / torch.clamp(mask.sum(), min=1.0)


@dataclass(frozen=True)
class LossWeights:
    heatmap: float = 1.0
    regression: float = 0.25
    edge: float = 0.25


class MultiTaskKeypointLoss(nn.Module):
    def __init__(self, weights: LossWeights | None = None, edge_method: Literal["canny", "sobel"] = "canny") -> None:
        super().__init__()
        self.weights = weights or LossWeights()
        self.heatmap_loss = KeypointHeatmapLoss()
        self.regression_loss = KeypointRegressionLoss()
        self.edge_loss = EdgeDistanceLoss(method=edge_method)

    def forward(self, preds: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor], images: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        heatmap = self.heatmap_loss(preds["heatmaps"], targets["target_heatmaps"], targets.get("visibility"))

        reg = torch.tensor(0.0, device=preds["heatmaps"].device)
        if "normalized_coords" in preds and "target_coords" in targets and "visibility" in targets:
            reg = self.regression_loss(preds["normalized_coords"], targets["target_coords"], targets["visibility"])

        edge = torch.tensor(0.0, device=preds["heatmaps"].device)
        if images is not None and "normalized_coords" in preds and "visibility" in targets:
            edge = self.edge_loss(images, preds["normalized_coords"], targets["visibility"])

        total = self.weights.heatmap * heatmap + self.weights.regression * reg + self.weights.edge * edge
        return {
            "total_loss": total,
            "heatmap_loss": heatmap.detach(),
            "regression_loss": reg.detach(),
            "edge_loss": edge.detach(),
        }
