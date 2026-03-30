from __future__ import annotations

from typing import Dict, List

import torch


def _gaussian_2d(height: int, width: int, cx: float, cy: float, sigma: float, device: torch.device) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))


def build_heatmap_targets(
    keypoints_xyv: torch.Tensor,
    heatmap_size: tuple[int, int],
    sigma: float,
) -> torch.Tensor:
    """Build [B, K, Hh, Wh] Gaussian heatmaps from normalized xyv keypoints."""
    b, k, _ = keypoints_xyv.shape
    w_hm, h_hm = heatmap_size
    device = keypoints_xyv.device

    heatmaps = torch.zeros((b, k, h_hm, w_hm), dtype=torch.float32, device=device)
    for bi in range(b):
        for ki in range(k):
            x, y, v = keypoints_xyv[bi, ki]
            if v <= 0:
                continue
            cx = torch.clamp(x, 0, 1) * (w_hm - 1)
            cy = torch.clamp(y, 0, 1) * (h_hm - 1)
            heatmaps[bi, ki] = _gaussian_2d(h_hm, w_hm, cx, cy, sigma=sigma, device=device)
    return heatmaps


def collate_keypoint_batch(
    batch: List[Dict],
    num_keypoints: int,
    heatmap_size: tuple[int, int],
    sigma: float,
    garment_type_to_id: Dict[str, int],
) -> Dict[str, torch.Tensor | list[str]]:
    images = torch.stack([b["image"] for b in batch], dim=0)

    bsz = len(batch)
    keypoints = torch.full((bsz, num_keypoints, 3), -1.0, dtype=torch.float32)
    visibility = torch.zeros((bsz, num_keypoints), dtype=torch.float32)
    garment_type_ids = torch.zeros((bsz,), dtype=torch.long)
    garment_types: list[str] = []

    for i, item in enumerate(batch):
        kp = item["keypoints"]
        k = min(kp.shape[0], num_keypoints)
        keypoints[i, :k] = kp[:k]
        visibility[i, :k] = (kp[:k, 2] > 0).float()

        gtype = item["garment_type"]
        garment_types.append(gtype)
        garment_type_ids[i] = garment_type_to_id[gtype]

    target_heatmaps = build_heatmap_targets(keypoints, heatmap_size=heatmap_size, sigma=sigma)
    target_coords = torch.clamp(keypoints[..., :2], min=0.0, max=1.0)

    return {
        "image": images,
        "target_heatmaps": target_heatmaps,
        "target_coords": target_coords,
        "visibility": visibility,
        "garment_type_ids": garment_type_ids,
        "garment_types": garment_types,
    }
