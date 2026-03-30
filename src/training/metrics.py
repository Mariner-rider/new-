from __future__ import annotations

from typing import Dict

import torch


def denormalize_coords(coords_norm: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    w, h = image_size
    out = coords_norm.clone()
    out[..., 0] = out[..., 0] * w
    out[..., 1] = out[..., 1] * h
    return out


def pixel_error_distance(
    pred_coords_norm: torch.Tensor,
    target_coords_norm: torch.Tensor,
    visibility: torch.Tensor,
    image_size: tuple[int, int],
) -> float:
    pred_px = denormalize_coords(pred_coords_norm, image_size)
    target_px = denormalize_coords(target_coords_norm, image_size)

    dist = torch.norm(pred_px - target_px, dim=-1)
    mask = visibility > 0
    valid = dist[mask]
    if valid.numel() == 0:
        return 0.0
    return float(valid.mean().item())


def pck(
    pred_coords_norm: torch.Tensor,
    target_coords_norm: torch.Tensor,
    visibility: torch.Tensor,
    image_size: tuple[int, int],
    threshold_ratio: float = 0.05,
) -> float:
    """PCK using max(image_width, image_height) as normalization factor."""
    pred_px = denormalize_coords(pred_coords_norm, image_size)
    target_px = denormalize_coords(target_coords_norm, image_size)

    dist = torch.norm(pred_px - target_px, dim=-1)
    threshold_px = threshold_ratio * max(image_size)

    mask = visibility > 0
    valid = dist[mask]
    if valid.numel() == 0:
        return 0.0
    return float((valid <= threshold_px).float().mean().item())


def garment_type_breakdown(
    garment_type_ids: torch.Tensor,
    per_sample_scores: torch.Tensor,
) -> Dict[int, float]:
    result: Dict[int, float] = {}
    for gid in garment_type_ids.unique():
        m = garment_type_ids == gid
        result[int(gid.item())] = float(per_sample_scores[m].mean().item())
    return result
