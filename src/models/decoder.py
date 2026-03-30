from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def heatmaps_to_keypoints_argmax(
    heatmaps: torch.Tensor,
    output_size: Tuple[int, int],
) -> torch.Tensor:
    b, k, h, w = heatmaps.shape
    flat = heatmaps.view(b, k, -1)
    idx = torch.argmax(flat, dim=-1)

    ys = (idx // w).float()
    xs = (idx % w).float()

    scale_x = output_size[0] / max(w, 1)
    scale_y = output_size[1] / max(h, 1)
    xs = xs * scale_x
    ys = ys * scale_y

    return torch.stack([xs, ys], dim=-1)


def heatmaps_to_keypoints_subpixel_norm(heatmaps: torch.Tensor) -> torch.Tensor:
    """Sub-pixel keypoint decoding in normalized [0,1] coordinates."""
    b, k, h, w = heatmaps.shape
    flat = heatmaps.view(b, k, -1)
    idx = torch.argmax(flat, dim=-1)

    ys = (idx // w).float()
    xs = (idx % w).float()

    # Quadratic refinement around local peak.
    for bi in range(b):
        for ki in range(k):
            x = int(xs[bi, ki].item())
            y = int(ys[bi, ki].item())
            if 1 <= x < w - 1:
                l = heatmaps[bi, ki, y, x - 1]
                c = heatmaps[bi, ki, y, x]
                r = heatmaps[bi, ki, y, x + 1]
                denom = 2 * (l - 2 * c + r)
                if torch.abs(denom) > 1e-6:
                    xs[bi, ki] = xs[bi, ki] + (l - r) / denom
            if 1 <= y < h - 1:
                t = heatmaps[bi, ki, y - 1, x]
                c = heatmaps[bi, ki, y, x]
                btm = heatmaps[bi, ki, y + 1, x]
                denom = 2 * (t - 2 * c + btm)
                if torch.abs(denom) > 1e-6:
                    ys[bi, ki] = ys[bi, ki] + (t - btm) / denom

    xs = torch.clamp(xs / max(w - 1, 1), 0.0, 1.0)
    ys = torch.clamp(ys / max(h - 1, 1), 0.0, 1.0)
    return torch.stack([xs, ys], dim=-1)


def spatial_softargmax2d(heatmaps: torch.Tensor, temperature: float = 0.25) -> torch.Tensor:
    b, k, h, w = heatmaps.shape
    logits = heatmaps.view(b, k, -1) / temperature
    probs = F.softmax(logits, dim=-1)

    ys, xs = torch.meshgrid(
        torch.linspace(0.0, 1.0, steps=h, device=heatmaps.device),
        torch.linspace(0.0, 1.0, steps=w, device=heatmaps.device),
        indexing="ij",
    )
    xs = xs.reshape(1, 1, -1)
    ys = ys.reshape(1, 1, -1)

    x = torch.sum(probs * xs, dim=-1)
    y = torch.sum(probs * ys, dim=-1)
    return torch.stack([x, y], dim=-1)
