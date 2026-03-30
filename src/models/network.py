from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    HRNet_W32_Weights,
    HRNet_W48_Weights,
    hrnet_w32,
    hrnet_w48,
)

from src.models.decoder import spatial_softargmax2d


@dataclass(frozen=True)
class HRNetConfig:
    variant: Literal["w32", "w48"] = "w32"
    pretrained: bool = True
    predict_coords: bool = True


class HRNetBackbone(nn.Module):
    """Torchvision HRNet backbone with high-resolution multi-branch features."""

    def __init__(self, cfg: HRNetConfig) -> None:
        super().__init__()
        if cfg.variant == "w48":
            weights = HRNet_W48_Weights.IMAGENET1K_V1 if cfg.pretrained else None
            self.net = hrnet_w48(weights=weights)
            self.out_channels = [48, 96, 192, 384]
        else:
            weights = HRNet_W32_Weights.IMAGENET1K_V1 if cfg.pretrained else None
            self.net = hrnet_w32(weights=weights)
            self.out_channels = [32, 64, 128, 256]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        # Same execution path as torchvision HighResolutionNet forward, up to stage4.
        x = self.net.conv1(x)
        x = self.net.bn1(x)
        x = self.net.relu(x)
        x = self.net.conv2(x)
        x = self.net.bn2(x)
        x = self.net.relu(x)
        x = self.net.layer1(x)

        x_list = []
        for i in range(self.net.stage2_cfg["num_branches"]):
            if self.net.transition1[i] is not None:
                x_list.append(self.net.transition1[i](x))
            else:
                x_list.append(x)
        y_list = self.net.stage2(x_list)

        x_list = []
        for i in range(self.net.stage3_cfg["num_branches"]):
            if self.net.transition2[i] is not None:
                x_list.append(self.net.transition2[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        y_list = self.net.stage3(x_list)

        x_list = []
        for i in range(self.net.stage4_cfg["num_branches"]):
            if self.net.transition3[i] is not None:
                x_list.append(self.net.transition3[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        return self.net.stage4(x_list)


class HRNetKeypointHead(nn.Module):
    """Fuse all HRNet branches at high resolution and predict keypoint heatmaps."""

    def __init__(self, in_channels: list[int], num_keypoints: int) -> None:
        super().__init__()
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(sum(in_channels), 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_keypoints, kernel_size=1),
        )

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        h, w = feats[0].shape[-2:]
        aligned = [feats[0]]
        aligned += [F.interpolate(f, size=(h, w), mode="bilinear", align_corners=False) for f in feats[1:]]
        x = torch.cat(aligned, dim=1)
        return self.fuse_conv(x)


class HRNetKeypointModel(nn.Module):
    """HRNet-W32/W48 keypoint model with heatmap output and optional coord refinement head."""

    def __init__(
        self,
        num_keypoints: int,
        variant: Literal["w32", "w48"] = "w32",
        pretrained_backbone: bool = True,
        predict_coords: bool = True,
    ) -> None:
        super().__init__()
        self.predict_coords = predict_coords

        self.backbone = HRNetBackbone(HRNetConfig(variant=variant, pretrained=pretrained_backbone))
        self.head = HRNetKeypointHead(self.backbone.out_channels, num_keypoints)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.backbone(x)
        heatmaps = self.head(feats)
        out: Dict[str, torch.Tensor] = {"heatmaps": heatmaps}
        if self.predict_coords:
            out["normalized_coords"] = spatial_softargmax2d(heatmaps)
        return out
