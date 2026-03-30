from __future__ import annotations

import argparse

import torch
import torch.nn as nn

from src.models.network import HRNetKeypointModel
from src.utils.config import load_yaml_config


class HeatmapOnlyWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)["heatmaps"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    base_model = HRNetKeypointModel(
        num_keypoints=cfg["model"]["num_keypoints"],
        variant=cfg["model"].get("hrnet_variant", "w32"),
        pretrained_backbone=cfg["model"].get("pretrained_backbone", True),
        predict_coords=False,
    ).eval()

    model = HeatmapOnlyWrapper(base_model).eval()

    h, w = cfg["model"]["input_size"][1], cfg["model"]["input_size"][0]
    dummy = torch.randn(1, 3, h, w)

    torch.onnx.export(
        model,
        dummy,
        args.output,
        opset_version=cfg["deployment"]["onnx_opset"],
        input_names=["image"],
        output_names=["heatmaps"],
        dynamic_axes={"image": {0: "batch"}, "heatmaps": {0: "batch"}},
    )


if __name__ == "__main__":
    main()
