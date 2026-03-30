from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.inference.pipeline import GarmentInferencePipeline, InferenceConfig
from src.models.network import HRNetKeypointModel
from src.utils.config import load_yaml_config


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str, device: str) -> None:
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "model" in state:
        model.load_state_dict(state["model"])
    else:
        model.load_state_dict(state)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--garment-type", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-json", default="artifacts/outputs/prediction.json")
    parser.add_argument("--out-image", default="artifacts/outputs/prediction_overlay.jpg")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = HRNetKeypointModel(
        num_keypoints=cfg["model"]["num_keypoints"],
        variant=cfg["model"].get("hrnet_variant", "w32"),
        pretrained_backbone=cfg["model"].get("pretrained_backbone", True),
        predict_coords=True,
    )
    load_checkpoint(model, args.checkpoint, device)

    pipeline = GarmentInferencePipeline(
        model=model,
        device=device,
        config=InferenceConfig(
            input_size=tuple(cfg["model"]["input_size"]),
            confidence_threshold=float(cfg["inference"].get("confidence_threshold", 0.0)),
            softargmax_temperature=float(cfg["inference"].get("softargmax_temperature", 0.25)),
            snap_to_edge=bool(cfg["inference"].get("snap_to_edge", True)),
            snap_radius=int(cfg["inference"].get("snap_radius", 6)),
        ),
    )

    pred = pipeline.predict(args.image, args.garment_type)
    pipeline.save_outputs(pred, out_json=args.out_json, out_image=args.out_image)

    # Required format: list[{'point','x','y',...}]
    print(json.dumps(pred["keypoints"], indent=2))
    print(f"saved_json={Path(args.out_json)}")
    print(f"saved_image={Path(args.out_image)}")


if __name__ == "__main__":
    main()
