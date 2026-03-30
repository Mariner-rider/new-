from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from src.inference.pipeline import GarmentInferencePipeline, InferenceConfig


class GarmentPredictor:
    """Backward-compatible wrapper around production inference pipeline."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: str,
        input_size: Tuple[int, int],
        confidence_threshold: float = 0.0,
    ) -> None:
        self.pipeline = GarmentInferencePipeline(
            model=model,
            device=device,
            config=InferenceConfig(input_size=input_size, confidence_threshold=confidence_threshold),
        )

    @torch.inference_mode()
    def predict(self, image_path: str, garment_type: str) -> Dict[str, Any]:
        pred = self.pipeline.predict(image_path, garment_type)
        return {
            "garment_type": pred["garment_type"],
            "image_size": pred["image_size"],
            "keypoints": pred["keypoints"],
        }
