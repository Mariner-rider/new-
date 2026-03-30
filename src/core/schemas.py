from __future__ import annotations

from typing import List, Tuple

from pydantic import BaseModel, Field, PositiveInt


class KeypointSpec(BaseModel):
    """Canonical keypoint ordering for a garment category."""

    garment_type: str = Field(..., description="e.g. tshirt, long_dress")
    keypoint_names: List[str]


class GarmentSample(BaseModel):
    image_path: str
    garment_type: str
    keypoints: List[Tuple[float, float]]
    visibility: List[int]


class PredictionResult(BaseModel):
    image_width: PositiveInt
    image_height: PositiveInt
    garment_type: str
    keypoints_xy: List[Tuple[float, float]]
    confidence: List[float]
