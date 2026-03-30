from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class KeypointResponse(BaseModel):
    point: str
    x: int
    y: int
    confidence: float


class PredictionResponse(BaseModel):
    garment_type: str
    image_size: List[int] = Field(..., min_length=2, max_length=2)
    keypoints: List[KeypointResponse]


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
