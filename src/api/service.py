from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
import torch
from fastapi import HTTPException, UploadFile

from src.inference.pipeline import GarmentInferencePipeline, InferenceConfig
from src.models.network import HRNetKeypointModel
from src.utils.config import load_yaml_config


@dataclass
class ServiceConfig:
    config_path: str
    checkpoint_path: str


class InferenceService:
    def __init__(self, cfg: ServiceConfig) -> None:
        app_cfg = load_yaml_config(cfg.config_path)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        model = HRNetKeypointModel(
            num_keypoints=app_cfg["model"]["num_keypoints"],
            variant=app_cfg["model"].get("hrnet_variant", "w32"),
            pretrained_backbone=app_cfg["model"].get("pretrained_backbone", True),
            predict_coords=True,
        )
        state = torch.load(cfg.checkpoint_path, map_location=self.device)
        model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state)

        self.pipeline = GarmentInferencePipeline(
            model=model,
            device=self.device,
            config=InferenceConfig(
                input_size=tuple(app_cfg["model"]["input_size"]),
                confidence_threshold=float(app_cfg["inference"].get("confidence_threshold", 0.0)),
                softargmax_temperature=float(app_cfg["inference"].get("softargmax_temperature", 0.25)),
                snap_to_edge=bool(app_cfg["inference"].get("snap_to_edge", True)),
                snap_radius=int(app_cfg["inference"].get("snap_radius", 6)),
            ),
        )

    @staticmethod
    async def _read_upload_as_bgr(file: UploadFile, max_bytes: int = 10_000_000) -> np.ndarray:
        if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(status_code=400, detail=f"Unsupported image type: {file.content_type}")

        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        if len(raw) > max_bytes:
            raise HTTPException(status_code=413, detail=f"Image too large ({len(raw)} bytes)")

        arr = np.frombuffer(raw, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image encoding")
        return image

    async def predict_one(self, file: UploadFile, garment_type: str) -> dict:
        image = await self._read_upload_as_bgr(file)
        pred = self.pipeline.predict_array(image, garment_type)
        return {
            "garment_type": pred["garment_type"],
            "image_size": pred["image_size"],
            "keypoints": pred["keypoints"],
        }

    async def predict_batch(self, files: List[UploadFile], garment_type: str) -> dict:
        if len(files) > 16:
            raise HTTPException(status_code=400, detail="Batch size too large. Maximum is 16")

        images = [await self._read_upload_as_bgr(f) for f in files]
        preds = self.pipeline.predict_batch_arrays(images, garment_type)
        return {
            "predictions": [
                {
                    "garment_type": p["garment_type"],
                    "image_size": p["image_size"],
                    "keypoints": p["keypoints"],
                }
                for p in preds
            ]
        }
