from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from src.api.schemas import BatchPredictionResponse, PredictionResponse
from src.api.service import InferenceService, ServiceConfig
from src.data.keypoint_schema import GARMENT_KEYPOINT_SPECS


@asynccontextmanager
async def lifespan(app: FastAPI):
    config_path = os.getenv("APP_CONFIG_PATH", "configs/base_config.yaml")
    checkpoint_path = os.getenv("APP_CHECKPOINT_PATH", "artifacts/checkpoints/best.pt")

    app.state.inference_service = InferenceService(
        ServiceConfig(config_path=config_path, checkpoint_path=checkpoint_path)
    )
    yield


app = FastAPI(title="Garment Keypoint API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": f"Internal server error: {type(exc).__name__}"})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    image: UploadFile = File(...),
    garment_type: str = Form(...),
):
    if garment_type not in GARMENT_KEYPOINT_SPECS:
        raise HTTPException(status_code=400, detail=f"Unsupported garment_type: {garment_type}")

    svc: InferenceService = app.state.inference_service
    return await svc.predict_one(image, garment_type)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    images: List[UploadFile] = File(...),
    garment_type: str = Form(...),
):
    if garment_type not in GARMENT_KEYPOINT_SPECS:
        raise HTTPException(status_code=400, detail=f"Unsupported garment_type: {garment_type}")

    svc: InferenceService = app.state.inference_service
    return await svc.predict_batch(images, garment_type)
