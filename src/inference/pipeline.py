from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch

from src.data.keypoint_schema import get_keypoint_spec
from src.models.decoder import spatial_softargmax2d


@dataclass(frozen=True)
class PreprocessMeta:
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    pad_left: int
    pad_top: int
    scale: float


@dataclass(frozen=True)
class InferenceConfig:
    input_size: tuple[int, int]
    confidence_threshold: float = 0.0
    softargmax_temperature: float = 0.25
    snap_to_edge: bool = True
    snap_radius: int = 6


def letterbox_preprocess(image: np.ndarray, target_size: tuple[int, int]) -> tuple[np.ndarray, PreprocessMeta]:
    target_w, target_h = target_size
    h, w = image.shape[:2]

    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    pad_left = (target_w - new_w) // 2
    pad_top = (target_h - new_h) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized

    meta = PreprocessMeta(w, h, new_w, new_h, pad_left, pad_top, scale)
    return canvas, meta


def _decode_with_confidence(heatmaps: torch.Tensor, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    # Soft-argmax for sub-pixel coordinate estimation.
    coords_norm = spatial_softargmax2d(heatmaps, temperature=temperature)
    flat = heatmaps.view(heatmaps.shape[0], heatmaps.shape[1], -1)
    conf = torch.sigmoid(flat.max(dim=-1).values)
    return coords_norm, conf


def _undo_letterbox(coords_xy: np.ndarray, meta: PreprocessMeta, model_input_size: tuple[int, int]) -> np.ndarray:
    in_w, in_h = model_input_size
    x = coords_xy[:, 0] * in_w
    y = coords_xy[:, 1] * in_h

    x = (x - meta.pad_left) / max(meta.scale, 1e-8)
    y = (y - meta.pad_top) / max(meta.scale, 1e-8)

    x = np.clip(x, 0, meta.original_width - 1)
    y = np.clip(y, 0, meta.original_height - 1)
    return np.stack([x, y], axis=-1)


def snap_keypoints_to_edges(
    image_bgr: np.ndarray,
    coords_px: np.ndarray,
    max_radius: int = 6,
) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    if not np.any(edges > 0):
        return coords_px

    snapped = coords_px.copy()
    for i, (x, y) in enumerate(coords_px):
        # local candidate search for latency + precision
        y0, y1 = int(max(0, y - max_radius)), int(min(gray.shape[0], y + max_radius + 1))
        x0, x1 = int(max(0, x - max_radius)), int(min(gray.shape[1], x + max_radius + 1))
        patch = edges[y0:y1, x0:x1]
        local = np.column_stack(np.where(patch > 0))

        if local.size == 0:
            continue

        # local coordinates -> absolute
        local[:, 0] += y0
        local[:, 1] += x0
        d2 = (local[:, 1] - x) ** 2 + (local[:, 0] - y) ** 2
        j = int(np.argmin(d2))
        snapped[i, 0] = float(local[j, 1])
        snapped[i, 1] = float(local[j, 0])

    return snapped


def draw_keypoints(image: np.ndarray, keypoints: List[Dict[str, Any]], radius: int = 3) -> np.ndarray:
    out = image.copy()
    for kp in keypoints:
        x, y = int(kp["x"]), int(kp["y"])
        conf = float(kp["confidence"])
        color = (0, 255, 0) if conf >= 0.5 else (0, 165, 255)
        cv2.circle(out, (x, y), radius, color, -1)
        cv2.putText(out, f"{kp['point']}:{conf:.2f}", (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    return out


class GarmentInferencePipeline:
    def __init__(self, model: torch.nn.Module, device: str, config: InferenceConfig) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.config = config

    def _build_points(self, garment_type: str, coords_px: np.ndarray, conf_np: np.ndarray) -> List[Dict[str, Any]]:
        keypoint_names = get_keypoint_spec(garment_type).keypoints
        n = min(len(keypoint_names), coords_px.shape[0])
        points: List[Dict[str, Any]] = []
        for i in range(n):
            if conf_np[i] < self.config.confidence_threshold:
                continue
            points.append(
                {
                    "point": keypoint_names[i],
                    "x": int(round(float(coords_px[i, 0]))),
                    "y": int(round(float(coords_px[i, 1]))),
                    "confidence": float(conf_np[i]),
                }
            )
        return points

    @torch.inference_mode()
    def predict_array(self, image_bgr: np.ndarray, garment_type: str) -> Dict[str, Any]:
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pre_img, meta = letterbox_preprocess(img_rgb, self.config.input_size)

        tensor = torch.from_numpy(pre_img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        preds = self.model(tensor.to(self.device))
        heatmaps = preds["heatmaps"]

        coords_norm, conf = _decode_with_confidence(heatmaps, self.config.softargmax_temperature)
        coords_px = _undo_letterbox(coords_norm[0].cpu().numpy(), meta, self.config.input_size)
        if self.config.snap_to_edge:
            coords_px = snap_keypoints_to_edges(image_bgr, coords_px, max_radius=self.config.snap_radius)
        points = self._build_points(garment_type, coords_px, conf[0].cpu().numpy())

        return {
            "image_size": [meta.original_width, meta.original_height],
            "garment_type": garment_type,
            "keypoints": points,
            "overlay_bgr": draw_keypoints(image_bgr, points),
        }

    @torch.inference_mode()
    def predict_batch_arrays(self, images_bgr: List[np.ndarray], garment_type: str) -> List[Dict[str, Any]]:
        if not images_bgr:
            return []

        metas: list[PreprocessMeta] = []
        tensors = []
        for image_bgr in images_bgr:
            img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            pre_img, meta = letterbox_preprocess(img_rgb, self.config.input_size)
            metas.append(meta)
            tensors.append(torch.from_numpy(pre_img).permute(2, 0, 1).float() / 255.0)

        batch_tensor = torch.stack(tensors, dim=0).to(self.device)
        preds = self.model(batch_tensor)
        heatmaps = preds["heatmaps"]
        coords_norm, conf = _decode_with_confidence(heatmaps, self.config.softargmax_temperature)

        outputs: List[Dict[str, Any]] = []
        for i, image_bgr in enumerate(images_bgr):
            coords_px = _undo_letterbox(coords_norm[i].cpu().numpy(), metas[i], self.config.input_size)
            if self.config.snap_to_edge:
                coords_px = snap_keypoints_to_edges(image_bgr, coords_px, max_radius=self.config.snap_radius)
            points = self._build_points(garment_type, coords_px, conf[i].cpu().numpy())
            outputs.append(
                {
                    "image_size": [metas[i].original_width, metas[i].original_height],
                    "garment_type": garment_type,
                    "keypoints": points,
                    "overlay_bgr": draw_keypoints(image_bgr, points),
                }
            )
        return outputs

    @torch.inference_mode()
    def predict(self, image_path: str, garment_type: str) -> Dict[str, Any]:
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Unable to read image: {image_path}")

        pred = self.predict_array(img_bgr, garment_type)
        pred["image_path"] = image_path
        return pred

    def save_outputs(self, prediction: Dict[str, Any], out_json: str, out_image: str) -> None:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_image).parent.mkdir(parents=True, exist_ok=True)

        import json

        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(prediction["keypoints"], f, indent=2)

        cv2.imwrite(out_image, prediction["overlay_bgr"])
