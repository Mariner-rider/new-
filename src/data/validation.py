from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from src.data.keypoint_schema import GARMENT_KEYPOINT_SPECS
from src.utils.exceptions import DataValidationError


def _validate_categories(categories: List[Dict]) -> None:
    if not categories:
        raise DataValidationError("COCO file has no categories.")

    for category in categories:
        name = category.get("name")
        if name not in GARMENT_KEYPOINT_SPECS:
            raise DataValidationError(f"Unsupported category '{name}'.")

        expected = GARMENT_KEYPOINT_SPECS[name]
        if category.get("keypoints") != expected.keypoints:
            raise DataValidationError(
                f"Category '{name}' keypoint list mismatch. Expected canonical ordering for reproducibility."
            )


def _validate_annotations(coco: Dict) -> None:
    images = {img["id"]: img for img in coco.get("images", [])}
    categories = {cat["id"]: cat for cat in coco.get("categories", [])}

    for ann in coco.get("annotations", []):
        image = images.get(ann.get("image_id"))
        if image is None:
            raise DataValidationError(f"Annotation {ann.get('id')} references missing image_id")

        category = categories.get(ann.get("category_id"))
        if category is None:
            raise DataValidationError(f"Annotation {ann.get('id')} references missing category_id")

        keypoints = ann.get("keypoints", [])
        n_expected = len(category["keypoints"]) * 3
        if len(keypoints) != n_expected:
            raise DataValidationError(
                f"Annotation {ann.get('id')} keypoint length mismatch: {len(keypoints)} != {n_expected}"
            )

        width, height = int(image["width"]), int(image["height"])
        for i in range(0, len(keypoints), 3):
            x, y, v = keypoints[i : i + 3]
            if int(v) not in (0, 1, 2):
                raise DataValidationError(f"Annotation {ann.get('id')} has invalid visibility={v}")
            if int(v) > 0 and not (0 <= x <= width and 0 <= y <= height):
                raise DataValidationError(
                    f"Annotation {ann.get('id')} keypoint out of bounds at idx {i // 3}: {(x, y)}"
                )


def _edge_distance_ok(image_path: Path, keypoints: list[float], max_edge_dist_px: float) -> bool:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return False
    edges = cv2.Canny(image, 100, 200)
    if not np.any(edges > 0):
        return False

    inv = np.where(edges > 0, 0, 255).astype(np.uint8)
    dist = cv2.distanceTransform(inv, distanceType=cv2.DIST_L2, maskSize=3)

    for i in range(0, len(keypoints), 3):
        x, y, v = keypoints[i : i + 3]
        if int(v) <= 0:
            continue
        yy = int(np.clip(round(y), 0, dist.shape[0] - 1))
        xx = int(np.clip(round(x), 0, dist.shape[1] - 1))
        if dist[yy, xx] > max_edge_dist_px:
            return False
    return True


def validate_coco_annotations(annotation_path: str, images_root: str | None = None, max_edge_dist_px: float = 2.0) -> dict:
    path = Path(annotation_path)
    if not path.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotation_path}")

    with path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    _validate_categories(coco.get("categories", []))
    _validate_annotations(coco)

    missing_images = []
    edge_violations = []
    if images_root:
        root = Path(images_root)
        images = {img["id"]: img for img in coco.get("images", [])}
        for img in coco.get("images", []):
            file_path = root / img["file_name"]
            if not file_path.exists():
                missing_images.append(str(file_path))

        for ann in coco.get("annotations", []):
            image_file = root / images[ann["image_id"]]["file_name"]
            if image_file.exists() and not _edge_distance_ok(image_file, ann.get("keypoints", []), max_edge_dist_px):
                edge_violations.append(int(ann.get("id", -1)))

    return {
        "num_images": len(coco.get("images", [])),
        "num_annotations": len(coco.get("annotations", [])),
        "num_categories": len(coco.get("categories", [])),
        "missing_images": missing_images,
        "edge_violations": edge_violations,
        "is_valid": len(missing_images) == 0 and len(edge_violations) == 0,
    }
