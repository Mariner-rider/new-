from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from src.data.keypoint_schema import get_keypoint_spec
from src.utils.exceptions import DataValidationError


@dataclass
class ParsedSample:
    image_id: int
    image_path: str
    width: int
    height: int
    garment_type: str
    keypoints_xyv: List[List[float]]
    annotation_id: int


def _flat_to_xyv(flat_keypoints: List[float], num_keypoints: int) -> List[List[float]]:
    expected = num_keypoints * 3
    if len(flat_keypoints) != expected:
        raise DataValidationError(f"Expected {expected} keypoint values, got {len(flat_keypoints)}")

    keypoints_xyv: List[List[float]] = []
    for i in range(0, expected, 3):
        x, y, v = flat_keypoints[i], flat_keypoints[i + 1], flat_keypoints[i + 2]
        keypoints_xyv.append([float(x), float(y), float(v)])
    return keypoints_xyv


def parse_coco_keypoints(annotation_path: str, images_root: str) -> List[ParsedSample]:
    ann_file = Path(annotation_path)
    if not ann_file.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotation_path}")

    with ann_file.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco.get("images", [])}
    categories = {cat["id"]: cat for cat in coco.get("categories", [])}

    samples: List[ParsedSample] = []
    for ann in coco.get("annotations", []):
        image_id = ann["image_id"]
        category_id = ann["category_id"]

        if image_id not in images:
            raise DataValidationError(f"Annotation {ann['id']} refers to unknown image_id={image_id}")
        if category_id not in categories:
            raise DataValidationError(f"Annotation {ann['id']} refers to unknown category_id={category_id}")

        image = images[image_id]
        category = categories[category_id]
        garment_type = category["name"]

        spec = get_keypoint_spec(garment_type)
        keypoints_xyv = _flat_to_xyv(ann["keypoints"], len(spec.keypoints))

        samples.append(
            ParsedSample(
                image_id=image_id,
                image_path=str(Path(images_root) / image["file_name"]),
                width=int(image["width"]),
                height=int(image["height"]),
                garment_type=garment_type,
                keypoints_xyv=keypoints_xyv,
                annotation_id=int(ann["id"]),
            )
        )

    return samples


def coco_template() -> Dict[str, Any]:
    """Reference COCO structure for garment keypoint datasets."""
    return {
        "images": [{"id": 1, "file_name": "img_0001.jpg", "width": 1024, "height": 768}],
        "categories": [
            {
                "id": 1,
                "name": "tshirt",
                "supercategory": "garment",
                "keypoints": get_keypoint_spec("tshirt").keypoints,
                "skeleton": get_keypoint_spec("tshirt").skeleton,
            }
        ],
        "annotations": [
            {
                "id": 101,
                "image_id": 1,
                "category_id": 1,
                "num_keypoints": 10,
                "iscrowd": 0,
                "bbox": [100, 120, 400, 500],
                "area": 200000,
                "keypoints": [
                    # flattened triplets: [x1, y1, v1, x2, y2, v2, ...]
                    # visibility v: 0=not labeled, 1=labeled but occluded, 2=visible
                ],
            }
        ],
    }
