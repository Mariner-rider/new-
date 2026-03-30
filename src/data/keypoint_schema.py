from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class GarmentKeypointSpec:
    garment_type: str
    keypoints: List[str]
    skeleton: List[List[int]]


# Indexing is 1-based in COCO skeleton edges.
GARMENT_KEYPOINT_SPECS: Dict[str, GarmentKeypointSpec] = {
    "tshirt": GarmentKeypointSpec(
        garment_type="tshirt",
        keypoints=[
            "neckline_left",
            "neckline_right",
            "shoulder_left",
            "shoulder_right",
            "sleeve_left_outer",
            "sleeve_left_inner",
            "sleeve_right_outer",
            "sleeve_right_inner",
            "armpit_left",
            "armpit_right",
            "hem_left",
            "hem_right",
        ],
        skeleton=[[1, 3], [2, 4], [3, 5], [4, 7], [5, 6], [7, 8], [9, 11], [10, 12], [9, 10]],
    ),
    "long_dress": GarmentKeypointSpec(
        garment_type="long_dress",
        keypoints=[
            "neckline_left",
            "neckline_right",
            "strap_left",
            "strap_right",
            "armpit_left",
            "armpit_right",
            "waist_left",
            "waist_right",
            "hip_left",
            "hip_right",
            "hem_left_top",
            "hem_left_mid",
            "hem_center",
            "hem_right_mid",
            "hem_right_top",
            "slit_top",
            "slit_bottom",
            "train_tip",
        ],
        skeleton=[
            [1, 3],
            [2, 4],
            [3, 5],
            [4, 6],
            [5, 7],
            [6, 8],
            [7, 9],
            [8, 10],
            [9, 11],
            [11, 12],
            [12, 13],
            [13, 14],
            [14, 15],
            [13, 16],
            [16, 17],
            [15, 18],
        ],
    ),
}


def get_keypoint_spec(garment_type: str) -> GarmentKeypointSpec:
    if garment_type not in GARMENT_KEYPOINT_SPECS:
        raise KeyError(f"Unsupported garment_type '{garment_type}'. Supported: {list(GARMENT_KEYPOINT_SPECS)}")
    return GARMENT_KEYPOINT_SPECS[garment_type]


GARMENT_TYPE_TO_ID = {name: idx for idx, name in enumerate(GARMENT_KEYPOINT_SPECS.keys())}
