from __future__ import annotations

import argparse

from src.data.coco_parser import parse_coco_keypoints
from src.data.keypoint_schema import get_keypoint_spec
from src.data.visualization import visualize_keypoints


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize one COCO annotation sample")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    samples = parse_coco_keypoints(args.annotations, args.images_root)
    sample = samples[args.index]
    names = get_keypoint_spec(sample.garment_type).keypoints
    visualize_keypoints(
        image_path=sample.image_path,
        keypoints_xyv=sample.keypoints_xyv,
        keypoint_names=names,
        output_path=args.output or None,
    )


if __name__ == "__main__":
    main()
