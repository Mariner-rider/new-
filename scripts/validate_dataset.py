from __future__ import annotations

import argparse
import json

from src.data.validation import validate_coco_annotations


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate COCO garment keypoint dataset")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--images-root", default="")
    parser.add_argument("--max-edge-dist-px", type=float, default=2.0)
    args = parser.parse_args()

    report = validate_coco_annotations(
        annotation_path=args.annotations,
        images_root=args.images_root or None,
        max_edge_dist_px=args.max_edge_dist_px,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
