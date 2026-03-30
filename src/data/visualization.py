from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import cv2
import matplotlib.pyplot as plt


def visualize_keypoints(
    image_path: str,
    keypoints_xyv: Sequence[Sequence[float]],
    keypoint_names: Iterable[str] | None = None,
    output_path: str | None = None,
) -> None:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image)

    names = list(keypoint_names) if keypoint_names is not None else None
    for idx, (x, y, v) in enumerate(keypoints_xyv):
        if int(v) == 0:
            continue
        color = "yellow" if int(v) == 1 else "red"
        ax.scatter([x], [y], c=color, s=25)
        if names and idx < len(names):
            ax.text(x + 2, y + 2, names[idx], color="white", fontsize=7)

    ax.axis("off")
    ax.set_title(Path(image_path).name)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
