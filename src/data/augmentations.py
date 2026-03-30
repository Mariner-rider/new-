from __future__ import annotations

from typing import Optional

import albumentations as A


def build_train_augmentations(
    image_size: tuple[int, int],
    horizontal_flip_prob: float = 0.5,
    rotate_limit: int = 20,
    scale_limit: float = 0.15,
) -> A.Compose:
    """Albumentations pipeline with keypoint-safe geometry ops."""
    return A.Compose(
        [
            A.Resize(height=image_size[1], width=image_size[0]),
            A.HorizontalFlip(p=horizontal_flip_prob),
            A.ShiftScaleRotate(
                shift_limit=0.02,
                scale_limit=scale_limit,
                rotate_limit=rotate_limit,
                border_mode=0,
                p=0.7,
            ),
            A.RandomBrightnessContrast(p=0.2),
        ],
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    )


def build_eval_augmentations(image_size: tuple[int, int]) -> A.Compose:
    return A.Compose(
        [A.Resize(height=image_size[1], width=image_size[0])],
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    )


def optional_augmentations(train: bool, image_size: tuple[int, int], **kwargs) -> Optional[A.Compose]:
    return build_train_augmentations(image_size, **kwargs) if train else build_eval_augmentations(image_size)
