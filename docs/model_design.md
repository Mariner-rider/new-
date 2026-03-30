# Model Design: HRNet for Ultra-Precise Garment Keypoints

## Architecture decision (fixed)
This project uses **HRNet only** (no YOLO, no Keypoint R-CNN, no Detectron2).

## Implemented model
- `HRNetBackbone` wraps torchvision `hrnet_w32` / `hrnet_w48`.
- `HRNetKeypointHead` upsamples all branch features to the highest-resolution branch and fuses them.
- Final output is per-keypoint heatmaps.
- Optional regression head is implemented via differentiable coordinate decoding (`normalized_coords`) from heatmaps.

## Why HRNet preserves spatial precision
HRNet keeps a **high-resolution branch throughout the network** and repeatedly fuses multi-scale features from lower-resolution branches.
This avoids losing boundary detail from aggressive downsampling and yields better pixel-level localization on garment edges.

## Pretraining
- Backbone supports pretrained torchvision weights (`pretrained_backbone: true`), which improves convergence and generalization.
- Variant is configurable: `hrnet_variant: w32` (default) or `w48` for larger-capacity scaling.

## Losses
- Heatmap MSE loss (primary).
- Coordinate regression loss (auxiliary).
- Edge-aware loss (Sobel-based) for boundary alignment.
