# Edge-Precision Enhancements

## What was added
1. **Edge-distance loss** (`EdgeDistanceLoss`):
   - Extracts edges using configurable **Canny** (default) or **Sobel**.
   - Builds a distance transform map to nearest edge.
   - Penalizes predicted keypoints by sampled distance-to-edge.
2. **Integrated objective**:
   - `total = heatmap + regression + edge_distance` with configurable weights.
3. **Sub-pixel decoding**:
   - Quadratic local-peak refinement (`heatmaps_to_keypoints_subpixel_norm`).
4. **Inference snap-to-edge post-processing**:
   - Optional nearest-edge snapping in local radius for final pixel alignment.

## Why this helps
- Distance-transform supervision directly optimizes keypoint proximity to garment boundaries.
- Sub-pixel refinement reduces heatmap quantization error.
- Snap-to-edge postprocessing reduces residual off-edge drift at inference time.
