# Dataset Pipeline Design (COCO Keypoints)

## 1) Annotation Format
Use standard COCO JSON with `images`, `annotations`, `categories`.

### COCO keypoint fields used
- `images[]`: `id`, `file_name`, `width`, `height`
- `categories[]`: `id`, `name`, `keypoints`, `skeleton`
- `annotations[]`:
  - `id`, `image_id`, `category_id`
  - `keypoints`: flattened `[x1, y1, v1, ..., xK, yK, vK]`
  - `num_keypoints`
  - `bbox`, `area`, `iscrowd`

### Visibility values
- `v=0`: not labeled / missing
- `v=1`: labeled but occluded
- `v=2`: labeled and visible

## 2) Keypoint Count + Naming Convention
Canonical naming is per garment type and **order is fixed**.

### `tshirt` (12 points)
1. neckline_left
2. neckline_right
3. shoulder_left
4. shoulder_right
5. sleeve_left_outer
6. sleeve_left_inner
7. sleeve_right_outer
8. sleeve_right_inner
9. armpit_left
10. armpit_right
11. hem_left
12. hem_right

### `long_dress` (18 points)
1. neckline_left
2. neckline_right
3. strap_left
4. strap_right
5. armpit_left
6. armpit_right
7. waist_left
8. waist_right
9. hip_left
10. hip_right
11. hem_left_top
12. hem_left_mid
13. hem_center
14. hem_right_mid
15. hem_right_top
16. slit_top
17. slit_bottom
18. train_tip

## 3) Robust Parsing + Normalization
- Parse with `src/data/coco_parser.py`
- Convert flat keypoint arrays to `[[x, y, v], ...]`
- Validate schema before training with `src/data/validation.py`
- Normalize `(x, y)` to `[0, 1]` in dataset when `normalize_keypoints=True`
- Keep missing points as `(-1, -1, 0)` to avoid accidental supervision

## 4) Augmentation Safety
- Use Albumentations with `keypoint_params=format='xy'`
- Apply only geometric transforms that also transform keypoints
- Keep `remove_invisible=False` so keypoint vector length stays constant
- Visibility values are preserved through augmentations

## 5) Visualization + Validation
- `src/data/visualization.py` overlays points and labels
- `scripts/visualize_annotations.py` renders sample annotations
- `scripts/validate_dataset.py` checks keypoint lengths, visibility values, bounds, category schema, and missing image files


## 6) Annotation Rule Enforcement
- Keypoint order is fixed per garment category and must never change between images.
- Each keypoint semantic meaning is invariant across dataset splits.
- Visible keypoints are expected to lie on garment edges (validated using edge-distance checks, default <= 2 px).
