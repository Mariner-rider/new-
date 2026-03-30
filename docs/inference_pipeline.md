# Inference Pipeline Design

## Goals
- Input: raw image
- Output: exact pixel keypoints in original resolution
- High precision and edge-safe coordinate mapping

## Steps
1. Load checkpointed model (`best.pt` or `last.pt`).
2. Preprocess with aspect-ratio-preserving letterbox resize.
3. Forward pass to produce keypoint heatmaps.
4. Decode keypoints + confidence from heatmaps.
5. Undo letterbox transform to map coordinates to original pixels.
6. Emit API/CLI-ready list format and save overlay image.

## Output format
```json
[
  {"point": "left_shoulder", "x": 123, "y": 456, "confidence": 0.98}
]
```

## Production features
- Visibility/confidence thresholding.
- Strict file IO checks and deterministic transform metadata.
- Separate save method for JSON and overlay outputs.
