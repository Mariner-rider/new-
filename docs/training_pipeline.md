# Training Pipeline (Production)

## Core features
- Deterministic configuration-driven setup.
- Train + validation loops each epoch.
- Multi-task objective: heatmap + coordinate regression + edge-aware loss.
- Metrics: PCK and pixel error distance.
- Early stopping on validation PCK.
- Checkpointing (`best.pt`, `last.pt`).
- LR scheduling (`cosine`, `step`, `plateau`).
- CSV metric logging for debuggable curves and KPI tracking.

## Multi-garment handling
- Batch collation supports variable keypoint counts by padding to `model.num_keypoints`.
- Missing/inapplicable keypoints are masked by visibility and ignored by loss/metrics.
- Garment type ids are emitted for class-aware analysis and extension points.

## Run
```bash
python scripts/train.py --config configs/base_config.yaml
```

## Outputs
- `artifacts/checkpoints/best.pt`
- `artifacts/checkpoints/last.pt`
- `artifacts/outputs/metrics.csv`
