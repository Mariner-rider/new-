# Garment Keypoint Detection (Production Template)

This repository provides a production-ready, modular template for garment keypoint detection using **PyTorch**.

## Project Goals
- Input: garment images (e.g., t-shirt, long dress)
- Output: fixed and consistent keypoints per garment type
- High-precision edge-aware keypoint localization
- Exact pixel-coordinate output in original image resolution
- Scalable clean architecture for training + inference + deployment

## Folder Structure

```text
.
├── configs/
│   └── base_config.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── annotations/
├── inference/
├── models/
├── scripts/
├── src/
│   ├── api/
│   ├── core/
│   ├── data/
│   ├── inference/
│   ├── models/
│   ├── training/
│   └── utils/
├── tests/
├── training/
├── utils/
└── requirements.txt
```

## Module Responsibilities

### `data/`
Data storage layout.
- `raw/`: immutable source images
- `processed/`: normalized/cropped/augmented intermediate outputs
- `annotations/`: canonical labels and keypoint metadata

### `models/`
Model artifacts and exported weights (e.g., `.pt`, `.onnx`).

### `training/`
Training-specific assets such as experiment notebooks, reports, and run outputs.

### `inference/`
Inference-specific examples, benchmark scripts, and result snapshots.

### `utils/`
Top-level utilities and operational scripts for dataset checks and maintenance.

### `configs/`
Hydra/YAML configuration files for reproducible experiments.

### `scripts/`
Executable entrypoints for train/eval/infer/export operations.

### `src/`
Application source code with clean architecture:
- `core/`: domain entities and interfaces
- `data/`: datasets, parsing, augmentation
- `models/`: network architectures and decoders
- `training/`: trainer, loss, metrics, callbacks
- `inference/`: predictor and post-processing
- `utils/`: logging, config, error handling
- `api/`: optional online serving layer

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/train.py --config configs/base_config.yaml
python scripts/infer.py --config configs/base_config.yaml --image path/to/image.jpg
```

## Accuracy Guidance (95%+ Target)
- Use high-quality, consistently labeled keypoints per garment type.
- Prefer heatmap-based models (HRNet / HigherHRNet) with sub-pixel decoding.
- Use edge-aware augmentations + hard example mining.
- Track PCK, OKS, and edge-distance error as deployment metrics.
- Calibrate per-garment-type heads if label schema differs.

## Dataset Pipeline
- COCO keypoint format design and canonical keypoint naming are documented in `docs/dataset_pipeline.md`.
- Robust parser + validator + augmentation-safe dataset are implemented under `src/data/`.
- Utilities:
  - `python scripts/validate_dataset.py --annotations data/annotations/train.json --images-root data/raw`
  - `python scripts/visualize_annotations.py --annotations data/annotations/train.json --images-root data/raw --index 0 --output artifacts/vis/sample.png`


## Model Architecture
- Architecture policy: **HRNet only** (no YOLO/Keypoint R-CNN/Detectron2).
- Implemented architecture is HRNet (W32/W48) with pretrained torchvision backbone for high-resolution, edge-sensitive localization.
- Outputs both dense keypoint heatmaps and optional differentiable normalized coordinates.
- Detailed rationale and scaling guidance: `docs/model_design.md`.

## Training Pipeline
- Full train/validation epoch loops with forward pass, multi-task loss, backprop, and optimizer updates.
- Metrics tracked per epoch: PCK and mean pixel error distance.
- Includes early stopping, checkpointing, and LR schedulers.
- Class-aware batching supports multi-garment datasets with different keypoint counts.
- Details: `docs/training_pipeline.md`.

## Inference Pipeline
- Aspect-ratio-preserving letterbox preprocessing avoids geometric distortion and preserves coordinate alignment.
- Predictions are mapped back to original image pixels (same resolution as input) with confidence per keypoint.
- CLI output format is a list of point dictionaries, e.g. `[{"point":"left_shoulder","x":123,"y":456,"confidence":0.98}]`.
- Run: `python scripts/infer.py --config configs/base_config.yaml --image <img> --garment-type <type> --checkpoint <ckpt> --out-json artifacts/outputs/prediction.json --out-image artifacts/outputs/prediction_overlay.jpg`

## FastAPI Service
- `POST /predict`: accepts one image + `garment_type`, returns keypoints JSON.
- `POST /predict/batch`: accepts multiple images for batch inference on CPU/GPU.
- Includes input validation (file type/size), error handling, and shared model instance for low latency.
- Deployment details: `docs/deployment.md` and `Dockerfile`.

## Edge Precision
- Training now includes a Canny/Sobel distance-transform edge loss to penalize keypoint distance from garment boundaries (< 2 px target).
- Inference uses sub-pixel peak refinement plus optional nearest-edge snapping for ultra-precise coordinate decoding.
- Details: `docs/edge_precision.md`.

## Step-by-Step: Run the Project End-to-End

### 1) Prerequisites
1. Python 3.10+
2. (Recommended) NVIDIA GPU with CUDA if training/inference at scale
3. `git` and `pip`
4. Optional: Docker for containerized API deployment

### 2) Clone and enter repository
```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

### 3) Create and activate virtual environment
```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate        # Windows PowerShell
```

### 4) Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5) Prepare data folders
Ensure this structure exists:
```text
data/
  raw/                 # images
  annotations/         # train.json / val.json / test.json
```

### 6) Prepare annotations (COCO keypoints)
- Use canonical keypoint ordering from `src/data/keypoint_schema.py`.
- Keep semantic meaning fixed for each keypoint name across all images.
- Keep visible keypoints on garment edges.

### 7) Validate dataset quality (including edge-distance check)
```bash
python scripts/validate_dataset.py \
  --annotations data/annotations/train.json \
  --images-root data/raw \
  --max-edge-dist-px 2.0
```
Expected: `is_valid: true` and no `edge_violations`.

### 8) (Optional) Visualize annotation samples
```bash
python scripts/visualize_annotations.py \
  --annotations data/annotations/train.json \
  --images-root data/raw \
  --index 0 \
  --output artifacts/vis/sample_0.png
```

### 9) Configure experiment
Edit `configs/base_config.yaml`:
- `model.hrnet_variant`: `w32` or `w48`
- `model.pretrained_backbone`: `true` for transfer learning
- `training.edge_extractor`: `canny` or `sobel`
- `training.edge_loss_weight`
- `inference.softargmax_temperature`
- `inference.snap_to_edge`, `inference.snap_radius`

### 10) Train model
```bash
python scripts/train.py --config configs/base_config.yaml
```
Artifacts:
- `artifacts/checkpoints/best.pt`
- `artifacts/checkpoints/last.pt`
- `artifacts/outputs/metrics.csv`

### 11) Run single-image inference
```bash
python scripts/infer.py \
  --config configs/base_config.yaml \
  --image data/raw/example.jpg \
  --garment-type tshirt \
  --checkpoint artifacts/checkpoints/best.pt \
  --out-json artifacts/outputs/prediction.json \
  --out-image artifacts/outputs/prediction_overlay.jpg
```
- JSON contains keypoints with `point`, `x`, `y`, `confidence`
- Overlay image contains plotted predictions

### 12) Export ONNX (optional)
```bash
python scripts/export_onnx.py \
  --config configs/base_config.yaml \
  --output artifacts/outputs/model.onnx
```

### 13) Run FastAPI service locally
```bash
export APP_CONFIG_PATH=configs/base_config.yaml
export APP_CHECKPOINT_PATH=artifacts/checkpoints/best.pt
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

### 14) Test API
Single image:
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "image=@data/raw/example.jpg" \
  -F "garment_type=tshirt"
```
Batch:
```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -F "images=@data/raw/example1.jpg" \
  -F "images=@data/raw/example2.jpg" \
  -F "garment_type=tshirt"
```

### 15) Run with Docker (optional)
```bash
docker build -t garment-kp-api:latest .
docker run --rm -p 8000:8000 \
  -e APP_CONFIG_PATH=configs/base_config.yaml \
  -e APP_CHECKPOINT_PATH=artifacts/checkpoints/best.pt \
  -v $(pwd)/artifacts:/app/artifacts \
  garment-kp-api:latest
```

### 16) Debugging checklist
- If training crashes early: verify JSON keypoint ordering/lengths and category names.
- If keypoints are off-edge: increase `training.edge_loss_weight` or `inference.snap_radius`.
- If confidence is low: verify annotation quality and class balance.
- If API fails to load model: check checkpoint path and state dict key format.
