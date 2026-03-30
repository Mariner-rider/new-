# Deployment (FastAPI + Docker)

## Build image
```bash
docker build -t garment-kp-api:latest .
```

## Run container
```bash
docker run --rm -p 8000:8000 \
  -e APP_CONFIG_PATH=configs/base_config.yaml \
  -e APP_CHECKPOINT_PATH=artifacts/checkpoints/best.pt \
  -v $(pwd)/artifacts:/app/artifacts \
  garment-kp-api:latest
```

## Endpoints
- `GET /health`
- `POST /predict` (single image)
- `POST /predict/batch` (multiple images, max 16)

## Example request
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "image=@data/raw/sample.jpg" \
  -F "garment_type=tshirt"
```

## Scalability notes
- Set `--workers` based on CPU cores for request concurrency.
- Enable GPU with `--gpus all` (NVIDIA runtime) and CUDA-enabled torch image.
- For very high throughput, place behind a load balancer and run multiple replicas.
