# AgriTwin — Citrus Leaf Disease Twin (DAP-DDAI-VM)

Leaf segmentation (Mask R-CNN) + disease classification (ResNet-50) + Grad-CAM explanation, served via FastAPI. Sub-service of AgriTwin; optionally reports diagnoses to a backbone.

Classes: `Anthracnose, Black Spot, Canker, Greening, Healthy, Root Rot`

## Repo layout

| Path | What |
|------|------|
| `app/` | Inference service (FastAPI + Docker). See [`app/README.md`](app/README.md). Full endpoint reference: [`app/API.md`](app/API.md). |
| `training/` | Model training: classifier notebook + Mask R-CNN scripts. See [`training/README.md`](training/README.md). |

Only these three READMEs exist by design — no per-folder stubs under `src/`, `controllers/`, `helpers/`.

## Prerequisites

- Python 3.11, Docker (optional, for compose), CUDA optional (falls back to CPU).
- Model weights — **not in git** (`*.pt` / `*.pth` are gitignored). Download and place in `app/src/`:
  - https://drive.google.com/drive/folders/15nHotqcjewGlK3yVLr-L7Y4bWcvbx1pt?usp=sharing
  - Expected files: `app/src/segmenter.pth` (Mask R-CNN), `app/src/classifier.pt` (ResNet-50)
- Training dataset (Roboflow): https://app.roboflow.com/osama-ashraf-202301054/citrus-segmentation-final-q9iyz
- `.env` files are gitignored — copy from examples.

## Quickstart — inference (`app/`)

```bash
cd app
cp .env.example .env   # edit thresholds, device, backbone URL as needed
# place segmenter.pth + classifier.pt into app/src/

# local
uvicorn src.main:app --reload --port 8001

# or docker compose (host 8001 -> container 8000)
docker compose up --build
```

Check: `GET http://localhost:8001/health` (liveness), `GET /ready` (weights loaded), `GET /docs` (OpenAPI), `GET /` (demo UI).

Details (env vars, image store, backbone reporting): [`app/README.md`](app/README.md), [`app/API.md`](app/API.md).

## Quickstart — training (`training/`)

Two independent tracks:

```bash
cd training
# classifier (ResNet-50): open training.ipynb — data via DataController, config in .env
# segmenter (Mask R-CNN):
python segmenter.py     # trains maskrcnn_best.pth from data/roboflow/train
python evaluation.py    # metrics + overlays -> eval_output/
python segmentation.py  # batch-mask data/final/splits -> data/final/masked
```

Details: [`training/README.md`](training/README.md).
