# Vision Model service (`vision-model`)

FastAPI service: Mask R-CNN leaf segmentation + ResNet-50 disease classification + Grad-CAM. Demo UI at `GET /`.

Full endpoint + payload reference: [`API.md`](API.md). Start there for `curl` examples and backbone reporting details.

## Setup

```bash
cp .env.example .env
```

Download weights (**gitignored**, not in repo) into `src/`:

- https://drive.google.com/drive/folders/15nHotqcjewGlK3yVLr-L7Y4bWcvbx1pt?usp=sharing
- `src/segmenter.pth`, `src/classifier.pt` (paths configurable via `SEGMENTER_PATH` / `CLASSIFIER_PATH`)

## Run

```bash
# local (from app/)
uvicorn src.main:app --reload --port 8001

# docker (host 8001 -> container 8000)
docker compose up --build
```

Health: `GET /health` always 200; `GET /ready` shows `segmenter_loaded` / `classifier_loaded` and per-model errors. Docs: `GET /docs`.

## Config (env, see `.env.example` + `src/config.py`)

| Var | Default | Notes |
|-----|---------|-------|
| `SEGMENTER_PATH` / `CLASSIFIER_PATH` | `src/segmenter.pth` / `src/classifier.pt` | Weight files |
| `SCORE_THRESH` / `MASK_THRESH` | `0.5` / `0.5` | Detection + mask binarization, clamped 0–1 |
| `IMG_SIZE` | `224` | Classifier input (ImageNet-normalized) |
| `DEVICE` | auto | `cpu` / `cuda` (falls back to CPU) |
| `STORE_MAX_ITEMS` | `50` | In-memory FIFO image store; evicted ids return `404 Image expired` |
| `BACKEND_URL` / `BACKEND_API_KEY` | empty (reporting off) | Backbone base URL + `X-API-Key`, used by `POST /api/diagnose?report=true&field_id=...` |
| `MODEL_NAME` / `MODEL_VERSION` | `vm-resnet50` / `v1` | Reported to backbone |

## Layout

- `src/main.py` — app factory, lifespan preloads models
- `src/routes.py` — `/api/segment`, `/api/resegment`, `/api/classify`, `/api/diagnose`
- `src/models.py`, `src/pipeline.py` — model loading + inference
- `src/store.py` — FIFO image store (`image_id`)
- `src/ui.py`, `src/templates/` — demo UI
