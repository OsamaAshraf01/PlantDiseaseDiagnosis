# Vision Model API

Leaf segmentation (Mask R-CNN) + disease classification (ResNet-50) + Grad-CAM explanation.
Sub-service of AgriTwin; optionally reports results to the backbone.

- **Service name:** `vision-model`
- **Base URL (local):** `http://localhost:8001`
- **Base URL (compose):** `http://backbone:8000` is the backbone; classifier listens on container port `8000`, mapped to host `8001`
- **OpenAPI docs:** `GET /docs`, `GET /openapi.json`
- **Demo UI:** `GET /`

All JPEG images in JSON responses are **base64-encoded JPEG (quality 85) without `data:` prefix**.
UI prepends `data:image/jpeg;base64,` for display.

## Classes

```text
Anthracnose, Black Spot, Canker, Greening, Healthy, Root Rot
```

Configurable via `CLASSES` env. Classifier input is `224x224` ImageNet-normalized (`MEAN=[0.485,0.456,0.406]`, `STD=[0.229,0.224,0.225]`, longest side resized to 224 + padded).

## Configuration (env vars)

| Var | Default | Description |
|-----|---------|-------------|
| `SEGMENTER_PATH` | `src/segmenter.pth` | Mask R-CNN weights |
| `CLASSIFIER_PATH` | `src/classifier.pt` | ResNet-50 weights |
| `SCORE_THRESH` | `0.5` | Detection score threshold (clamped 0–1) |
| `MASK_THRESH` | `0.5` | Mask binarization threshold (clamped 0–1) |
| `IMG_SIZE` | `224` | Classifier input size |
| `DEVICE` | `""` (auto) | `cpu` / `cuda` / empty=auto (`cuda` if available) |
| `STORE_MAX_ITEMS` | `50` | In-memory image store size (FIFO eviction) |
| `BACKEND_URL` | `""` | Backbone base URL, e.g. `http://backbone:8000`. Empty = reporting disabled |
| `BACKEND_API_KEY` | `""` | Sent as `X-API-Key` when reporting to backbone |
| `MODEL_NAME` | `vm-resnet50` | Reported to backbone |
| `MODEL_VERSION` | `v1` | Reported to backbone |

## State / image store

`POST /api/segment` stores the uploaded PIL image + detected leaves in an in-memory FIFO store (`src/store.py`) and returns an `image_id` (uuid hex).

`POST /api/resegment` and `POST /api/classify` require that `image_id`. If evicted (> `STORE_MAX_ITEMS` newer uploads) or unknown:

```json
{ "detail": "Image expired, upload again" }
```
HTTP `404`.

## Endpoints

### `GET /`

Demo web UI (upload → segment → select leaf → diagnose). HTML.

### `GET /health`

Liveness probe. Always `200` even if weights are missing.

Response:
```json
{ "status": "ok", "service": "vision-model" }
```

### `GET /ready`

Readiness probe. Does **not** force-load models.

Response:
```json
{
  "ready": true,
  "segmenter_loaded": true,
  "classifier_loaded": true,
  "segmenter_error": null,
  "classifier_error": null,
  "device": "cpu"
}
```
`ready` = `segmenter_loaded && classifier_loaded`.

### `POST /api/segment`

Segment leaves in an uploaded photo.

- Content-Type: `multipart/form-data`
- Form field: `file` (image, required)
- Query params: `score_thresh` (float, default `0.5`), `mask_thresh` (float, default `0.5`)

```bash
curl -X POST "http://localhost:8001/api/segment?score_thresh=0.5&mask_thresh=0.5" \
  -F "file=@leaf.jpg"
```

Success `200`:
```json
{
  "image_id": "9f3c...",
  "width": 1024,
  "height": 768,
  "image": "<base64-jpg>",
  "score_thresh": 0.5,
  "mask_thresh": 0.5,
  "leaves": [
    { "id": 0, "bbox": [x1, y1, x2, y2], "score": 0.973, "thumb": "<base64-jpg>" }
  ]
}
```

- `bbox`: pixel coords `[x1,y1,x2,y2]`, sorted by `score` desc, so `id` = rank.
- `thumb`: masked + cropped leaf thumbnail (≤256px), base64 JPEG.
- `image`: full original as base64 JPEG.

Errors:
- `400 {"detail":"Invalid image file"}` — unparsable upload
- `503 {"detail":"Segmenter unavailable: ..."}` / `{"detail":"Segmenter failed: ..."}` — missing/corrupt weights
- `503 {"detail":"Classifier unavailable: ..."}` — classifier weights also required (both models are loaded)

### `POST /api/resegment`

Re-run segmentation on a stored image with different thresholds (no re-upload).

- Content-Type: `application/json`

```bash
curl -X POST http://localhost:8001/api/resegment \
  -H "Content-Type: application/json" \
  -d '{"image_id":"9f3c...","score_thresh":0.3,"mask_thresh":0.5}'
```

Request schema (`ResegmentRequest`):
```json
{ "image_id": "string (required)", "score_thresh": 0.5, "mask_thresh": 0.5 }
```

Success `200`:
```json
{
  "image_id": "9f3c...",
  "score_thresh": 0.3,
  "mask_thresh": 0.5,
  "leaves": [ { "id": 0, "bbox": [...], "score": 0.973, "thumb": "<base64-jpg>" } ]
}
```

Errors: `404` image expired, `503` segmenter unavailable.

### `POST /api/classify`

Classify a previously segmented leaf (or whole image).

- Content-Type: `application/json`

```bash
curl -X POST http://localhost:8001/api/classify \
  -H "Content-Type: application/json" \
  -d '{"image_id":"9f3c...","leaf_id":0}'
```

Request schema (`ClassifyRequest`):
```json
{ "image_id": "string (required)", "leaf_id": -1 }
```
- `leaf_id: -1` = classify whole image (no segmentation needed).
- `leaf_id: 0..N-1` = masked crop of that leaf (`masked_crop = image * mask, then bbox crop`).

Success `200`:
```json
{
  "disease": "Greening",
  "confidence": 0.9123,
  "probs": { "Anthracnose": 0.01, "Black Spot": 0.02, "Canker": 0.01, "Greening": 0.9123, "Healthy": 0.03, "Root Rot": 0.0177 },
  "model_view": "<base64-jpg>",
  "gradcam": "<base64-jpg>"
}
```

- `confidence`: `round(probs[best], 4)`.
- `model_view`: `224x224` canvas the model actually saw.
- `gradcam`: Grad-CAM heatmap overlay (ResNet `layer4`, jet colormap, `0.55*base + 0.45*heat`) on `model_view`. Red = strong influence.

Errors:
- `404` image expired
- `400 {"detail":"Invalid leaf_id"}` — out of range
- `503` classifier unavailable/failed

### `POST /api/diagnose`

One-shot: photo in → leaves + disease + Grad-CAM out. Stateless (does not use image store).

- Content-Type: `multipart/form-data`
- Form field: `file` (required)
- Query params:
  - `leaf_id` (int, default `0`; `-1` = whole image)
  - `score_thresh` (float, default `0.5`)
  - `mask_thresh` (float, default `0.5`)
  - `field_id` (int | null) — backbone field ID, required for reporting
  - `crop_type` (string | null)
  - `report` (bool, default `false`) — if `true` **and** `field_id` given, POSTs to backbone

```bash
# simple
curl -X POST "http://localhost:8001/api/diagnose?leaf_id=0" -F "file=@leaf.jpg"

# + report to backbone
curl -X POST "http://localhost:8001/api/diagnose?leaf_id=0&field_id=1&report=true&crop_type=citrus" \
  -F "file=@leaf.jpg"
```

Success `200`:
```json
{
  "disease": "Greening",
  "confidence": 0.9123,
  "probs": { "...": "..." },
  "leaf_id": 0,
  "bbox": [x1, y1, x2, y2],
  "leaves": [ { "id": 0, "bbox": [...], "score": 0.973, "thumb": "<base64-jpg>" } ],
  "model_view": "<base64-jpg>",
  "gradcam": "<base64-jpg>",
  "backbone_report": { "ok": true, "info": "reported, backbone id=12" }
}
```
- `bbox` is `null` when `leaf_id=-1`.
- `backbone_report` only present when `report=true && field_id != null`.

Errors:
- `400 Invalid image file`
- `400 No leaves detected; use leaf_id=-1 for whole image`
- `400 Invalid leaf_id 5 (2 leaves found)`
- `503` segmenter/classifier unavailable

#### Backbone reporting

Target: `POST {BACKEND_URL}/api/fields/{field_id}/diagnoses` with `X-API-Key: {BACKEND_API_KEY}` (if set), 10s timeout.
Never raises — classification still returns `200` with `backbone_report.ok=false` on failure:

| Case | `backbone_report` |
|------|-------------------|
| `BACKEND_URL` empty | `{ok:false, info:"BACKEND_URL not configured, skipping backbone report"}` |
| success (200/201) | `{ok:true, info:"reported, backbone id=<id>"}` |
| rejected | `{ok:false, info:"backbone rejected (<code>): <body[:300]>"}` |
| exception | `{ok:false, info:"<ExcType>: <msg>"}` |

Payload (`build_diagnosis_payload`):
```json
{
  "field_id": 1,
  "model_name": "vm-resnet50",
  "model_version": "v1",
  "crop_type": "citrus",
  "disease_or_pest": "Greening",
  "severity": null,
  "confidence": 0.9123,
  "status": "processed",
  "diagnosed_at": "2026-...T...Z",
  "leaf_boundary_box": [x1, y1, x2, y2],
  "detected_diseases": ["Greening", "...", "..."],
  "disease_confidences": [0.91, 0.03, ...],
  "explanation": "Vision model (vm-resnet50 v1) predicted 'Greening' with confidence 0.91."
}
```

## Error summary

| Code | When |
|------|------|
| `400` | invalid image, invalid `leaf_id`, no leaves found |
| `404` | `image_id` unknown/evicted |
| `503` | weights missing/corrupt (`Segmenter unavailable/failed`, `Classifier unavailable/failed`) |

## Run

```bash
# local
uvicorn src.main:app --reload --port 8001

# standalone docker (no backbone needed unless report=true)
docker build -t vision-model .
docker run --rm -p 8001:8000 vision-model

# compose (starts backbone + deps via depends_on)
docker compose up vision-model
```

Models are preloaded at startup (`lifespan` → `preload_models()`); failures are logged but `/health` still returns `200`. Check `/ready` for per-model error strings.
